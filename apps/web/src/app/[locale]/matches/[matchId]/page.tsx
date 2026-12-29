import type { CountStats, PlayerStats, TeamStats } from "@saha/contract";
import { getFormatter, getTranslations } from "next-intl/server";
import { notFound } from "next/navigation";
import type { ReactNode } from "react";

import {
  ComingSoon,
  DemoBadge,
  Km,
  Kmh,
  MapCard,
  MatchDate,
  Num,
  Percent,
  Ratio,
  ResultBadge,
  Section,
} from "@/components/display";
import { HeatStyleSwitch } from "@/components/heat-style";
import { HeatLegend, HeatPitch, TouchPitch } from "@/components/pitch";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { getDb } from "@/db/client";
import { Link } from "@/i18n/navigation";
import type { HeatGrid, LineupEntry, MatchHeatmapsResponse, PlayerHeat } from "@/lib/api-schemas";
import { getMatch, getMatchHeatmaps, getMatchStats, getTeam } from "@/lib/queries";
import { siteTeamName } from "@/lib/site";

type Props = {
  params: Promise<{ locale: string; matchId: string }>;
  searchParams: Promise<{ player?: string }>;
};

/** The id of a player's row in the lineup, where their panel opens. */
const anchor = (ref: string) => `player-${ref.replace(/[^A-Za-z0-9_-]/g, "-")}`;

/** This match with one of our players' panel open (`jump`: scroll to their lineup row). */
const playerHref = (matchId: string, ref: string, jump = true) =>
  `/matches/${matchId}?player=${encodeURIComponent(ref)}${jump ? `#${anchor(ref)}` : ""}`;

export default async function MatchPage({ params, searchParams }: Props) {
  const { matchId } = await params;
  const { player: picked } = await searchParams;
  const db = getDb();
  const [data, stats, team, heat] = await Promise.all([
    getMatch(db, matchId),
    getMatchStats(db, matchId),
    getTeam(db, siteTeamName()),
    getMatchHeatmaps(db, matchId),
  ]);
  if (!data || !stats) notFound();
  const t = await getTranslations("match");
  const tStats = await getTranslations("stats");
  const tEvent = await getTranslations("eventType");
  const format = await getFormatter();
  const { match, lineup } = data;
  const us = stats.teams.find((s) => s.team === "us");
  const them = stats.teams.find((s) => s.team === "opponent");
  const ours = lineup.filter((p) => p.team === "us");
  const theirs = lineup.filter((p) => p.team === "opponent");
  const names = new Map(lineup.map((p) => [p.ref, p]));
  const pct = (share: number) =>
    t("cellShare", { value: format.number(share * 100, { maximumFractionDigits: 1 }) });
  const minutes = (grid: HeatGrid) => t("seenFor", { value: Math.round(grid.seconds / 60) });
  const peak = (grids: HeatGrid[]) => Math.max(0, ...grids.flatMap((g) => g.cells));
  const legend = (max: number) => (
    <HeatLegend
      low={t("less")}
      high={t("more", { value: format.number(max * 100, { maximumFractionDigits: 1 }) })}
    />
  );
  // a shared scale for the players' maps: the 95th percentile of their cells, so a keeper's
  // hours in one goal don't pale everyone else's map (cells above it are drawn darkest)
  const playersMax = heat
    ? upper(
        heat.players.flatMap((p) => p.grid.cells),
        0.95,
      )
    : 0;

  return (
    <div className="space-y-8">
      <Card>
        <CardContent className="space-y-4">
          <p className="text-sm text-muted-foreground">
            <MatchDate date={match.date} />
            {match.competition && <> · {match.competition}</>}
          </p>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
            <h1 className="font-heading text-xl font-semibold tracking-tight sm:text-2xl">
              {t("heading", { team: team.name, opponent: match.opponent.name })}
            </h1>
            <p className="font-heading text-3xl font-bold tabular-nums">
              {match.score.us}–{match.score.opponent}
            </p>
            <ResultBadge result={data.result} long />
            {match.synthetic && <DemoBadge />}
          </div>
          <div className="flex flex-wrap gap-x-6 gap-y-1 text-sm text-muted-foreground">
            <span>{match.score.verified ? t("scoreVerified") : t("scoreUnverified")}</span>
            <span title={t("coverageHelp")}>
              {t("coverage", {
                value: format.number(match.coverage.coverage_pct, { maximumFractionDigits: 1 }),
              })}
            </span>
          </div>
          <div className="flex flex-wrap gap-2">
            {match.periods.map((p) => (
              <a
                key={p.period}
                href={`https://www.youtube.com/watch?v=${p.youtube_id}&t=${Math.floor(p.youtube_offset_s)}s`}
                target="_blank"
                rel="noreferrer"
                className="rounded-lg border px-3 py-1.5 text-sm font-medium hover:bg-secondary"
              >
                ▶ {t("watch")} · {t("period", { period: p.period })}
              </a>
            ))}
          </div>
        </CardContent>
      </Card>

      {us && them && (
        <Section title={t("teamStats")}>
          <TeamStatsTable us={us} them={them} labels={{ us: t("us"), them: t("opponent") }} />
        </Section>
      )}

      <Section title={t("lineup")}>
        <div className="grid items-start gap-4 sm:grid-cols-[2fr_1fr]">
          <ul className="divide-y rounded-xl border">
            {ours.map((p) => {
              const open = p.ref === picked;
              return (
                <li key={p.ref} id={anchor(p.ref)} className="scroll-mt-4">
                  <Link
                    href={open ? `/matches/${matchId}` : playerHref(matchId, p.ref, false)}
                    scroll={false}
                    aria-expanded={open}
                    title={open ? t("closePlayer") : t("openPlayer")}
                    className={`flex items-center gap-3 px-3 py-2 hover:bg-secondary/60 ${
                      open ? "bg-secondary/60" : ""
                    }`}
                  >
                    <span className="w-7 text-right font-mono text-sm text-muted-foreground tabular-nums">
                      {p.shirt_number ?? "–"}
                    </span>
                    <span className="flex-1 font-medium">
                      {p.display_name ?? p.player_id ?? p.ref}
                    </span>
                    {p.role === "goalkeeper" && <Badge variant="secondary">GK</Badge>}
                    <span className="text-sm text-muted-foreground tabular-nums">
                      {p.observed_min !== null && <Num value={p.observed_min} digits={0} />}
                      {p.observed_min !== null && " ′"}
                    </span>
                    <svg
                      aria-hidden
                      viewBox="0 0 10 10"
                      className={`size-3 fill-none stroke-current text-muted-foreground transition-transform ${
                        open ? "rotate-180" : ""
                      }`}
                    >
                      <path d="M2 3.5 L5 6.5 L8 3.5" strokeWidth={1.5} />
                    </svg>
                  </Link>
                  {open && (
                    <PlayerPanel
                      entry={p}
                      stats={stats.players.find((s) => s.ref === p.ref) ?? null}
                      heat={heat?.players.find((h) => h.ref === p.ref) ?? null}
                      pitch={heat?.pitch ?? null}
                    />
                  )}
                </li>
              );
            })}
          </ul>
          <div className="rounded-xl border p-3">
            <p className="mb-2 text-sm font-medium">{match.opponent.name}</p>
            <ul className="flex flex-wrap gap-1.5">
              {theirs.map((p) => (
                <li key={p.ref}>
                  <Badge variant="outline">
                    {p.shirt_number !== null ? `#${p.shirt_number}` : "?"}
                    {p.role === "goalkeeper" && " GK"}
                  </Badge>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </Section>

      <Section title={t("playerStats")}>
        <PlayerStatsTable
          matchId={matchId}
          rows={stats.players.filter((p) => p.team === "us")}
          names={names}
          labels={{
            player: t("player"),
            minutes: tStats("minutes"),
            goals: tStats("goals"),
            shots: tStats("shots"),
            passes: tStats("passesShort"),
            dribbles: tStats("dribblesShort"),
            tackles: tStats("tacklesShort"),
            dribbledPast: tStats("dribbled_past"),
            touches: tStats("touches"),
          }}
        />
      </Section>

      <Section title={t("running")}>
        <RunningTable
          matchId={matchId}
          rows={stats.players.filter((p) => p.team === "us")}
          names={names}
          labels={{
            player: t("player"),
            inView: tStats("inView"),
            distanceMin: tStats("distanceMin"),
            distanceEst: tStats("distanceEst"),
            topSpeed: tStats("topSpeed"),
            sprints: tStats("sprints"),
          }}
        />
        <p className="text-xs text-muted-foreground">{t("distanceNote")}</p>
      </Section>

      <Section
        title={t("heatmaps")}
        aside={heat?.team && heat.players.length > 0 ? legend(playersMax) : undefined}
      >
        {heat && heat.team ? (
          <div className="space-y-4">
            <p className="text-sm text-muted-foreground">{t("heatmapsHelp")}</p>
            <div className="grid gap-4 md:grid-cols-2">
              {(
                [
                  [t("teamMap"), heat.team],
                  [t("ballMap"), heat.ball],
                ] as [string, HeatGrid | null][]
              ).map(([title, grid], i) =>
                grid ? (
                  <MapCard
                    key={title}
                    title={title}
                    tools={i === 0 ? <HeatStyleSwitch /> : undefined}
                    sub={minutes(grid)}
                    footer={legend(peak([grid]))}
                  >
                    <HeatPitch
                      pitch={heat.pitch}
                      grid={grid}
                      max={peak([grid])}
                      label={title}
                      attack={t("attacking")}
                      cellTitle={pct}
                    />
                  </MapCard>
                ) : null,
              )}
            </div>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {heat.players.map((p) => {
                const who = p.display_name ?? p.ref;
                const run = stats.players.find((s) => s.ref === p.ref)?.distance;
                return (
                  <MapCard
                    key={p.ref}
                    title={
                      <Link href={playerHref(matchId, p.ref)} className="hover:underline">
                        {who}
                      </Link>
                    }
                    sub={
                      <>
                        {minutes(p.grid)}
                        {run?.minimum_m != null && (
                          <>
                            {" · ≥ "}
                            <Km meters={run.minimum_m} />
                          </>
                        )}
                      </>
                    }
                  >
                    <HeatPitch
                      pitch={heat.pitch}
                      grid={p.grid}
                      max={playersMax}
                      label={who}
                      attack={t("attacking")}
                      cellTitle={pct}
                    />
                  </MapCard>
                );
              })}
            </div>
          </div>
        ) : (
          <p className="text-muted-foreground">{t("noPositions")}</p>
        )}
      </Section>

      <Section title={t("events")}>
        <div className="overflow-x-auto rounded-xl border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead />
                <TableHead className="text-right">{t("us")}</TableHead>
                <TableHead className="text-right">{t("opponent")}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {data.event_counts.map((c) => (
                <TableRow key={c.type}>
                  <TableCell>{tEvent(c.type)}</TableCell>
                  <TableCell className="text-right tabular-nums">{c.us}</TableCell>
                  <TableCell className="text-right tabular-nums">{c.opponent}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </Section>

      <ComingSoon what={t("visualsSoon")} phase="W2" />
    </div>
  );
}

async function TeamStatsTable({
  us,
  them,
  labels,
}: {
  us: TeamStats;
  them: TeamStats;
  labels: { us: string; them: string };
}) {
  const t = await getTranslations("stats");
  const tm = await getTranslations("match");
  const accuracy = (c: CountStats) =>
    c.passes && c.passes_completed !== null ? (100 * c.passes_completed) / c.passes : null;
  const rows: [string, ReactNode, ReactNode][] = [
    [t("goals"), us.goals, them.goals],
    [
      tm("possession"),
      <Percent key="u" value={us.possession_pct} />,
      <Percent key="o" value={them.possession_pct} />,
    ],
    [
      t("passesShort"),
      <Ratio key="u" made={us.counts.passes_completed} total={us.counts.passes} />,
      <Ratio key="o" made={them.counts.passes_completed} total={them.counts.passes} />,
    ],
    // accuracy needs the attempts, which real matches don't have: no row of dashes
    ...(accuracy(us.counts) === null && accuracy(them.counts) === null
      ? []
      : [
          [
            tm("passAccuracy"),
            <Percent key="u" value={round1(accuracy(us.counts))} />,
            <Percent key="o" value={round1(accuracy(them.counts))} />,
          ] as [string, ReactNode, ReactNode],
        ]),
    [
      `${t("shots")} (${t("shots_on_target").toLocaleLowerCase()})`,
      <ShotCell key="u" c={us.counts} />,
      <ShotCell key="o" c={them.counts} />,
    ],
    [
      t("dribblesShort"),
      <Ratio key="u" made={us.counts.dribbles_won} total={us.counts.dribbles} />,
      <Ratio key="o" made={them.counts.dribbles_won} total={them.counts.dribbles} />,
    ],
    [
      t("tacklesShort"),
      <Ratio key="u" made={us.counts.tackles_won} total={us.counts.tackles} />,
      <Ratio key="o" made={them.counts.tackles_won} total={them.counts.tackles} />,
    ],
    [
      t("saves"),
      <Num key="u" value={us.counts.saves} />,
      <Num key="o" value={them.counts.saves} />,
    ],
  ];
  return (
    <div className="overflow-x-auto rounded-xl border">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead />
            <TableHead className="text-right">{labels.us}</TableHead>
            <TableHead className="text-right">{labels.them}</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map(([label, a, b]) => (
            <TableRow key={label}>
              <TableCell>{label}</TableCell>
              <TableCell className="text-right tabular-nums">{a}</TableCell>
              <TableCell className="text-right tabular-nums">{b}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
}

function round1(v: number | null): number | null {
  return v === null ? null : Math.round(v * 10) / 10;
}

function ShotCell({ c }: { c: CountStats }) {
  if (c.shots === null) return <Num value={null} />;
  return (
    <span className="tabular-nums">
      {c.shots} ({c.shots_on_target ?? "—"})
    </span>
  );
}

function PlayerStatsTable({
  matchId,
  rows,
  names,
  labels,
}: {
  matchId: string;
  rows: PlayerStats[];
  names: Map<string, LineupEntry>;
  labels: Record<
    | "player"
    | "minutes"
    | "goals"
    | "shots"
    | "passes"
    | "dribbles"
    | "tackles"
    | "dribbledPast"
    | "touches",
    string
  >;
}) {
  return (
    <div className="overflow-x-auto rounded-xl border">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead className="sticky left-0 bg-background">{labels.player}</TableHead>
            <TableHead className="text-right">{labels.minutes}</TableHead>
            <TableHead className="text-right">{labels.goals}</TableHead>
            <TableHead className="text-right">{labels.shots}</TableHead>
            <TableHead className="text-right">{labels.passes}</TableHead>
            <TableHead className="text-right">{labels.dribbles}</TableHead>
            <TableHead className="text-right">{labels.tackles}</TableHead>
            <TableHead className="text-right">{labels.dribbledPast}</TableHead>
            <TableHead className="text-right">{labels.touches}</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((p) => {
            const who = names.get(p.ref);
            const c = p.counts;
            return (
              <TableRow key={p.ref}>
                <TableCell className="sticky left-0 bg-background font-medium">
                  <Link href={playerHref(matchId, p.ref)} className="hover:underline">
                    {who?.display_name ?? p.player_id ?? p.ref}
                  </Link>
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  <Num value={p.observed_min} />
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  <Num value={c.goals} />
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  <Num value={c.shots} />
                </TableCell>
                <TableCell className="text-right">
                  <Ratio made={c.passes_completed} total={c.passes} />
                </TableCell>
                <TableCell className="text-right">
                  <Ratio made={c.dribbles_won} total={c.dribbles} />
                </TableCell>
                <TableCell className="text-right">
                  <Ratio made={c.tackles_won} total={c.tackles} />
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  <Num value={c.dribbled_past} />
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  <Num value={c.touches} />
                </TableCell>
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    </div>
  );
}

/** The value below which `q` of the positive values fall. */
function upper(values: number[], q: number): number {
  const v = values.filter((x) => x > 0).sort((a, b) => a - b);
  return v.length ? v[Math.min(v.length - 1, Math.floor(q * (v.length - 1)))]! : 0;
}

function RunningTable({
  matchId,
  rows,
  names,
  labels,
}: {
  matchId: string;
  rows: PlayerStats[];
  names: Map<string, LineupEntry>;
  labels: Record<
    "player" | "inView" | "distanceMin" | "distanceEst" | "topSpeed" | "sprints",
    string
  >;
}) {
  const sorted = [...rows].sort(
    (a, b) => (b.distance.minimum_m ?? 0) - (a.distance.minimum_m ?? 0),
  );
  return (
    <div className="overflow-x-auto rounded-xl border">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead className="sticky left-0 bg-background">{labels.player}</TableHead>
            <TableHead className="text-right">{labels.distanceMin}</TableHead>
            <TableHead className="text-right">{labels.distanceEst}</TableHead>
            <TableHead className="text-right">{labels.inView}</TableHead>
            <TableHead className="text-right">{labels.topSpeed}</TableHead>
            <TableHead className="text-right">{labels.sprints}</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {sorted.map((p) => {
            const who = names.get(p.ref);
            const d = p.distance;
            return (
              <TableRow key={p.ref}>
                <TableCell className="sticky left-0 bg-background font-medium">
                  <Link href={playerHref(matchId, p.ref)} className="hover:underline">
                    {who?.display_name ?? p.player_id ?? p.ref}
                  </Link>
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  <Km meters={d.minimum_m} />
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  <Km meters={d.estimated_m} />
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  <Percent
                    value={d.visibility_pct === null ? null : Math.round(d.visibility_pct)}
                  />
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  <Kmh mps={d.top_speed_mps} />
                </TableCell>
                <TableCell className="text-right tabular-nums">
                  <Num value={d.sprints} />
                </TableCell>
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    </div>
  );
}

/** Under a player's lineup row: their numbers, heatmap and touches in this match. */
async function PlayerPanel({
  entry,
  stats,
  heat,
  pitch,
}: {
  entry: LineupEntry;
  stats: PlayerStats | null;
  heat: PlayerHeat | null;
  pitch: MatchHeatmapsResponse["pitch"] | null;
}) {
  const t = await getTranslations("match");
  const tStats = await getTranslations("stats");
  const format = await getFormatter();
  const c = stats?.counts;
  const d = stats?.distance;
  const tiles: [string, ReactNode][] = [
    [t("minutesSeen"), <Num key="m" value={stats?.observed_min ?? null} digits={0} />],
    [tStats("touches"), <Num key="to" value={c?.touches ?? null} />],
    [
      tStats("passesShort"),
      <Ratio key="p" made={c?.passes_completed ?? null} total={c?.passes ?? null} />,
    ],
    [tStats("shots"), <Num key="s" value={c?.shots ?? null} />],
    [
      tStats("dribblesShort"),
      <Ratio key="d" made={c?.dribbles_won ?? null} total={c?.dribbles ?? null} />,
    ],
    [
      tStats("tacklesShort"),
      <Ratio key="t" made={c?.tackles_won ?? null} total={c?.tackles ?? null} />,
    ],
    [tStats("distanceMin"), <Km key="km" meters={d?.minimum_m} />],
    [tStats("topSpeed"), <Kmh key="v" mps={d?.top_speed_mps} />],
    ...(entry.role === "goalkeeper"
      ? [[tStats("saves"), <Num key="sv" value={c?.saves ?? null} />] as [string, ReactNode]]
      : []),
  ];
  const max = heat ? Math.max(0, ...heat.grid.cells) : 0;
  const clock = (s: number) =>
    `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  return (
    <div className="space-y-3 border-t bg-secondary/30 px-3 py-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <p className="text-sm font-medium">{t("inThisMatch")}</p>
        <div className="flex flex-wrap items-center gap-3">
          {entry.player_id && (
            <Link
              href={`/players/${entry.player_id}`}
              className="text-sm text-muted-foreground hover:underline"
            >
              {t("allTheirMatches")} →
            </Link>
          )}
        </div>
      </div>
      <dl className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {tiles.map(([label, value]) => (
          <div key={label} className="rounded-lg bg-background p-2.5">
            <dt className="text-xs text-muted-foreground">{label}</dt>
            <dd className="font-heading text-lg font-semibold tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>
      {pitch && heat ? (
        <div className="grid gap-3 md:grid-cols-2">
          <MapCard
            title={t("heatmap")}
            tools={<HeatStyleSwitch />}
            sub={t("seenFor", { value: Math.round(heat.grid.seconds / 60) })}
            footer={
              <HeatLegend
                low={t("less")}
                high={t("more", { value: format.number(max * 100, { maximumFractionDigits: 1 }) })}
              />
            }
          >
            <HeatPitch
              pitch={pitch}
              grid={heat.grid}
              max={max}
              label={t("heatmap")}
              attack={t("attacking")}
              cellTitle={(share) =>
                t("cellShare", {
                  value: format.number(share * 100, { maximumFractionDigits: 1 }),
                })
              }
            />
          </MapCard>
          <MapCard title={t("touchMap")} sub={t("touchCount", { count: heat.touches.length })}>
            <TouchPitch
              pitch={pitch}
              touches={heat.touches}
              label={t("touchMap")}
              attack={t("attacking")}
              touchTitle={(tp) => t("touchTitle", { period: tp.period, time: clock(tp.t) })}
            />
          </MapCard>
        </div>
      ) : (
        <p className="text-sm text-muted-foreground">{t("noPositions")}</p>
      )}
    </div>
  );
}
