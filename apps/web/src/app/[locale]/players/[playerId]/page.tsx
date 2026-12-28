import { getFormatter, getTranslations } from "next-intl/server";
import { notFound } from "next/navigation";
import type { ReactNode } from "react";

import {
  ComingSoon,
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
import { HeatStyleToggle } from "@/components/heat-style-toggle";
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
import { getPlayer } from "@/lib/queries";

type Props = {
  params: Promise<{ locale: string; playerId: string }>;
  searchParams: Promise<{ match?: string }>;
};

export default async function PlayerPage({ params, searchParams }: Props) {
  const { playerId } = await params;
  const { match: picked } = await searchParams;
  const data = await getPlayer(getDb(), playerId);
  if (!data) notFound();
  const t = await getTranslations("player");
  const tStats = await getTranslations("stats");
  const tPos = await getTranslations("positions");
  const tPlayers = await getTranslations("players");
  const tMatch = await getTranslations("match");
  const format = await getFormatter();
  const { player, totals } = data;
  const c = totals.counts;
  const runs = data.matches.map((m) => m.distance);
  const known = <T,>(values: (T | null)[]) => values.filter((v): v is T => v !== null);
  const distances = known(runs.map((d) => d.minimum_m));
  const speeds = known(runs.map((d) => d.top_speed_mps));
  const sprints = known(runs.map((d) => d.sprints));
  const running: [string, ReactNode][] = [
    [
      t("distanceTotal"),
      <Km key="d" meters={distances.length ? distances.reduce((a, b) => a + b, 0) : null} />,
    ],
    [tStats("topSpeed"), <Kmh key="v" mps={speeds.length ? Math.max(...speeds) : null} />],
    [
      tStats("sprints"),
      <Num key="s" value={sprints.length ? sprints.reduce((a, b) => a + b, 0) : null} />,
    ],
  ];
  // the maps: every match together, or one picked with ?match=<id>
  const one = data.matches.find((m) => m.match.match_id === picked);
  const heatmap = one ? one.heatmap : data.heatmap;
  const touches = one ? data.touches.filter((tp) => tp.match_id === picked) : data.touches;
  const heatMax = heatmap ? Math.max(0, ...heatmap.cells) : 0;
  const chip = (active: boolean) =>
    `rounded-full border px-3 py-1 text-sm whitespace-nowrap ${
      active ? "border-primary bg-primary text-primary-foreground" : "hover:bg-secondary"
    }`;
  const dates = new Map(data.matches.map((m) => [m.match.match_id, m.match.date]));
  const clock = (s: number) =>
    `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  const isKeeper = player.positions.includes("goalkeeper");

  const tiles: [string, ReactNode][] = [
    [tStats("goals"), <Num key="g" value={c.goals} />],
    [tStats("passesShort"), <Ratio key="p" made={c.passes_completed} total={c.passes} />],
    [tStats("shots"), <Num key="s" value={c.shots} />],
    [tStats("dribblesShort"), <Ratio key="d" made={c.dribbles_won} total={c.dribbles} />],
    [tStats("tacklesShort"), <Ratio key="t" made={c.tackles_won} total={c.tackles} />],
    [tStats("dribbled_past"), <Num key="dp" value={c.dribbled_past} />],
    [tStats("touches"), <Num key="to" value={c.touches} />],
    ...(isKeeper
      ? [[tStats("saves"), <Num key="sv" value={c.saves} />] as [string, ReactNode]]
      : []),
  ];

  return (
    <div className="space-y-8">
      <div className="flex items-center gap-4">
        <span className="flex size-14 items-center justify-center rounded-full bg-primary font-heading text-xl font-bold text-primary-foreground tabular-nums">
          {player.shirt_number ?? "–"}
        </span>
        <div>
          <h1 className="font-heading text-2xl font-semibold tracking-tight">
            {player.display_name}
          </h1>
          <p className="text-sm text-muted-foreground">
            {player.positions.map((p) => tPos(p)).join(", ")}
            {!player.active && (
              <Badge variant="outline" className="ml-2">
                {tPlayers("inactive")}
              </Badge>
            )}
          </p>
        </div>
      </div>

      <Section
        title={t("totals")}
        aside={
          <span className="text-sm text-muted-foreground" title={t("observedHelp")}>
            {t("matchesPlayed", { count: totals.matches })} ·{" "}
            {t("observed", { value: Math.round(totals.observed_min) })}
          </span>
        }
      >
        <Card>
          <CardContent>
            <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              {tiles.map(([label, value]) => (
                <div key={label} className="rounded-lg bg-secondary/60 p-3">
                  <dt className="text-xs text-muted-foreground">{label}</dt>
                  <dd className="font-heading text-xl font-semibold tabular-nums">{value}</dd>
                </div>
              ))}
            </dl>
          </CardContent>
        </Card>
      </Section>

      <Section title={t("running")}>
        <Card>
          <CardContent className="space-y-3">
            <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3">
              {running.map(([label, value]) => (
                <div key={label} className="rounded-lg bg-secondary/60 p-3">
                  <dt className="text-xs text-muted-foreground">{label}</dt>
                  <dd className="font-heading text-xl font-semibold tabular-nums">{value}</dd>
                </div>
              ))}
            </dl>
            <p className="text-xs text-muted-foreground">{tMatch("distanceNote")}</p>
          </CardContent>
        </Card>
        {data.matches.length > 0 && (
          <div className="overflow-x-auto rounded-xl border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>{tPlayers("matchesPlayed")}</TableHead>
                  <TableHead className="text-right">{tStats("distanceMin")}</TableHead>
                  <TableHead className="text-right">{tStats("distanceEst")}</TableHead>
                  <TableHead className="text-right">{tStats("inView")}</TableHead>
                  <TableHead className="text-right">{tStats("topSpeed")}</TableHead>
                  <TableHead className="text-right">{tStats("sprints")}</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.matches.map((m) => (
                  <TableRow key={m.match.match_id}>
                    <TableCell>
                      <Link
                        href={`/matches/${m.match.match_id}`}
                        className="flex items-center gap-2 hover:underline"
                      >
                        <ResultBadge result={m.match.result} />
                        <span className="whitespace-nowrap">
                          <MatchDate date={m.match.date} style="short" />
                        </span>
                        <span className="truncate text-muted-foreground">
                          {m.match.opponent.name}
                        </span>
                      </Link>
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      <Km meters={m.distance.minimum_m} />
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      <Km meters={m.distance.estimated_m} />
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      <Percent
                        value={
                          m.distance.visibility_pct === null
                            ? null
                            : Math.round(m.distance.visibility_pct)
                        }
                      />
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      <Kmh mps={m.distance.top_speed_mps} />
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      <Num value={m.distance.sprints} />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        )}
      </Section>

      <Section title={t("maps")} aside={data.pitch ? <HeatStyleToggle /> : undefined}>
        {data.matches.length > 1 && (
          <nav aria-label={t("mapsFor")} className="flex flex-wrap gap-2">
            <Link href={`/players/${playerId}`} scroll={false} className={chip(!one)}>
              {t("allMatches")}
            </Link>
            {data.matches.map((m) => (
              <Link
                key={m.match.match_id}
                href={`/players/${playerId}?match=${m.match.match_id}`}
                scroll={false}
                className={chip(one?.match.match_id === m.match.match_id)}
              >
                <MatchDate date={m.match.date} style="short" /> · {m.match.opponent.name}
              </Link>
            ))}
          </nav>
        )}
        {data.pitch && (heatmap || touches.length) ? (
          <div className="grid gap-4 lg:grid-cols-2">
            {heatmap && (
              <MapCard
                title={t("heatmap")}
                sub={tMatch("seenFor", { value: Math.round(heatmap.seconds / 60) })}
                footer={
                  <HeatLegend
                    low={tMatch("less")}
                    high={tMatch("more", {
                      value: format.number(heatMax * 100, { maximumFractionDigits: 1 }),
                    })}
                  />
                }
              >
                <HeatPitch
                  pitch={data.pitch}
                  grid={heatmap}
                  max={heatMax}
                  label={t("heatmap")}
                  attack={tMatch("attacking")}
                  cellTitle={(share) =>
                    tMatch("cellShare", {
                      value: format.number(share * 100, { maximumFractionDigits: 1 }),
                    })
                  }
                />
              </MapCard>
            )}
            <MapCard title={t("touchMap")} sub={t("touchCount", { count: touches.length })}>
              <TouchPitch
                pitch={data.pitch}
                touches={touches}
                label={t("touchMap")}
                attack={tMatch("attacking")}
                touchTitle={(tp) =>
                  t("touchTitle", {
                    date: format.dateTime(new Date(`${dates.get(tp.match_id)}T00:00:00Z`), {
                      day: "numeric",
                      month: "short",
                    }),
                    period: tp.period,
                    time: clock(tp.t),
                  })
                }
              />
            </MapCard>
          </div>
        ) : (
          <p className="text-muted-foreground">{t("noMaps")}</p>
        )}
      </Section>

      <Section title={t("byMatch")}>
        {data.matches.length ? (
          <div className="overflow-x-auto rounded-xl border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>{tPlayers("matchesPlayed")}</TableHead>
                  <TableHead className="text-right">{tStats("minutes")}</TableHead>
                  <TableHead className="text-right">{tStats("goals")}</TableHead>
                  <TableHead className="text-right">{tStats("shots")}</TableHead>
                  <TableHead className="text-right">{tStats("passesShort")}</TableHead>
                  <TableHead className="text-right">{tStats("dribblesShort")}</TableHead>
                  <TableHead className="text-right">{tStats("tacklesShort")}</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.matches.map((m) => (
                  <TableRow key={m.match.match_id}>
                    <TableCell>
                      <Link
                        href={`/matches/${m.match.match_id}`}
                        className="flex items-center gap-2 hover:underline"
                      >
                        <ResultBadge result={m.match.result} />
                        <span className="whitespace-nowrap">
                          <MatchDate date={m.match.date} style="short" />
                        </span>
                        <span className="truncate text-muted-foreground">
                          {m.match.opponent.name}
                        </span>
                      </Link>
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      <Num value={m.observed_min} />
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      <Num value={m.counts.goals} />
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      <Num value={m.counts.shots} />
                    </TableCell>
                    <TableCell className="text-right">
                      <Ratio made={m.counts.passes_completed} total={m.counts.passes} />
                    </TableCell>
                    <TableCell className="text-right">
                      <Ratio made={m.counts.dribbles_won} total={m.counts.dribbles} />
                    </TableCell>
                    <TableCell className="text-right">
                      <Ratio made={m.counts.tackles_won} total={m.counts.tackles} />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        ) : (
          <p className="text-muted-foreground">{t("noMatches")}</p>
        )}
      </Section>

      <ComingSoon what={t("visualsSoon")} phase="W2" />
    </div>
  );
}
