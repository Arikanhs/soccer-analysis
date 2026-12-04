import { getTranslations } from "next-intl/server";
import { notFound } from "next/navigation";
import type { ReactNode } from "react";

import { ComingSoon, MatchDate, Num, Ratio, ResultBadge, Section } from "@/components/display";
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

type Props = { params: Promise<{ locale: string; playerId: string }> };

export default async function PlayerPage({ params }: Props) {
  const { playerId } = await params;
  const data = await getPlayer(getDb(), playerId);
  if (!data) notFound();
  const t = await getTranslations("player");
  const tStats = await getTranslations("stats");
  const tPos = await getTranslations("positions");
  const tPlayers = await getTranslations("players");
  const { player, totals } = data;
  const c = totals.counts;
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
