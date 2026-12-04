import { getTranslations } from "next-intl/server";

import { MatchRow, Section } from "@/components/display";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { getDb } from "@/db/client";
import { Link } from "@/i18n/navigation";
import { getTeam } from "@/lib/queries";
import { siteTeamName } from "@/lib/site";

export default async function HomePage() {
  const t = await getTranslations("home");
  const team = await getTeam(getDb(), siteTeamName());
  const { record } = team;
  return (
    <div className="space-y-8">
      <h1 className="font-heading text-2xl font-semibold tracking-tight sm:text-3xl">
        {team.name}
      </h1>

      <Card>
        <CardHeader>
          <CardTitle>{t("record")}</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <dl className="grid grid-cols-4 gap-2 text-center">
            {(
              [
                ["played", record.played],
                ["win", record.won],
                ["draw", record.drawn],
                ["loss", record.lost],
              ] as const
            ).map(([key, value]) => (
              <div key={key} className="rounded-lg bg-secondary/60 p-2">
                <dt className="text-xs text-muted-foreground">
                  <RecordLabel kind={key} />
                </dt>
                <dd className="font-heading text-2xl font-semibold tabular-nums">{value}</dd>
              </div>
            ))}
          </dl>
          <p className="text-sm text-muted-foreground">
            {t("goals", { for: record.goals_for, against: record.goals_against })}
          </p>
        </CardContent>
      </Card>

      <Section title={t("latest")}>
        {team.latest_match ? (
          <MatchRow match={team.latest_match} teamName={team.name} />
        ) : (
          <p className="text-muted-foreground">{t("noMatches")}</p>
        )}
      </Section>

      <div className="flex flex-wrap gap-4 text-sm font-medium">
        <Link href="/matches" className="text-primary hover:underline">
          {t("allMatches")} →
        </Link>
        <Link href="/players" className="text-primary hover:underline">
          {t("allPlayers")} →
        </Link>
      </div>
    </div>
  );
}

async function RecordLabel({ kind }: { kind: "played" | "win" | "draw" | "loss" }) {
  const tMatches = await getTranslations("players");
  const tResult = await getTranslations("result.long");
  return <>{kind === "played" ? tMatches("matchesPlayed") : tResult(kind)}</>;
}
