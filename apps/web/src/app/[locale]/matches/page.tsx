import { getTranslations } from "next-intl/server";

import { MatchRow } from "@/components/display";
import { getDb } from "@/db/client";
import { getTeam, listMatches } from "@/lib/queries";
import { siteTeamName } from "@/lib/site";

export default async function MatchesPage() {
  const t = await getTranslations("matches");
  const db = getDb();
  const [{ matches }, team] = await Promise.all([listMatches(db), getTeam(db, siteTeamName())]);
  return (
    <div className="space-y-6">
      <h1 className="font-heading text-2xl font-semibold tracking-tight">{t("title")}</h1>
      {matches.length ? (
        <ul className="space-y-2">
          {matches.map((m) => (
            <li key={m.match_id}>
              <MatchRow match={m} teamName={team.name} />
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-muted-foreground">{t("empty")}</p>
      )}
    </div>
  );
}
