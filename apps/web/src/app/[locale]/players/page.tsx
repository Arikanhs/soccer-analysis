import { getTranslations } from "next-intl/server";

import { Num } from "@/components/display";
import { Badge } from "@/components/ui/badge";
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
import { listPlayers } from "@/lib/queries";

export default async function PlayersPage() {
  const t = await getTranslations("players");
  const tPos = await getTranslations("positions");
  const { players } = await listPlayers(getDb());
  return (
    <div className="space-y-6">
      <h1 className="font-heading text-2xl font-semibold tracking-tight">{t("title")}</h1>
      {players.length ? (
        <div className="overflow-x-auto rounded-xl border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead className="w-12 text-right">{t("number")}</TableHead>
                <TableHead>{t("name")}</TableHead>
                <TableHead className="hidden sm:table-cell">{t("positions")}</TableHead>
                <TableHead className="text-right">{t("matchesPlayed")}</TableHead>
                <TableHead className="text-right">{t("goals")}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {players.map((p) => (
                <TableRow key={p.player_id}>
                  <TableCell className="text-right font-mono text-muted-foreground tabular-nums">
                    {p.shirt_number ?? "–"}
                  </TableCell>
                  <TableCell>
                    <Link href={`/players/${p.player_id}`} className="font-medium hover:underline">
                      {p.display_name}
                    </Link>
                    {!p.active && (
                      <Badge variant="outline" className="ml-2">
                        {t("inactive")}
                      </Badge>
                    )}
                    <span className="block text-xs text-muted-foreground sm:hidden">
                      {p.positions.map((pos) => tPos(pos)).join(", ")}
                    </span>
                  </TableCell>
                  <TableCell className="hidden text-muted-foreground sm:table-cell">
                    {p.positions.map((pos) => tPos(pos)).join(", ")}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{p.matches_played}</TableCell>
                  <TableCell className="text-right tabular-nums">
                    <Num value={p.goals} />
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      ) : (
        <p className="text-muted-foreground">{t("empty")}</p>
      )}
    </div>
  );
}
