import { getFormatter, getTranslations } from "next-intl/server";
import { notFound } from "next/navigation";

import { ComingSoon, DemoBadge, MatchDate, Section } from "@/components/display";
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
import { listImports } from "@/lib/queries";
import { getSession } from "@/lib/session";

export default async function AdminPage() {
  const session = await getSession();
  if (session?.role !== "admin") notFound();
  const t = await getTranslations("admin");
  const tm = await getTranslations("matches");
  const format = await getFormatter();
  const { imports } = await listImports(getDb());
  return (
    <div className="space-y-8">
      <h1 className="font-heading text-2xl font-semibold tracking-tight">{t("title")}</h1>
      <Section title={t("published")}>
        <div className="overflow-x-auto rounded-xl border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>{tm("date")}</TableHead>
                <TableHead>{tm("opponent")}</TableHead>
                <TableHead className="text-right">{t("version")}</TableHead>
                <TableHead className="text-right">{t("importedAt")}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {imports.map((m) => (
                <TableRow key={m.match_id}>
                  <TableCell className="whitespace-nowrap">
                    <Link href={`/matches/${m.match_id}`} className="hover:underline">
                      <MatchDate date={m.date} />
                    </Link>
                  </TableCell>
                  <TableCell>
                    {m.opponent} {m.synthetic && <DemoBadge />}
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{m.version}</TableCell>
                  <TableCell className="text-right whitespace-nowrap text-muted-foreground">
                    {format.dateTime(new Date(m.imported_at), {
                      dateStyle: "short",
                      timeStyle: "short",
                    })}{" "}
                    UTC
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </Section>
      <a href="/api/v1/openapi.json" className="text-sm font-medium text-primary hover:underline">
        {t("api")} →
      </a>
      <ComingSoon what={t("soon")} phase="W4" />
    </div>
  );
}
