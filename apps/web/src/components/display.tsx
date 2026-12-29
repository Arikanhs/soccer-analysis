import { getFormatter, getTranslations } from "next-intl/server";
import type { ReactNode } from "react";

import { Badge } from "@/components/ui/badge";
import { Link } from "@/i18n/navigation";
import type { MatchSummary, Result } from "@/lib/api-schemas";
import { cn } from "@/lib/utils";

/** A plain match date (YYYY-MM-DD) as the reader's locale writes it. */
export async function MatchDate({
  date,
  style = "long",
}: {
  date: string;
  style?: "long" | "short";
}) {
  const format = await getFormatter();
  const d = new Date(`${date}T00:00:00Z`);
  return (
    <time dateTime={date}>
      {format.dateTime(
        d,
        style === "long"
          ? { day: "numeric", month: "long", year: "numeric" }
          : { day: "numeric", month: "short" },
      )}
    </time>
  );
}

/** A number, or a dash when it wasn't measured. Never a made-up zero. */
export async function Num({
  value,
  digits = 0,
}: {
  value: number | null | undefined;
  digits?: number;
}) {
  if (value === null || value === undefined) return <NotMeasured />;
  const format = await getFormatter();
  return <>{format.number(value, { maximumFractionDigits: digits })}</>;
}

/** "made/attempted", e.g. completed passes over passes. */
/** `made/total`, or `made` alone where the total isn't known (pass attempts: a pass cut out
 * can't be told from a dribble lost, so only passes that reached a teammate are counted). */
export async function Ratio({ made, total }: { made: number | null; total: number | null }) {
  if (made === null) return <NotMeasured />;
  if (total === null) return <span className="tabular-nums">{made}</span>;
  return (
    <span className="tabular-nums">
      {made}/{total}
    </span>
  );
}

export async function Percent({ value }: { value: number | null }) {
  if (value === null) return <NotMeasured />;
  const t = await getTranslations("common");
  const format = await getFormatter();
  return <>{t("percent", { value: format.number(value, { maximumFractionDigits: 1 }) })}</>;
}

/** Meters shown in km, or a dash when not measured. */
export async function Km({ meters }: { meters: number | null | undefined }) {
  if (meters === null || meters === undefined) return <NotMeasured />;
  const t = await getTranslations("stats");
  const format = await getFormatter();
  const value = format.number(meters / 1000, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  return <span className="whitespace-nowrap">{t("km", { value })}</span>;
}

/** Meters per second shown in km/h, or a dash when not measured. */
export async function Kmh({ mps }: { mps: number | null | undefined }) {
  if (mps === null || mps === undefined) return <NotMeasured />;
  const t = await getTranslations("stats");
  const format = await getFormatter();
  const value = format.number(mps * 3.6, { maximumFractionDigits: 1 });
  return <span className="whitespace-nowrap">{t("kmh", { value })}</span>;
}

/** A titled box around a map or chart. */
export function MapCard({
  title,
  tools,
  sub,
  footer,
  children,
}: {
  title: ReactNode;
  /** Beside the title, such as the maps' look switch. */
  tools?: ReactNode;
  sub?: ReactNode;
  footer?: ReactNode;
  children: ReactNode;
}) {
  return (
    <figure className="space-y-2 rounded-xl border bg-card p-3">
      <figcaption className="flex flex-wrap items-center justify-between gap-2 text-sm">
        <span className="flex items-center gap-3">
          <span className="font-medium">{title}</span>
          {tools}
        </span>
        {sub && <span className="text-xs text-muted-foreground">{sub}</span>}
      </figcaption>
      {children}
      {footer}
    </figure>
  );
}

export function NotMeasured() {
  return <span className="text-muted-foreground">—</span>;
}

const RESULT_STYLE: Record<Result, string> = {
  win: "bg-win text-white",
  draw: "bg-draw text-white",
  loss: "bg-loss text-white",
};

export async function ResultBadge({ result, long = false }: { result: Result; long?: boolean }) {
  const t = await getTranslations("result");
  return (
    <span
      title={t(`long.${result}`)}
      className={cn(
        "inline-flex min-w-6 items-center justify-center rounded-md px-1.5 py-0.5 text-xs font-semibold",
        RESULT_STYLE[result],
      )}
    >
      {long ? t(`long.${result}`) : t(`short.${result}`)}
    </span>
  );
}

export async function DemoBadge() {
  const t = await getTranslations("demo");
  return (
    <Badge variant="outline" className="border-dashed">
      {t("badge")}
    </Badge>
  );
}

export async function DemoBanner() {
  const t = await getTranslations("demo");
  return (
    <div role="note" className="border-b border-dashed bg-amber-50 text-amber-950">
      <p className="mx-auto max-w-5xl px-4 py-2 text-sm">{t("banner")}</p>
    </div>
  );
}

export async function ComingSoon({ what, phase }: { what: string; phase: string }) {
  const t = await getTranslations("common");
  return (
    <div className="rounded-xl border border-dashed p-4 text-sm text-muted-foreground">
      <p className="font-medium text-foreground">{what}</p>
      <p>{t("comingIn", { phase })}</p>
    </div>
  );
}

export function Section({
  title,
  children,
  aside,
}: {
  title: string;
  children: ReactNode;
  aside?: ReactNode;
}) {
  return (
    <section className="space-y-3">
      <div className="flex items-baseline justify-between gap-2">
        <h2 className="font-heading text-lg font-semibold">{title}</h2>
        {aside}
      </div>
      {children}
    </section>
  );
}

/** One row in a list of matches; the whole row links to the match page. */
export async function MatchRow({ match, teamName }: { match: MatchSummary; teamName: string }) {
  const t = await getTranslations("matches");
  return (
    <Link
      href={`/matches/${match.match_id}`}
      className="flex items-center gap-3 rounded-xl border bg-card p-3 transition-colors hover:bg-secondary/60 sm:p-4"
    >
      <ResultBadge result={match.result} />
      <div className="min-w-0 flex-1">
        <p className="truncate font-medium">
          {teamName} <span className="text-muted-foreground">–</span> {match.opponent.name}
        </p>
        <p className="truncate text-sm text-muted-foreground">
          <MatchDate date={match.date} />
          {match.competition && <> · {match.competition}</>}
        </p>
      </div>
      <div className="text-right">
        <p className="font-heading text-xl font-semibold tabular-nums">
          {match.score.us}–{match.score.opponent}
        </p>
        <p className="text-xs text-muted-foreground" title={t("coverage")}>
          <Percent value={match.coverage_pct} />
        </p>
      </div>
      {match.synthetic && (
        <span className="hidden sm:inline">
          <DemoBadge />
        </span>
      )}
    </Link>
  );
}
