import type { Metadata, Viewport } from "next";
import { Geist } from "next/font/google";
import { hasLocale, NextIntlClientProvider } from "next-intl";
import { getTranslations, setRequestLocale } from "next-intl/server";
import { notFound } from "next/navigation";
import type { ReactNode } from "react";

import { DemoBanner } from "@/components/display";
import { SiteHeader } from "@/components/site-header";
import { getDb } from "@/db/client";
import { routing } from "@/i18n/routing";
import { getTeam } from "@/lib/queries";
import { getSession } from "@/lib/session";
import { siteTeamName } from "@/lib/site";

import "../globals.css";

const geist = Geist({ subsets: ["latin", "latin-ext"], variable: "--font-sans" });

type Props = { children: ReactNode; params: Promise<{ locale: string }> };

export const viewport: Viewport = { width: "device-width", initialScale: 1 };

export async function generateMetadata({ params }: Omit<Props, "children">): Promise<Metadata> {
  const { locale } = await params;
  const t = await getTranslations({ locale, namespace: "meta" });
  return {
    title: t("title", { team: siteTeamName() ?? "Saha" }),
    description: t("description"),
    // Private site: keep it out of search engines.
    robots: { index: false, follow: false },
  };
}

export default async function LocaleLayout({ children, params }: Props) {
  const { locale } = await params;
  if (!hasLocale(routing.locales, locale)) notFound();
  setRequestLocale(locale);

  const session = await getSession();
  const team = session ? await getTeam(getDb(), siteTeamName()) : null;
  const teamName = team?.name || siteTeamName() || "Saha";

  return (
    <html lang={locale} className={geist.variable}>
      <body className="min-h-dvh antialiased">
        <NextIntlClientProvider>
          <SiteHeader teamName={teamName} session={session} />
          {team?.data_mode === "demo" && <DemoBanner />}
          <main className="mx-auto max-w-5xl px-4 py-6 sm:py-8">{children}</main>
        </NextIntlClientProvider>
      </body>
    </html>
  );
}
