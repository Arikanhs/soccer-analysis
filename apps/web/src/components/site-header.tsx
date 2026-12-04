import { getTranslations } from "next-intl/server";

import { logout } from "@/app/[locale]/actions";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Link } from "@/i18n/navigation";
import type { Session } from "@/lib/auth";

import { LocaleSwitcher } from "./locale-switcher";
import { MainNav } from "./main-nav";

export async function SiteHeader({
  teamName,
  session,
}: {
  teamName: string;
  session: Session | null;
}) {
  const t = await getTranslations("nav");
  return (
    <header className="sticky top-0 z-10 border-b bg-background/95 backdrop-blur">
      <div className="mx-auto flex max-w-5xl flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3">
        <Link href="/" className="font-heading text-lg font-semibold tracking-tight">
          {teamName}
        </Link>
        <div className="ml-auto flex items-center gap-2 sm:order-last">
          <LocaleSwitcher />
          {session && (
            <>
              <Badge variant="secondary">{t(`role.${session.role}`)}</Badge>
              <form action={logout}>
                <Button type="submit" variant="ghost" size="sm">
                  {t("logout")}
                </Button>
              </form>
            </>
          )}
        </div>
        {session && (
          <div className="w-full sm:w-auto">
            <MainNav admin={session.role === "admin"} />
          </div>
        )}
      </div>
    </header>
  );
}
