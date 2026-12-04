"use client";

import { useTranslations } from "next-intl";

import { Link, usePathname } from "@/i18n/navigation";
import { cn } from "@/lib/utils";

const ITEMS = [
  { href: "/", key: "home" },
  { href: "/matches", key: "matches" },
  { href: "/players", key: "players" },
] as const;

export function MainNav({ admin }: { admin: boolean }) {
  const t = useTranslations("nav");
  const pathname = usePathname();
  const items = admin ? [...ITEMS, { href: "/admin", key: "admin" } as const] : ITEMS;
  return (
    <nav aria-label={t("menu")} className="-mx-1 flex gap-1 overflow-x-auto">
      {items.map(({ href, key }) => {
        const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
        return (
          <Link
            key={href}
            href={href}
            aria-current={active ? "page" : undefined}
            className={cn(
              "rounded-md px-3 py-1.5 text-sm font-medium whitespace-nowrap",
              active
                ? "bg-secondary text-foreground"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            {t(key)}
          </Link>
        );
      })}
    </nav>
  );
}
