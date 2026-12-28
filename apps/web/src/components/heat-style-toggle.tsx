"use client";

/**
 * Switches the maps' look (components/pitch.tsx, colours in globals.css) for every map at once:
 * `data-heat` on <html>, remembered in a cookie the layout reads, so the next page opens in it.
 */
import { useTranslations } from "next-intl";
import { useSyncExternalStore } from "react";

import { HEAT_COOKIE, HEAT_LOOKS, type HeatLook } from "@/lib/heat-look";
import { cn } from "@/lib/utils";

const listeners = new Set<() => void>();

function subscribe(onChange: () => void) {
  listeners.add(onChange);
  return () => listeners.delete(onChange);
}

const current = (): HeatLook =>
  document.documentElement.dataset.heat === "turf" ? "turf" : "plain";

function choose(look: HeatLook) {
  if (look === "plain") delete document.documentElement.dataset.heat;
  else document.documentElement.dataset.heat = look;
  document.cookie = `${HEAT_COOKIE}=${look}; path=/; max-age=31536000; samesite=lax`;
  listeners.forEach((l) => l());
}

/** `initial`: the look the server rendered (HeatStyleSwitch reads the cookie), so the right
 * button is marked from the first paint. */
export function HeatStyleToggle({ initial }: { initial: HeatLook }) {
  const t = useTranslations("maps");
  const look = useSyncExternalStore(subscribe, current, () => initial);
  return (
    <div role="group" aria-label={t("look")} className="flex rounded-lg border p-0.5 text-xs">
      {HEAT_LOOKS.map((l) => (
        <button
          key={l}
          type="button"
          aria-pressed={look === l}
          onClick={() => choose(l)}
          className={cn(
            "flex items-center gap-1.5 rounded-md px-2 py-1 font-medium",
            look === l
              ? "bg-primary text-primary-foreground"
              : "text-muted-foreground hover:text-foreground",
          )}
        >
          <span
            aria-hidden
            className="size-2.5 rounded-full"
            style={{
              background:
                l === "turf"
                  ? "linear-gradient(135deg, oklch(0.6 0.11 145) 45%, oklch(0.45 0.22 340) 55%)"
                  : "linear-gradient(135deg, oklch(0.94 0.035 152) 45%, oklch(0.38 0.12 152) 55%)",
            }}
          />
          {t(l)}
        </button>
      ))}
    </div>
  );
}
