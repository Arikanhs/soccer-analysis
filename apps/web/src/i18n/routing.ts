import { defineRouting } from "next-intl/routing";

export const routing = defineRouting({
  locales: ["tr", "en"],
  defaultLocale: "tr",
  // Turkish URLs have no prefix (/matches); English ones do (/en/matches).
  localePrefix: "as-needed",
  // Turkish for everyone unless they pick English, whatever their phone's language is.
  localeDetection: false,
});

export type Locale = (typeof routing.locales)[number];
