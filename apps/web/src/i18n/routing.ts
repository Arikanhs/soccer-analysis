import { defineRouting } from "next-intl/routing";

export const routing = defineRouting({
  locales: ["en", "tr"],
  defaultLocale: "en",
  // English URLs have no prefix (/matches); Turkish ones do (/tr/matches).
  localePrefix: "as-needed",
  // English for everyone unless they pick Turkish, whatever their phone's language is.
  localeDetection: false,
});

export type Locale = (typeof routing.locales)[number];
