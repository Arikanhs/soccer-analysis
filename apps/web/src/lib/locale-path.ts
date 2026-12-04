/** Splits /en/matches into ("en", "/matches"); Turkish paths have no prefix. */
export function splitLocale(pathname: string): { locale: "tr" | "en"; path: string } {
  for (const locale of ["en", "tr"] as const) {
    if (pathname === `/${locale}` || pathname.startsWith(`/${locale}/`)) {
      return { locale, path: pathname.slice(locale.length + 1) || "/" };
    }
  }
  return { locale: "tr", path: pathname };
}
