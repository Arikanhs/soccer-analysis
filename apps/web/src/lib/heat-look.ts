/** The maps' two looks (components/pitch.tsx): the cookie that remembers the choice, read by the
 * layout to set `data-heat` on <html>, and set by HeatStyleToggle. */
export const HEAT_COOKIE = "heat-style";
export const HEAT_LOOKS = ["plain", "turf"] as const;
export type HeatLook = (typeof HEAT_LOOKS)[number];

export const heatLook = (value: string | undefined): HeatLook =>
  value === "turf" ? "turf" : "plain";
