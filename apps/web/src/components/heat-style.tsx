import { cookies } from "next/headers";

import { HeatStyleToggle } from "@/components/heat-style-toggle";
import { HEAT_COOKIE, heatLook } from "@/lib/heat-look";

/** The maps' look switch, marked with the look the cookie remembers. */
export async function HeatStyleSwitch() {
  return <HeatStyleToggle initial={heatLook((await cookies()).get(HEAT_COOKIE)?.value)} />;
}
