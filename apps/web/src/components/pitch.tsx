/**
 * The pitch from above, in meters, drawn as SVG on the server: markings from match.json's
 * pitch, and on top either a heatmap (share of time per cell) or touches (dots linked to their
 * YouTube moment). We attack toward +x (right), shown by an arrow under the pitch; the camera's
 * side (y = 0) is at the bottom, as in the video. Hover shows each cell's or touch's value.
 *
 * Two looks, switched by `data-heat` on <html> (HeatStyleToggle; colours in globals.css): plain
 * (a pale pitch, one green hue light to dark) and turf (a green pitch, red to purple heat). Each
 * cell carries its share of the darkest as `--u` (0 to 1), so the switch needs no new render.
 */
import type { PitchGeometry } from "@saha/contract";
import type { CSSProperties, ReactNode } from "react";

import type { HeatGrid, TouchPoint } from "@/lib/api-schemas";

const PAD = 1.2;
const STRIPE_M = 4; // the turf look's mowing stripes

export function HeatLegend({ low, high }: { low: string; high: string }) {
  return (
    <div className="flex items-center gap-2 text-xs text-muted-foreground">
      <span>{low}</span>
      <span aria-hidden className="heat-ramp h-2 w-24 rounded-full" />
      <span>{high}</span>
    </div>
  );
}

function Markings({ pitch }: { pitch: PitchGeometry }) {
  const L = pitch.length_m;
  const W = pitch.width_m;
  const line = { className: "pitch-line", strokeWidth: 0.1, fill: "none" };
  const box = pitch.penalty_area;
  const goalW = pitch.goal_width_m;
  return (
    <g aria-hidden>
      <line x1={L / 2} y1={0} x2={L / 2} y2={W} {...line} />
      <circle cx={L / 2} cy={W / 2} r={pitch.center_circle_radius_m} {...line} />
      <circle cx={L / 2} cy={W / 2} r={0.18} className="pitch-spot" />
      {box && (
        <>
          <rect
            x={0}
            y={(W - box.width_m) / 2}
            width={box.depth_m}
            height={box.width_m}
            {...line}
          />
          <rect
            x={L - box.depth_m}
            y={(W - box.width_m) / 2}
            width={box.depth_m}
            height={box.width_m}
            {...line}
          />
        </>
      )}
      {pitch.full_width_line_offset_m !== null && (
        <>
          {[pitch.full_width_line_offset_m, L - pitch.full_width_line_offset_m].map((x) => (
            <line key={x} x1={x} y1={0} x2={x} y2={W} {...line} strokeDasharray="0.6 0.6" />
          ))}
        </>
      )}
      {[-0.9, L].map((x) => (
        <rect
          key={x}
          x={x}
          y={(W - goalW) / 2}
          width={0.9}
          height={goalW}
          className="pitch-goal"
          strokeWidth={0.12}
        />
      ))}
    </g>
  );
}

/** Under the pitch: the way we attack (always to the right: the maps are turned so). */
function AttackArrow({ label }: { label: string }) {
  return (
    <div className="flex items-center gap-2 px-[2%] text-xs font-medium text-muted-foreground">
      <span aria-hidden className="h-0.5 flex-1 rounded-full bg-current opacity-40" />
      <span className="whitespace-nowrap">{label}</span>
      <span aria-hidden className="flex flex-[2] items-center">
        <span className="h-0.5 flex-1 rounded-l-full bg-current opacity-70" />
        <svg viewBox="0 0 10 10" className="-ml-px size-3 fill-current opacity-70">
          <path d="M0 0 L10 5 L0 10 Z" />
        </svg>
      </span>
    </div>
  );
}

function Frame({
  pitch,
  label,
  children,
}: {
  pitch: PitchGeometry;
  label: string;
  children: ReactNode;
}) {
  const L = pitch.length_m;
  const W = pitch.width_m;
  const r = Math.min(pitch.corner_radius_m, W / 2);
  const id = `pitch-${Math.round(L * 100)}-${Math.round(W * 100)}-${Math.round(r * 100)}`;
  const stripes = Array.from({ length: Math.ceil(L / STRIPE_M) }, (_, i) => i).filter(
    (i) => i % 2 === 1,
  );
  return (
    <svg
      viewBox={`${-PAD} ${-PAD} ${L + 2 * PAD} ${W + 2 * PAD}`}
      role="img"
      aria-label={label}
      className="h-auto w-full"
    >
      <defs>
        <clipPath id={id}>
          <rect x={0} y={0} width={L} height={W} rx={r} ry={r} />
        </clipPath>
      </defs>
      <rect x={0} y={0} width={L} height={W} rx={r} ry={r} className="pitch-floor" />
      {/* flip y so the camera's side (y = 0) is at the bottom */}
      <g transform={`translate(0 ${W}) scale(1 -1)`}>
        <g clipPath={`url(#${id})`}>
          <g aria-hidden className="pitch-stripes">
            {stripes.map((i) => (
              <rect key={i} x={i * STRIPE_M} y={0} width={STRIPE_M} height={W} />
            ))}
          </g>
          {children}
        </g>
        <Markings pitch={pitch} />
      </g>
      <rect
        x={0}
        y={0}
        width={L}
        height={W}
        rx={r}
        ry={r}
        fill="none"
        className="pitch-edge"
        strokeWidth={0.18}
      />
    </svg>
  );
}

export function HeatPitch({
  pitch,
  grid,
  max,
  label,
  attack,
  cellTitle,
}: {
  pitch: PitchGeometry;
  grid: HeatGrid;
  /** The share drawn darkest: the same for maps shown side by side, so they compare. */
  max: number;
  label: string;
  /** The arrow's words under the pitch ("We attack"). */
  attack: string;
  cellTitle: (share: number) => string;
}) {
  const cw = pitch.length_m / grid.cols;
  const ch = pitch.width_m / grid.rows;
  return (
    <div className="space-y-1">
      <Frame pitch={pitch} label={label}>
        {grid.cells.map((share, k) => {
          if (share <= 0) return null;
          const c = k % grid.cols;
          const r = Math.floor(k / grid.cols);
          const u = max > 0 ? Math.min(1, share / max) : 0;
          return (
            <rect
              key={k}
              x={c * cw}
              y={r * ch}
              width={cw + 0.02}
              height={ch + 0.02}
              className="heat-cell"
              style={{ "--u": u.toFixed(3) } as CSSProperties}
            >
              <title>{cellTitle(share)}</title>
            </rect>
          );
        })}
      </Frame>
      <AttackArrow label={attack} />
    </div>
  );
}

export function TouchPitch({
  pitch,
  touches,
  label,
  attack,
  touchTitle,
}: {
  pitch: PitchGeometry;
  touches: TouchPoint[];
  label: string;
  attack: string;
  touchTitle: (t: TouchPoint) => string;
}) {
  return (
    <div className="space-y-1">
      <Frame pitch={pitch} label={label}>
        {touches.map((t, k) => (
          <a
            key={k}
            href={`https://www.youtube.com/watch?v=${t.youtube_id}&t=${Math.floor(t.youtube_t)}s`}
            target="_blank"
            rel="noreferrer"
          >
            <title>{touchTitle(t)}</title>
            <circle cx={t.x} cy={t.y} r={1.1} fill="transparent" />
            <circle cx={t.x} cy={t.y} r={0.45} className="touch-dot" strokeWidth={0.15} />
          </a>
        ))}
      </Frame>
      <AttackArrow label={attack} />
    </div>
  );
}
