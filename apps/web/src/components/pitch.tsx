/**
 * The pitch from above, in meters, drawn as SVG on the server: markings from match.json's
 * pitch, and on top either a heatmap (share of time per cell, one green hue light to dark) or
 * touches (dots linked to their YouTube moment). We attack toward +x (right); the camera's side
 * (y = 0) is at the bottom, as in the video. Hover shows each cell's or touch's value.
 */
import type { PitchGeometry } from "@saha/contract";
import type { ReactNode } from "react";

import type { HeatGrid, TouchPoint } from "@/lib/api-schemas";

const PAD = 1.2;
const HUE = 152; // the site's primary green

/** Sequential, one hue: near zero light (recedes toward the pitch), the most time dark. */
export function heatColor(share: number, max: number): string {
  const u = max > 0 ? Math.min(1, share / max) : 0;
  const l = 0.94 - 0.56 * u;
  const c = 0.035 + 0.085 * u;
  return `oklch(${l.toFixed(3)} ${c.toFixed(3)} ${HUE})`;
}

export function HeatLegend({ max, low, high }: { max: number; low: string; high: string }) {
  const stops = [0, 0.25, 0.5, 0.75, 1].map((u) => `${heatColor(u * max, max)} ${u * 100}%`);
  return (
    <div className="flex items-center gap-2 text-xs text-muted-foreground">
      <span>{low}</span>
      <span
        aria-hidden
        className="h-2 w-24 rounded-full"
        style={{ background: `linear-gradient(to right, ${stops.join(", ")})` }}
      />
      <span>{high}</span>
    </div>
  );
}

function Markings({ pitch }: { pitch: PitchGeometry }) {
  const L = pitch.length_m;
  const W = pitch.width_m;
  const line = { stroke: "oklch(0.3 0.02 152 / 0.45)", strokeWidth: 0.1, fill: "none" };
  const box = pitch.penalty_area;
  const goalW = pitch.goal_width_m;
  return (
    <g aria-hidden>
      <line x1={L / 2} y1={0} x2={L / 2} y2={W} {...line} />
      <circle cx={L / 2} cy={W / 2} r={pitch.center_circle_radius_m} {...line} />
      <circle cx={L / 2} cy={W / 2} r={0.18} fill={line.stroke} />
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
          fill="oklch(0.3 0.02 152 / 0.12)"
          stroke="oklch(0.3 0.02 152 / 0.6)"
          strokeWidth={0.12}
        />
      ))}
    </g>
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
      <rect x={0} y={0} width={L} height={W} rx={r} ry={r} fill="oklch(0.985 0.004 152)" />
      {/* flip y so the camera's side (y = 0) is at the bottom */}
      <g transform={`translate(0 ${W}) scale(1 -1)`}>
        <g clipPath={`url(#${id})`}>{children}</g>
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
        stroke="oklch(0.55 0 0)"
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
  cellTitle,
}: {
  pitch: PitchGeometry;
  grid: HeatGrid;
  /** The share drawn darkest: the same for maps shown side by side, so they compare. */
  max: number;
  label: string;
  cellTitle: (share: number) => string;
}) {
  const cw = pitch.length_m / grid.cols;
  const ch = pitch.width_m / grid.rows;
  return (
    <Frame pitch={pitch} label={label}>
      {grid.cells.map((share, k) => {
        if (share <= 0) return null;
        const c = k % grid.cols;
        const r = Math.floor(k / grid.cols);
        return (
          <rect
            key={k}
            x={c * cw}
            y={r * ch}
            width={cw + 0.02}
            height={ch + 0.02}
            fill={heatColor(share, max)}
          >
            <title>{cellTitle(share)}</title>
          </rect>
        );
      })}
    </Frame>
  );
}

export function TouchPitch({
  pitch,
  touches,
  label,
  touchTitle,
}: {
  pitch: PitchGeometry;
  touches: TouchPoint[];
  label: string;
  touchTitle: (t: TouchPoint) => string;
}) {
  return (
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
          <circle
            cx={t.x}
            cy={t.y}
            r={0.45}
            fill="oklch(0.46 0.12 152)"
            fillOpacity={0.85}
            stroke="oklch(0.985 0.004 152)"
            strokeWidth={0.15}
          />
        </a>
      ))}
    </Frame>
  );
}
