import type { MatchDoc, PitchGeometry } from "./generated/contract";

/** A point in pitch meters. */
export interface Point {
  x: number;
  y: number;
}

type PitchSize = Pick<PitchGeometry, "length_m" | "width_m">;

/**
 * Turn a point 180° around the centre spot. Every published coordinate is in the
 * our-attack frame (we attack toward +x); use this to show a point the way the
 * opponent attacked it.
 */
export function mirror(p: Point, pitch: PitchSize): Point {
  return { x: pitch.length_m - p.x, y: pitch.width_m - p.y };
}

/** Meters to 0–1 fractions of the pitch (x along the length, y across the width). */
export function normalize(p: Point, pitch: PitchSize): Point {
  return { x: p.x / pitch.length_m, y: p.y / pitch.width_m };
}

/** Where to play a match moment on YouTube: video id and start second. */
export function youtubeMoment(
  match: Pick<MatchDoc, "periods">,
  period: number,
  t: number,
): { videoId: string; seconds: number } {
  const info = match.periods.find((p) => p.period === period);
  if (!info) {
    throw new Error(`period ${period} is not in this match`);
  }
  return { videoId: info.youtube_id, seconds: info.youtube_offset_s + t };
}
