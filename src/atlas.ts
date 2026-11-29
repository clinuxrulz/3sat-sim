/**
 * Binary reflected Gray code helpers for the slice atlas.
 *
 * A Gray code changes exactly one bit between successive values. The tile
 * index uses it to choose one sign per variable, so moving to the next tile
 * flips one signed variable rather than jumping to an unrelated projection.
 */

export function grayCode(index: number): number {
  return index ^ (index >>> 1);
}

export function atlasBits(gridSize: number): number {
  return Math.max(1, Math.ceil(Math.log2(Math.max(1, gridSize * gridSize))));
}

export function atlasCode(index: number, gridSize: number): string {
  return grayCode(index).toString(2).padStart(atlasBits(gridSize), "0");
}

export type AtlasVectors = {
  u: Float64Array;
  v: Float64Array;
  code: string;
  bits: number;
};

function signVector(
  gray: number,
  bits: number,
  n: number,
  seed: number,
): Float64Array {
  const vector = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    let parity = 0;
    for (let b = 0; b < bits; b++) {
      if ((b + seed) % n !== k) continue;
      parity ^= (gray >>> b) & 1;
    }
    vector[k] = parity ? -1 : 1;
  }

  let norm = 0;
  for (let k = 0; k < n; k++) norm += vector[k]! * vector[k]!;
  const inv = 1 / Math.sqrt(Math.max(norm, 1e-12));
  for (let k = 0; k < n; k++) vector[k] = vector[k]! * inv;
  return vector;
}

/**
 * A 2-D contrast plane for one atlas tile. `u` is the Gray-coded sign vector;
 * `v` is a second sign vector one bit away, orthogonalised against `u`.
 */
export function atlasVectors(
  index: number,
  gridSize: number,
  n: number,
  seed = 0,
): AtlasVectors {
  const bits = atlasBits(gridSize);
  const gray = grayCode(index);
  const u = signVector(gray, bits, n, seed);
  const t = signVector(gray ^ 1, bits, n, seed);

  let dot = 0;
  for (let k = 0; k < n; k++) dot += u[k]! * t[k]!;
  const v = new Float64Array(n);
  for (let k = 0; k < n; k++) v[k] = t[k]! - dot * u[k]!;

  let norm = 0;
  for (let k = 0; k < n; k++) norm += v[k]! * v[k]!;
  if (norm < 1e-9) {
    // Only possible for a one-variable system; keep a usable basis anyway.
    for (let k = 0; k < n; k++) v[k] = k === 0 ? 0 : 1;
    norm = 0;
    for (let k = 0; k < n; k++) norm += v[k]! * v[k]!;
  }
  const inv = 1 / Math.sqrt(Math.max(norm, 1e-12));
  for (let k = 0; k < n; k++) v[k] = v[k]! * inv;

  return {
    u,
    v,
    code: gray.toString(2).padStart(bits, "0"),
    bits,
  };
}
