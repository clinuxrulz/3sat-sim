/**
 * A random 2-plane in R^n, with a slow ambient drift and an independent
 * in-plane spin. The plane is the pair of orthonormal vectors `u` and `v`;
 * everything the renderer shows is `(p·u, p·v)` plus the residual that depth-
 * cues the dimensions outside the slice.
 */
export class SliceBasis {
  readonly n: number;
  readonly u: Float64Array;
  readonly v: Float64Array;

  spin = 0;

  private driftI = 0;
  private driftJ = 1;
  private driftSign = 1;
  private driftCountdown = 0;

  constructor(n: number) {
    this.n = n;
    this.u = new Float64Array(n);
    this.v = new Float64Array(n);
    this.randomize();
  }

  randomize(): void {
    this.spin = 0;
    this.gaussianInto(this.u);
    this.gaussianInto(this.v);
    this.orthonormalize();
    this.pickDriftPair();
  }

  /** Installs a fixed, already orthonormal pair (used by the Gray atlas). */
  setVectors(u: Float64Array, v: Float64Array): void {
    this.u.set(u);
    this.v.set(v);
    this.spin = 0;
  }

  /** Advances the ambient Givens drift and the in-plane spin. */
  update(dt: number, driftSpeed: number, spinSpeed: number): void {
    this.spin += spinSpeed * dt;
    if (spinSpeed !== 0 && Math.abs(this.spin) > Math.PI * 2000) {
      this.spin %= Math.PI * 2;
    }

    if (driftSpeed === 0) return;

    this.driftCountdown -= dt;
    if (this.driftCountdown <= 0) this.pickDriftPair();

    const angle = driftSpeed * dt * this.driftSign;
    if (angle === 0) return;
    this.givens(this.u, this.driftI, this.driftJ, angle);
    this.givens(this.v, this.driftI, this.driftJ, angle);
  }

  /**
   * Writes the spun plane into `outU`/`outV`. The ambient drift changes the
   * plane; the spin only rotates the image inside it.
   */
  writeSpun(outU: Float32Array, outV: Float32Array): void {
    const c = Math.cos(this.spin);
    const s = Math.sin(this.spin);
    for (let k = 0; k < this.n; k++) {
      const uk = this.u[k]!;
      const vk = this.v[k]!;
      outU[k] = c * uk + s * vk;
      outV[k] = -s * uk + c * vk;
    }
    for (let k = this.n; k < outU.length; k++) {
      outU[k] = 0;
      outV[k] = 0;
    }
  }

  /** Returns the strongest variables of the spun basis, for the slice label. */
  topVariables(count = 2): { u: number[]; v: number[] } {
    const cu = Math.cos(this.spin);
    const su = Math.sin(this.spin);
    const uTop: number[] = [];
    const vTop: number[] = [];
    for (let k = 0; k < this.n; k++) {
      uTop.push(k);
      vTop.push(k);
    }
    uTop.sort(
      (a, b) =>
        Math.abs(cu * this.u[b]! + su * this.v[b]!) -
        Math.abs(cu * this.u[a]! + su * this.v[a]!),
    );
    vTop.sort(
      (a, b) =>
        Math.abs(-su * this.u[b]! + cu * this.v[b]!) -
        Math.abs(-su * this.u[a]! + cu * this.v[a]!),
    );
    return { u: uTop.slice(0, count), v: vTop.slice(0, count) };
  }

  project(p: Float64Array | Float32Array, offset: number): { x: number; y: number; residualSq: number } {
    let x = 0;
    let y = 0;
    let normSq = 0;
    for (let k = 0; k < this.n; k++) {
      const value = p[offset + k]!;
      x += value * this.u[k]!;
      y += value * this.v[k]!;
      normSq += value * value;
    }
    return { x, y, residualSq: Math.max(0, normSq - x * x - y * y) };
  }

  private pickDriftPair(): void {
    if (this.n < 2) {
      this.driftI = 0;
      this.driftJ = 0;
      return;
    }
    const i = Math.floor(Math.random() * this.n);
    let j = Math.floor(Math.random() * (this.n - 1));
    if (j >= i) j++;
    this.driftI = i;
    this.driftJ = j;
    this.driftSign = Math.random() < 0.5 ? -1 : 1;
    this.driftCountdown = 2 + Math.random() * 3;
  }

  private orthonormalize(): void {
    const { u, v, n } = this;

    let uu = 0;
    for (let k = 0; k < n; k++) uu += u[k]! * u[k]!;
    if (uu < 1e-18) {
      u.fill(0);
      u[0] = 1;
      uu = 1;
    }
    const invU = 1 / Math.sqrt(uu);
    for (let k = 0; k < n; k++) u[k] = u[k]! * invU;

    let uv = 0;
    for (let k = 0; k < n; k++) uv += u[k]! * v[k]!;
    for (let k = 0; k < n; k++) v[k] = v[k]! - uv * u[k]!;

    let vv = 0;
    for (let k = 0; k < n; k++) vv += v[k]! * v[k]!;
    if (vv < 1e-18) {
      v.fill(0);
      v[n > 1 ? 1 : 0] = 1;
      vv = 1;
    }
    const invV = 1 / Math.sqrt(vv);
    for (let k = 0; k < n; k++) v[k] = v[k]! * invV;
  }

  private gaussianInto(out: Float64Array): void {
    for (let k = 0; k < this.n; k += 2) {
      const a = Math.max(Math.random(), 1e-12);
      const b = Math.random();
      const radius = Math.sqrt(-2 * Math.log(a));
      const angle = 2 * Math.PI * b;
      out[k] = radius * Math.cos(angle);
      if (k + 1 < this.n) out[k + 1] = radius * Math.sin(angle);
    }
  }

  private givens(vector: Float64Array, i: number, j: number, angle: number): void {
    if (i === j) return;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    const a = vector[i]!;
    const b = vector[j]!;
    vector[i] = c * a - s * b;
    vector[j] = s * a + c * b;
  }
}
