export type PhysicsBackend = "glsl" | "wasm" | "webgpu";

export type SimParams = {
  physicsBackend: PhysicsBackend;
  viewMode: "single" | "atlas";
  atlasSize: number;
  showAtlasCodes: boolean;
  clauseStrength: number;
  particleStrength: number;
  damping: number;
  wallStrength: number;
  wallRadius: number;
  clauseEps: number;
  particleEps: number;
  maxForce: number;
  driftSpeed: number;
  spinSpeed: number;
  zoom: number;
  depthFalloff: number;
  heatGain: number;
  heatOpacity: number;
  pointSize: number;
  showHeat: boolean;
  showClauses: boolean;
  sampled: boolean;
  neighborCount: number;
  forcePacked: boolean;
};

export const DEFAULT_PARAMS: SimParams = {
  physicsBackend: "glsl",
  viewMode: "single",
  atlasSize: 8,
  showAtlasCodes: true,
  clauseStrength: 2.4,
  particleStrength: 0.18,
  damping: 1.4,
  wallStrength: 8,
  wallRadius: 2.6,
  clauseEps: 0.14,
  particleEps: 0.12,
  maxForce: 60,
  driftSpeed: 0.045,
  spinSpeed: 0.025,
  zoom: 1,
  depthFalloff: 0.8,
  heatGain: 0.25,
  heatOpacity: 0.6,
  pointSize: 6,
  showHeat: true,
  showClauses: true,
  sampled: false,
  neighborCount: 48,
  forcePacked: false,
};

export type ViewInfo = {
  index: number;
  uTop: number[];
  vTop: number[];
};

/**
 * One distinct satisfying assignment found by the particles. `assignment[k]`
 * is the sign-rounded boolean value of variable `k` (0-based), and `count` is
 * how many green particles currently sit at that corner.
 */
export type SolutionInfo = {
  assignment: boolean[];
  count: number;
  margin: number;
  closeness: number;
};

export type ShapeStats = {
  /** True when every particle sits at a similar distance from their mean. */
  sphere: boolean;
  /** Mean distance from the mean particle position. */
  radius: number;
  /** RMS deviation of those distances. */
  spread: number;
  /** spread / radius, the scale-free shell thickness. */
  relativeSpread: number;
};

export type GpuStats = {
  fps: number;
  backend: string;
  physics: string;
  particleCount: number;
  numVars: number;
  clauseCount: number;
  views: ViewInfo[];
  solutions: SolutionInfo[];
  solutionParticles: number;
  shape: ShapeStats | null;
};

export type GpuCallbacks = {
  onStats: (stats: GpuStats) => void;
  onError: (message: string) => void;
  /** Tells the UI when a target was changed internally, e.g. a GLSL fallback. */
  onPhysicsBackend?: (backend: PhysicsBackend) => void;
};
