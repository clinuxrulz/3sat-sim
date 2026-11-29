import {
  Fn,
  If,
  Loop,
  abs,
  bitAnd,
  builtinPosition,
  clamp,
  dot,
  exp,
  float,
  fragCoord,
  fract,
  instanceIndex,
  int,
  ivec2,
  length,
  max,
  min,
  mix,
  round,
  shiftRight,
  sin,
  smoothstep,
  sqrt,
  step,
  textureLoad,
  uint,
  uniformRaw,
  varyingRaw,
  vec2,
  vec3,
  vec4,
  vertexIndex,
} from "@random-mesh/rmsl";
import { compileGlsl } from "@random-mesh/rmsl/glsl";
import type { StorageMode } from "./gl";

export type SimConfig = {
  particleCount: number;
  numVars: number;
  clauseCount: number;
  rows: number;
  mode: StorageMode;
  sampled: boolean;
  neighborCount: number;
};

export type ShaderSet = {
  fullscreenVertex: string;
  forceFragment: string;
  positionFragment: string;
  displayFragment: string;
  clauseDisplayFragment: string;
  heatFragment: string;
  solutionFragment: string;
  solutionDataFragment: string;
  shapeFragment: string;
  particleVertex: string;
  particleFragment: string;
  clauseVertex: string;
  clauseFragment: string;
};

// State ranges. Positions and velocities are clamped to these in both storage
// modes; packed16 maps them into the 16-bit range.
export const POSITION_LIMIT = 4;
export const VELOCITY_LIMIT = 8;
/** Range used to pack the shape readout into a 1×1 RGBA8 target. */
export const SHAPE_LIMIT = 48;

type N = any;

const rowWidth = (mode: StorageMode) => (mode === "float32" ? 4 : 2);

const uPos = uniformRaw("uPos", "sampler2D");
const uVel = uniformRaw("uVel", "sampler2D");
const uBasis = uniformRaw("uBasis", "sampler2D");
const uClauseVars = uniformRaw("uClauseVars", "sampler2D");
const uClauseQ = uniformRaw("uClauseQ", "sampler2D");
const uAnchor = uniformRaw("uAnchor", "sampler2D");
const uDisplay = uniformRaw("uDisplay", "sampler2D");
const uSolution = uniformRaw("uSolution", "sampler2D");
const uSolutionColor = uniformRaw("uSolutionColor", "vec3");

const uDt = uniformRaw("uDt", "float");
const uDamping = uniformRaw("uDamping", "float");
const uClauseStrength = uniformRaw("uClauseStrength", "float");
const uParticleStrength = uniformRaw("uParticleStrength", "float");
const uWallStrength = uniformRaw("uWallStrength", "float");
const uWallRadius = uniformRaw("uWallRadius", "float");
const uClauseEps = uniformRaw("uClauseEps", "float");
const uParticleEps = uniformRaw("uParticleEps", "float");
const uMaxForce = uniformRaw("uMaxForce", "float");

const uScale = uniformRaw("uScale", "float");
const uExtent = uniformRaw("uExtent", "float");
const uAspect = uniformRaw("uAspect", "float");
const uSpeedScale = uniformRaw("uSpeedScale", "float");
const uDepthFalloff = uniformRaw("uDepthFalloff", "float");
const uSigma = uniformRaw("uSigma", "float");

const uPointSize = uniformRaw("uPointSize", "float");
const uViewport = uniformRaw("uViewport", "vec2");
const uQuadOrigin = uniformRaw("uQuadOrigin", "vec2");
const uCool = uniformRaw("uCool", "vec3");
const uWarm = uniformRaw("uWarm", "vec3");
const uAccent = uniformRaw("uAccent", "vec3");

const uHeatGain = uniformRaw("uHeatGain", "float");
const uHeatOpacity = uniformRaw("uHeatOpacity", "float");
const uHeatLow = uniformRaw("uHeatLow", "vec3");
const uHeatHigh = uniformRaw("uHeatHigh", "vec3");

const vUv = varyingRaw("vUv", "vec2");
const vColor = varyingRaw("vColor", "vec3");

function pack16(value: N, low: number, high: number): N {
  const norm = clamp(value.sub(low).div(high - low), 0, 1).mul(65535);
  const highByte = norm.div(256).floor();
  const lowByte = norm.sub(highByte.mul(256));
  return vec2(highByte, lowByte).div(255);
}

function unpack16(pair: N, low: number, high: number): N {
  const value = pair.x
    .mul(255)
    .round()
    .mul(256)
    .add(pair.y.mul(255).round());
  return value.div(65535).mul(high - low).add(low);
}

function readRow(
  sampler: N,
  particle: N,
  row: N,
  mode: StorageMode,
): N {
  const texel = textureLoad(sampler, ivec2(particle, row));
  if (mode === "float32") return texel;
  const low = sampler === uVel ? -VELOCITY_LIMIT : -POSITION_LIMIT;
  const high = sampler === uVel ? VELOCITY_LIMIT : POSITION_LIMIT;
  const a = unpack16(texel.xy, low, high);
  const b = unpack16(texel.zw, low, high);
  return vec4(a, b, 0, 0);
}

function writeRow(value: N, mode: StorageMode, velocity: boolean): N {
  if (mode === "float32") return value;
  const low = velocity ? -VELOCITY_LIMIT : -POSITION_LIMIT;
  const high = velocity ? VELOCITY_LIMIT : POSITION_LIMIT;
  const a = pack16(value.x, low, high);
  const b = pack16(value.y, low, high);
  return vec4(a.x, a.y, b.x, b.y);
}

function laneSelect(texel: N, lane: N): N {
  return lane
    .equal(0)
    .select(
      texel.x,
      lane.equal(1).select(texel.y, lane.equal(2).select(texel.z, texel.w)),
    );
}

function readScalar(
  sampler: N,
  particle: N,
  component: N,
  mode: StorageMode,
): N {
  if (mode === "float32") {
    const texel = textureLoad(sampler, ivec2(particle, component.div(4)));
    return laneSelect(texel, component.mod(4));
  }
  const texel = textureLoad(sampler, ivec2(particle, component.div(2)));
  const pair = component.mod(2).equal(0).select(texel.xy, texel.zw);
  const velocity = sampler === uVel;
  return unpack16(
    pair,
    velocity ? -VELOCITY_LIMIT : -POSITION_LIMIT,
    velocity ? VELOCITY_LIMIT : POSITION_LIMIT,
  );
}

function cornerFromVertex(): N {
  const index = vertexIndex();
  const x = float(bitAnd(index, uint(1))).mul(2).sub(1);
  const y = float(bitAnd(shiftRight(index, uint(1)), uint(1))).mul(2).sub(1);
  return vec2(x, y);
}

function readBasisComponent(component: N, which: number): N {
  const texel = textureLoad(uBasis, ivec2(component.div(4), which));
  return laneSelect(texel, component.mod(4));
}

export function fullscreenVertex(): string {
  return compileGlsl.vertex(
    Fn(() => {
      const corner = cornerFromVertex();
      builtinPosition().assign(vec4(corner.x, corner.y, 0, 1));
    })(),
  );
}

function addClauseForce(
  force: N,
  variable: N,
  distance: N,
  strength: N,
  row: N,
  mode: StorageMode,
): void {
  const width = rowWidth(mode);
  If(variable.div(width).equal(row), () => {
    const local = variable.sub(row.mul(width));
    const mask = vec4(
      local.equal(0).select(1.0, 0.0),
      local.equal(1).select(1.0, 0.0),
      width === 4 ? local.equal(2).select(1.0, 0.0) : 0.0,
      width === 4 ? local.equal(3).select(1.0, 0.0) : 0.0,
    );
    force.addAssign(mask.mul(strength).mul(distance));
  });
}

/**
 * The force / velocity pass as a reusable RMSL program. `buildShaders` compiles
 * it for WebGL; the CPU and WebGPU physics paths compile the same graph for
 * their own targets.
 */
export function forceNode(config: SimConfig): N {
  const { rows, mode, particleCount, clauseCount, sampled, numVars } = config;
  const width = rowWidth(mode);
  const neighbors = sampled ? Math.max(1, Math.min(config.neighborCount, particleCount)) : particleCount;

  return Fn(() => {
      const pixel = fragCoord();
      const particle = int(pixel.x);
      const row = int(pixel.y);

      const positionSq = float(0).toVar();
      const deviation = float(0).toVar();
      const ownRow = readRow(uPos, particle, row, mode).toVar();
      Loop({ end: rows, name: "r" }, ({ r }) => {
        const p = readRow(uPos, particle, r, mode);
        positionSq.addAssign(dot(p, p));
        const components = [p.x, p.y, p.z, p.w];
        for (let lane = 0; lane < width; lane++) {
          const component = r.mul(width).add(lane);
          const value = components[lane]!;
          If(component.lessThan(numVars), () => {
            deviation.assign(
              max(deviation, abs(abs(value).sub(1))),
            );
          });
        }
      });

      const force = vec4(0, 0, 0, 0).toVar();
      const solutionScore = float(1).toVar();

      // Soft spherical wall in N dimensions.
      const radius = sqrt(positionSq);
      If(radius.greaterThan(uWallRadius), () => {
        const wall = radius
          .sub(uWallRadius)
          .mul(uWallStrength)
          .negate()
          .div(radius);
        force.addAssign(ownRow.mul(wall));
      });

      // Clause repulsion: nearest point in the forbidden 3-coordinate subcube.
      Loop({ end: clauseCount, name: "j" }, ({ j }) => {
        const vars = textureLoad(uClauseVars, ivec2(j, 0));
        const corner = textureLoad(uClauseQ, ivec2(j, 0));

        const v0 = int(vars.x);
        const v1 = int(vars.y);
        const v2 = int(vars.z);

        const d0 = readScalar(uPos, particle, v0, mode).sub(corner.x);
        const d1 = readScalar(uPos, particle, v1, mode).sub(corner.y);
        const d2 = readScalar(uPos, particle, v2, mode).sub(corner.z);

        const r2 = d0.mul(d0).add(d1.mul(d1)).add(d2.mul(d2));
        const denom = r2.add(uClauseEps.mul(uClauseEps));
        const strength = uClauseStrength.div(denom.mul(denom));

        addClauseForce(force, v0, d0, strength, row, mode);
        addClauseForce(force, v1, d1, strength, row, mode);
        addClauseForce(force, v2, d2, strength, row, mode);

        // Literal truth is -q*p; p = d + q. The clause margin is the best
        // literal, and the formula margin is the worst clause.
        const t0 = d0.add(corner.x).mul(corner.x).negate();
        const t1 = d1.add(corner.y).mul(corner.y).negate();
        const t2 = d2.add(corner.z).mul(corner.z).negate();
        solutionScore.assign(
          min(solutionScore, max(max(t0, t1), t2)),
        );
      });

      // Particle-particle repulsion. Exact all-pairs for small counts, sampled
      // neighbours for large counts.
      Loop({ end: neighbors, name: "k" }, ({ k }) => {
        const other = sampled
          ? int(
              fract(
                sin(
                  float(particle)
                    .mul(12.9898)
                    .add(float(k).mul(78.233)),
                ).mul(43758.5453),
              ).mul(float(particleCount)),
            )
          : k;

        If(other.notEqual(particle), () => {
          const deltaRow = vec4(0, 0, 0, 0).toVar();
          const distanceSq = float(0).toVar();

          Loop({ end: rows, name: "r" }, ({ r }) => {
            const a = readRow(uPos, particle, r, mode);
            const b = readRow(uPos, other, r, mode);
            const delta = a.sub(b);
            distanceSq.addAssign(dot(delta, delta));
            If(r.equal(row), () => {
              deltaRow.assign(delta);
            });
          });

          const strength = uParticleStrength.div(
            distanceSq.add(uParticleEps.mul(uParticleEps)),
          );
          force.addAssign(deltaRow.mul(strength));
        });
      });

      const clamped = force.max(uMaxForce.negate()).min(uMaxForce);
      const velocity = readRow(uVel, particle, row, mode);
      const solutionFreeze = step(0.05, solutionScore).mul(
        step(deviation, 0.8),
      );
      const next = clamp(
        velocity
          .add(clamped.mul(uDt))
          .mul(exp(uDamping.mul(uDt).negate())),
        -VELOCITY_LIMIT,
        VELOCITY_LIMIT,
      ).mul(float(1).sub(solutionFreeze));

      return writeRow(next, mode, true);
    })();
}

function forceFragment(config: SimConfig): string {
  return compileGlsl.fragment(forceNode(config));
}

export function positionNode(config: SimConfig): N {
  const { mode } = config;
  return Fn(() => {
    const pixel = fragCoord();
    const particle = int(pixel.x);
    const row = int(pixel.y);

    const position = readRow(uPos, particle, row, mode);
    const velocity = readRow(uVel, particle, row, mode);
    const next = clamp(
      position.add(velocity.mul(uDt)),
      -POSITION_LIMIT,
      POSITION_LIMIT,
    );

    return writeRow(next, mode, false);
  })();
}

function positionFragment(config: SimConfig): string {
  return compileGlsl.fragment(positionNode(config));
}

function displayFragmentWithRows(rows: number, mode: StorageMode): string {
  return compileGlsl.fragment(
    Fn(() => {
      const particle = int(fragCoord().x);
      const sx = float(0).toVar();
      const sy = float(0).toVar();
      const positionSq = float(0).toVar();
      const velocitySq = float(0).toVar();

      Loop({ end: rows, name: "r" }, ({ r }) => {
        const p = readRow(uPos, particle, r, mode);
        const v = readRow(uVel, particle, r, mode);
        const bu = textureLoad(uBasis, ivec2(r, 0));
        const bv = textureLoad(uBasis, ivec2(r, 1));
        sx.addAssign(dot(p, bu));
        sy.addAssign(dot(p, bv));
        positionSq.addAssign(dot(p, p));
        velocitySq.addAssign(dot(v, v));
      });

      const residualSq = max(
        positionSq.sub(sx.mul(sx)).sub(sy.mul(sy)),
        0,
      );
      const speed = clamp(sqrt(velocitySq).div(uSpeedScale), 0, 1);
      const xn = sx
        .mul(uScale)
        .div(uExtent.mul(uAspect))
        .mul(0.5)
        .add(0.5);
      const yn = sy
        .mul(uScale)
        .div(uExtent)
        .mul(0.5)
        .add(0.5);

      // The display texture is RGBA8, so off-slice coordinates would clamp
      // onto the viewport edge and make a false line of particles. Fold
      // visibility into brightness instead.
      const visible = step(0, xn)
        .mul(step(xn, 1))
        .mul(step(0, yn))
        .mul(step(yn, 1));
      const brightness = visible.mul(
        float(0.2).add(
          exp(
            residualSq
              .mul(uDepthFalloff)
              .div(uSigma.mul(uSigma))
              .negate(),
          ).mul(0.8),
        ),
      );

      return vec4(xn, yn, brightness, speed);
    })(),
  );
}

function clauseDisplayFragmentWithRows(
  rows: number,
  _mode: StorageMode,
): string {
  return compileGlsl.fragment(
    Fn(() => {
      const clause = int(fragCoord().x);
      const sx = float(0).toVar();
      const sy = float(0).toVar();
      const anchorSq = float(0).toVar();

      Loop({ end: rows, name: "r" }, ({ r }) => {
        const a = textureLoad(uAnchor, ivec2(clause, r));
        const bu = textureLoad(uBasis, ivec2(r, 0));
        const bv = textureLoad(uBasis, ivec2(r, 1));
        sx.addAssign(dot(a, bu));
        sy.addAssign(dot(a, bv));
        anchorSq.addAssign(dot(a, a));
      });

      const residualSq = max(
        anchorSq.sub(sx.mul(sx)).sub(sy.mul(sy)),
        0,
      );
      const xn = sx
        .mul(uScale)
        .div(uExtent.mul(uAspect))
        .mul(0.5)
        .add(0.5);
      const yn = sy
        .mul(uScale)
        .div(uExtent)
        .mul(0.5)
        .add(0.5);
      const visible = step(0, xn)
        .mul(step(xn, 1))
        .mul(step(0, yn))
        .mul(step(yn, 1));
      const brightness = visible.mul(
        float(0.2).add(
          exp(
            residualSq
              .mul(uDepthFalloff)
              .div(uSigma.mul(uSigma))
              .negate(),
          ).mul(0.8),
        ),
      );

      return vec4(xn, yn, brightness, 0);
    })(),
  );
}

function heatFragment(config: SimConfig): string {
  return compileGlsl.fragment(
    Fn(() => {
      // gl_FragCoord is canvas-relative even when the viewport is a quadrant.
      const local = fragCoord().xy.sub(uQuadOrigin).div(uViewport);
      const sx = local.x
        .mul(2)
        .sub(1)
        .mul(uExtent)
        .mul(uAspect)
        .div(uScale);
      const sy = local.y
        .mul(2)
        .sub(1)
        .mul(uExtent)
        .div(uScale);

      const heat = float(0).toVar();

      Loop({ end: config.clauseCount, name: "j" }, ({ j }) => {
        const vars = textureLoad(uClauseVars, ivec2(j, 0));
        const corner = textureLoad(uClauseQ, ivec2(j, 0));

        const v0 = int(vars.x);
        const v1 = int(vars.y);
        const v2 = int(vars.z);

        const d0 = sx
          .mul(readBasisComponent(v0, 0))
          .add(sy.mul(readBasisComponent(v0, 1)))
          .sub(corner.x);
        const d1 = sx
          .mul(readBasisComponent(v1, 0))
          .add(sy.mul(readBasisComponent(v1, 1)))
          .sub(corner.y);
        const d2 = sx
          .mul(readBasisComponent(v2, 0))
          .add(sy.mul(readBasisComponent(v2, 1)))
          .sub(corner.z);

        const r2 = d0.mul(d0).add(d1.mul(d1)).add(d2.mul(d2));
        heat.assign(
          max(
            heat,
            float(1).div(r2.add(uClauseEps.mul(uClauseEps))),
          ),
        );
      });

      const amount = float(1).sub(exp(heat.mul(uHeatGain).negate()));
      const color = mix(uHeatLow, uHeatHigh, amount);
      return vec4(color, amount.mul(uHeatOpacity));
    })(),
  );
}

function solutionFragment(config: SimConfig): string {
  const { mode, clauseCount, rows, numVars } = config;
  const width = rowWidth(mode);
  return compileGlsl.fragment(
    Fn(() => {
      const particle = int(fragCoord().x);
      const score = float(1).toVar();

      // A satisfying sign pattern is necessary but not sufficient: the
      // particle also has to be sitting near a ±1 corner of the cube rather
      // than merely inside the satisfying orthant.
      const deviation = float(0).toVar();
      Loop({ end: rows, name: "r" }, ({ r }) => {
        const p = readRow(uPos, particle, r, mode);
        const components = [p.x, p.y, p.z, p.w];
        for (let lane = 0; lane < width; lane++) {
          const component = r.mul(width).add(lane);
          const value = components[lane]!;
          If(component.lessThan(numVars), () => {
            deviation.assign(
              max(deviation, abs(abs(value).sub(1))),
            );
          });
        }
      });

      Loop({ end: clauseCount, name: "j" }, ({ j }) => {
        const vars = textureLoad(uClauseVars, ivec2(j, 0));
        const corner = textureLoad(uClauseQ, ivec2(j, 0));

        const v0 = int(vars.x);
        const v1 = int(vars.y);
        const v2 = int(vars.z);

        const p0 = readScalar(uPos, particle, v0, mode);
        const p1 = readScalar(uPos, particle, v1, mode);
        const p2 = readScalar(uPos, particle, v2, mode);

        // A positive literal is true when p > 0; q = -1 there. A negative
        // literal is true when p < 0; q = +1 there. So truth = -q * p.
        const t0 = p0.mul(corner.x).negate();
        const t1 = p1.mul(corner.y).negate();
        const t2 = p2.mul(corner.z).negate();
        const margin = max(max(t0, t1), t2);

        score.assign(min(score, margin));
      });

      // A small positive margin means every clause is satisfied by the
      // sign-rounded assignment, not merely balanced on a literal. The
      // deviation term makes "sitting at a solution" mean "near the corner".
      const nearCorner = step(deviation, 0.8);
      const closeness = float(1).sub(
        clamp(deviation.div(0.8), 0, 1),
      );
      const flag = step(0.05, score).mul(nearCorner);
      return vec4(flag, clamp(score, 0, 1), closeness, 1);
    })(),
  );
}

function solutionDataFragment(config: SimConfig): string {
  const { mode, numVars } = config;
  return compileGlsl.fragment(
    Fn(() => {
      const particle = int(fragCoord().x);
      const row = int(fragCoord().y);
      const components = [0, 1, 2, 3].map((lane) =>
        row.mul(4).add(lane),
      );
      const signs = components.map((component) => {
        // Clamp the read so padding lanes never leave the position texture.
        const safe = min(component, numVars - 1);
        const value = readScalar(uPos, particle, safe, mode);
        const valid = component.lessThan(numVars).select(1, 0);
        return step(0, value).mul(valid);
      });
      return vec4(signs[0], signs[1], signs[2], signs[3]);
    })(),
  );
}

function shapeFragment(config: SimConfig): string {
  const { mode, rows, particleCount } = config;
  return compileGlsl.fragment(
    Fn(() => {
      const mean = vec4(0, 0, 0, 0).toVar();
      Loop({ end: particleCount, name: "i" }, ({ i }) => {
        Loop({ end: rows, name: "r" }, ({ r }) => {
          mean.addAssign(readRow(uPos, i, r, mode));
        });
      });
      mean.assign(mean.div(float(particleCount)));

      const radiusSum = float(0).toVar();
      Loop({ end: particleCount, name: "i" }, ({ i }) => {
        const distanceSq = float(0).toVar();
        Loop({ end: rows, name: "r" }, ({ r }) => {
          const delta = readRow(uPos, i, r, mode).sub(mean);
          distanceSq.addAssign(dot(delta, delta));
        });
        radiusSum.addAssign(sqrt(distanceSq));
      });

      const radius = radiusSum.div(float(particleCount));
      const spreadSq = float(0).toVar();
      Loop({ end: particleCount, name: "i" }, ({ i }) => {
        const distanceSq = float(0).toVar();
        Loop({ end: rows, name: "r" }, ({ r }) => {
          const delta = readRow(uPos, i, r, mode).sub(mean);
          distanceSq.addAssign(dot(delta, delta));
        });
        const offset = sqrt(distanceSq).sub(radius);
        spreadSq.addAssign(offset.mul(offset));
      });
      const spread = sqrt(spreadSq.div(float(particleCount)));

      return vec4(
        pack16(radius, 0, SHAPE_LIMIT),
        pack16(spread, 0, SHAPE_LIMIT),
      );
    })(),
  );
}

function particleVertexSource(
  useSpeed: boolean,
  useSolution: boolean,
): string {
  return compileGlsl.vertex(
    Fn(() => {
      const id = instanceIndex();
      const display = textureLoad(uDisplay, ivec2(int(id), 0));
      const corner = cornerFromVertex();
      const solution = useSolution
        ? textureLoad(uSolution, ivec2(int(id), 0))
        : null;
      const strength = solution ? step(0.5, solution.x) : float(0);
      const glow = solution
        ? mix(0.9, 1.4, solution.z)
        : float(1);
      const scale = solution
        ? mix(1.0, 1.8, strength)
        : float(1);
      const size = vec2(
        uPointSize.mul(2).mul(scale),
        uPointSize.mul(2).mul(scale),
      );
      const clip = display.xy
        .mul(2)
        .sub(1)
        .add(corner.mul(size).div(uViewport));

      builtinPosition().assign(vec4(clip.x, clip.y, 0, 1));
      vUv.assign(corner.mul(0.5).add(0.5));

      const base = mix(uCool, uWarm, display.w.mul(0.45)).mul(display.z);
      vColor.assign(
        useSolution
          ? mix(base, uSolutionColor.mul(glow), strength)
          : uAccent.mul(display.z),
      );
    })(),
  );
}

function particleFragmentSource(ring: boolean): string {
  return compileGlsl.fragment(
    Fn(() => {
      const radius = length(vUv.sub(vec2(0.5))).mul(2);
      const alpha = ring
        ? smoothstep(0.45, 0.62, radius).mul(
            float(1).sub(smoothstep(0.8, 0.95, radius)),
          )
        : float(1).sub(smoothstep(0.55, 1.0, radius));

      return vec4(vColor.mul(alpha), alpha);
    })(),
  );
}

export function buildShaders(config: SimConfig): ShaderSet {
  return {
    fullscreenVertex: fullscreenVertex(),
    forceFragment: forceFragment(config),
    positionFragment: positionFragment(config),
    displayFragment: displayFragmentWithRows(config.rows, config.mode),
    clauseDisplayFragment: clauseDisplayFragmentWithRows(
      config.rows,
      config.mode,
    ),
    heatFragment: heatFragment(config),
    solutionFragment: solutionFragment(config),
    solutionDataFragment: solutionDataFragment(config),
    shapeFragment: shapeFragment(config),
    particleVertex: particleVertexSource(true, true),
    particleFragment: particleFragmentSource(false),
    clauseVertex: particleVertexSource(false, false),
    clauseFragment: particleFragmentSource(true),
  };
}
