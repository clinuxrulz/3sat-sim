import {
  Fn,
  If,
  Loop,
  abs,
  clamp,
  dot,
  exp,
  float,
  fract,
  instancedArray,
  int,
  invocationIndex,
  max,
  min,
  sin,
  sqrt,
  step,
  uniformRaw,
  vec4,
  type Node,
} from "@random-mesh/rmsl";
import {
  POSITION_LIMIT,
  VELOCITY_LIMIT,
  type SimConfig,
} from "./shaders";

type N = any;
type Vec4Storage = ReturnType<typeof instancedArray<"vec4">>;

export type ComputeParticles = {
  pos: Vec4Storage;
  vel: Vec4Storage;
  clauseVars: Vec4Storage;
  clauseQ: Vec4Storage;
};

export type ComputePhysics = {
  roots: Node<"void">[];
  particles: ComputeParticles;
  slots: {
    pos: string;
    vel: string;
    clauseVars: string;
    clauseQ: string;
    dt: string;
    damping: string;
    clauseStrength: string;
    particleStrength: string;
    wallStrength: string;
    wallRadius: string;
    clauseEps: string;
    particleEps: string;
    maxForce: string;
  };
};

export function createComputeParticles(config: SimConfig): ComputeParticles {
  const rows = Math.max(1, config.rows);
  return {
    pos: instancedArray(config.particleCount * rows, "vec4"),
    vel: instancedArray(config.particleCount * rows, "vec4"),
    clauseVars: instancedArray(Math.max(1, config.clauseCount), "vec4"),
    clauseQ: instancedArray(Math.max(1, config.clauseCount), "vec4"),
  };
}

function readElement(
  storage: Vec4Storage,
  particle: N,
  row: N,
  rows: number,
): N {
  return storage.element(particle.mul(rows).add(row));
}

function readScalar(
  storage: Vec4Storage,
  particle: N,
  component: N,
  rows: number,
): N {
  return storage
    .element(particle.mul(rows).add(component.div(4)))
    .element(component.mod(4));
}

function addClauseForce(
  force: N,
  variable: N,
  distance: N,
  strength: N,
  row: N,
): void {
  If(variable.div(4).equal(row), () => {
    const lane = variable.mod(4);
    const mask = vec4(
      lane.equal(0).select(1.0, 0.0),
      lane.equal(1).select(1.0, 0.0),
      lane.equal(2).select(1.0, 0.0),
      lane.equal(3).select(1.0, 0.0),
    );
    force.addAssign(mask.mul(strength).mul(distance));
  });
}

export function createComputePhysics(config: SimConfig): ComputePhysics {
  const { particleCount, numVars, clauseCount, rows, sampled } = config;
  const width = rows;
  const neighbors = sampled
    ? Math.max(1, Math.min(config.neighborCount, particleCount))
    : particleCount;
  const particles = createComputeParticles({ ...config, rows: width });

  const uDt = uniformRaw("uDt", "float");
  const uDamping = uniformRaw("uDamping", "float");
  const uClauseStrength = uniformRaw("uClauseStrength", "float");
  const uParticleStrength = uniformRaw("uParticleStrength", "float");
  const uWallStrength = uniformRaw("uWallStrength", "float");
  const uWallRadius = uniformRaw("uWallRadius", "float");
  const uClauseEps = uniformRaw("uClauseEps", "float");
  const uParticleEps = uniformRaw("uParticleEps", "float");
  const uMaxForce = uniformRaw("uMaxForce", "float");

  const force = Fn(() => {
    const index = int(invocationIndex());
    const particle = index.div(width);
    const row = index.mod(width);

    const positionSq = float(0).toVar();
    const deviation = float(0).toVar();
    const ownRow = readElement(particles.pos, particle, row, width).toVar();
    Loop({ end: width, name: "r" }, ({ r }) => {
      const p = readElement(particles.pos, particle, r, width);
      positionSq.addAssign(dot(p, p));
      const components = [p.x, p.y, p.z, p.w];
      for (let lane = 0; lane < 4; lane++) {
        const component = r.mul(4).add(lane);
        const value = components[lane]!;
        If(component.lessThan(numVars), () => {
          deviation.assign(max(deviation, abs(abs(value).sub(1))));
        });
      }
    });

    const force = vec4(0, 0, 0, 0).toVar();
    const solutionScore = float(1).toVar();

    const radius = sqrt(positionSq);
    If(radius.greaterThan(uWallRadius), () => {
      const wall = radius
        .sub(uWallRadius)
        .mul(uWallStrength)
        .negate()
        .div(radius);
      force.addAssign(ownRow.mul(wall));
    });

    Loop({ end: clauseCount, name: "j" }, ({ j }) => {
      const vars = particles.clauseVars.element(j);
      const corner = particles.clauseQ.element(j);
      const v0 = int(vars.x);
      const v1 = int(vars.y);
      const v2 = int(vars.z);

      const d0 = readScalar(particles.pos, particle, v0, width).sub(corner.x);
      const d1 = readScalar(particles.pos, particle, v1, width).sub(corner.y);
      const d2 = readScalar(particles.pos, particle, v2, width).sub(corner.z);

      const r2 = d0.mul(d0).add(d1.mul(d1)).add(d2.mul(d2));
      const denom = r2.add(uClauseEps.mul(uClauseEps));
      const strength = uClauseStrength.div(denom.mul(denom));

      addClauseForce(force, v0, d0, strength, row);
      addClauseForce(force, v1, d1, strength, row);
      addClauseForce(force, v2, d2, strength, row);

      const t0 = d0.add(corner.x).mul(corner.x).negate();
      const t1 = d1.add(corner.y).mul(corner.y).negate();
      const t2 = d2.add(corner.z).mul(corner.z).negate();
      solutionScore.assign(min(solutionScore, max(max(t0, t1), t2)));
    });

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

        Loop({ end: width, name: "r" }, ({ r }) => {
          const a = readElement(particles.pos, particle, r, width);
          const b = readElement(particles.pos, other, r, width);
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
    const velocity = readElement(particles.vel, particle, row, width);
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

    particles.vel.element(index).assign(next);
  })();

  const integrate = Fn(() => {
    const index = int(invocationIndex());
    const position = particles.pos.element(index);
    const velocity = particles.vel.element(index);
    const next = clamp(
      position.add(velocity.mul(uDt)),
      -POSITION_LIMIT,
      POSITION_LIMIT,
    );
    particles.pos.element(index).assign(next);
  })();

  return {
    roots: [force, integrate],
    particles,
    slots: {
      pos: particles.pos.name,
      vel: particles.vel.name,
      clauseVars: particles.clauseVars.name,
      clauseQ: particles.clauseQ.name,
      dt: uDt.name,
      damping: uDamping.name,
      clauseStrength: uClauseStrength.name,
      particleStrength: uParticleStrength.name,
      wallStrength: uWallStrength.name,
      wallRadius: uWallRadius.name,
      clauseEps: uClauseEps.name,
      particleEps: uParticleEps.name,
      maxForce: uMaxForce.name,
    },
  };
}
