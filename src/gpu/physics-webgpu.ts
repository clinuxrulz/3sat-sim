import {
  createWgslCompute,
  type WgslComputeAdapter,
} from "@random-mesh/rmsl/wgsl";
import {
  createComputePhysics,
  type ComputePhysics,
} from "./physics-compute";
import type { SimConfig } from "./shaders";
import type { SimParams } from "./types";

type FloatState = Float32Array<ArrayBuffer>;

type CpuState = {
  pos: FloatState;
  vel: FloatState;
};

/**
 * WebGPU physics through RMSL's compute adapter. The force and integration
 * roots share the same storage buffers and are dispatched in one invocation
 * per particle row, so velocity written by the force root is read by the
 * integration root in the same dispatch.
 *
 * The final state is read back once per frame because the renderer is still
 * WebGL. Keeping the dispatch itself compute-shaped avoids the fragment-pass
 * pipeline and lets WebGPU stay GPU-resident for multi-substep frames.
 */
export class WebGpuPhysics {
  private readonly adapter: WgslComputeAdapter;
  private readonly system: ComputePhysics;
  private readonly rows: number;
  private readonly count: number;
  private readonly posOut: FloatState;
  private readonly velOut: FloatState;
  private disposed = false;

  private constructor(
    adapter: WgslComputeAdapter,
    system: ComputePhysics,
    rows: number,
    initial: CpuState,
    clauseVars: FloatState,
    clauseQ: FloatState,
  ) {
    this.adapter = adapter;
    this.system = system;
    this.rows = rows;
    this.count = system.particles.pos.attribute.count;

    this.posOut = new Float32Array(initial.pos.length);
    this.velOut = new Float32Array(initial.vel.length);

    adapter.setAttribute(system.slots.pos, initial.pos);
    adapter.setAttribute(system.slots.vel, initial.vel);
    adapter.setAttribute(system.slots.clauseVars, clauseVars);
    adapter.setAttribute(system.slots.clauseQ, clauseQ);
  }

  static async create(
    config: SimConfig,
    clauseVars: FloatState,
    clauseQ: FloatState,
    initial: CpuState,
  ): Promise<WebGpuPhysics> {
    if (typeof navigator === "undefined" || !("gpu" in navigator)) {
      throw new Error("WebGPU is not available in this browser.");
    }

    const system = createComputePhysics(config);
    const adapter = createWgslCompute(system.roots);
    await adapter.attach();
    return new WebGpuPhysics(
      adapter,
      system,
      config.rows,
      initial,
      clauseVars,
      clauseQ,
    );
  }

  reset(state: CpuState): void {
    if (this.disposed) return;
    this.adapter.setAttribute(this.system.slots.pos, state.pos);
    this.adapter.setAttribute(this.system.slots.vel, state.vel);
  }

  private setUniforms(dt: number, params: SimParams): void {
    const slots = this.system.slots;
    this.adapter.setUniform(slots.dt, dt);
    this.adapter.setUniform(slots.damping, params.damping);
    this.adapter.setUniform(slots.clauseStrength, params.clauseStrength);
    this.adapter.setUniform(slots.particleStrength, params.particleStrength);
    this.adapter.setUniform(slots.wallStrength, params.wallStrength);
    this.adapter.setUniform(slots.wallRadius, params.wallRadius);
    this.adapter.setUniform(slots.clauseEps, params.clauseEps);
    this.adapter.setUniform(slots.particleEps, params.particleEps);
    this.adapter.setUniform(slots.maxForce, params.maxForce);
  }

  async advance(dt: number, substeps: number, params: SimParams): Promise<CpuState> {
    if (this.disposed) throw new Error("WebGPU physics has been disposed.");

    const steps = Math.max(1, Math.min(4, Math.round(substeps)));
    const stepDt = dt / steps;
    const slots = this.system.slots;
    let result: Record<string, Float32Array> | undefined;

    for (let step = 0; step < steps; step++) {
      this.setUniforms(stepDt, params);
      const last = step === steps - 1;
      if (last) {
        result = (await this.adapter.compute(
          {
            [slots.pos]: this.posOut,
            [slots.vel]: this.velOut,
          },
          this.count,
        )) as Record<string, Float32Array> | undefined;
      } else {
        // Keep intermediate steps GPU-resident; only the final one reads back.
        await this.adapter.compute(undefined, this.count);
      }
    }

    const pos = result?.[slots.pos] ?? this.posOut;
    const vel = result?.[slots.vel] ?? this.velOut;
    return { pos: pos as FloatState, vel: vel as FloatState };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.adapter.destroy();
  }
}
