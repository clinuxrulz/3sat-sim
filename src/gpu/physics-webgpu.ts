import { compileWgsl } from "@random-mesh/rmsl/wgsl";
import { forceNode, positionNode, type SimConfig } from "./shaders";
import type { SimParams } from "./types";

type FloatState = Float32Array<ArrayBuffer>;

type CpuState = {
  pos: FloatState;
  vel: FloatState;
};

type ParsedUniform = {
  name: string;
  offset: number;
};

type ParsedTexture = {
  name: string;
  group: number;
  binding: number;
};

type ParsedProgram = {
  code: string;
  uniforms: ParsedUniform[];
  uniformBytes: number;
  textures: ParsedTexture[];
};

const FULLSCREEN_VERTEX = `
@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
  var corners = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  return vec4<f32>(corners[index], 0.0, 1.0);
}
`;

function align(value: number, to: number): number {
  return Math.ceil(value / to) * to;
}

function parseProgram(code: string): ParsedProgram {
  const textures: ParsedTexture[] = [];
  const texturePattern =
    /@group\((\d+)\)\s*@binding\((\d+)\)\s*var\s+(\w+)\s*:\s*texture_2d<f32>/g;
  let match: RegExpExecArray | null;
  while ((match = texturePattern.exec(code))) {
    textures.push({
      group: Number(match[1]),
      binding: Number(match[2]),
      name: match[3]!,
    });
  }

  const uniformBlock = /struct\s+_RmslUniforms\s*\{([\s\S]*?)\};/.exec(code);
  const uniforms: ParsedUniform[] = [];
  if (uniformBlock) {
    const fieldPattern = /(\w+)\s*:\s*f32\s*,?/g;
    let field: RegExpExecArray | null;
    let offset = 0;
    while ((field = fieldPattern.exec(uniformBlock[1]!))) {
      uniforms.push({ name: field[1]!, offset });
      offset += 4;
    }
  }

  return {
    code,
    uniforms,
    uniformBytes: Math.max(16, align(uniforms.length * 4, 16)),
    textures,
  };
}

function uniformValues(
  program: ParsedProgram,
  values: Record<string, number>,
): FloatState {
  const data = new Float32Array(program.uniformBytes / 4);
  for (const uniform of program.uniforms) {
    data[uniform.offset / 4] = values[uniform.name] ?? 0;
  }
  return data;
}

/**
 * WebGPU counterpart of the GLSL physics pass. It runs the same RMSL force and
 * position graphs as WGSL fragment passes, then copies the final state back to
 * the host so the existing WebGL renderer and solution panel can use it.
 *
 * That readback is deliberate: this backend exists to compare the physics
 * target, not to replace the renderer. A future all-WebGPU render path can
 * consume the storage buffers directly.
 */
export class WebGpuPhysics {
  private readonly device: GPUDevice;
  private readonly config: SimConfig;
  private readonly rows: number;
  private readonly particles: number;
  private readonly bytesPerRow: number;

  private readonly forcePipeline: GPURenderPipeline;
  private readonly positionPipeline: GPURenderPipeline;
  private readonly forceProgram: ParsedProgram;
  private readonly positionProgram: ParsedProgram;
  private readonly forceUniforms: GPUBuffer;
  private readonly positionUniforms: GPUBuffer;

  private readonly posA: GPUTexture;
  private readonly posB: GPUTexture;
  private readonly velA: GPUTexture;
  private readonly velB: GPUTexture;
  private readonly clauseVars: GPUTexture;
  private readonly clauseQ: GPUTexture;
  private readonly clauseVarsWidth: number;
  private readonly clauseQWidth: number;
  private readonly readPos: GPUBuffer;
  private readonly readVel: GPUBuffer;

  private cur = 0;
  private disposed = false;

  private constructor(
    device: GPUDevice,
    config: SimConfig,
    clauseVars: FloatState,
    clauseQ: FloatState,
    initial: CpuState,
  ) {
    this.device = device;
    this.config = config;
    this.particles = config.particleCount;
    this.rows = config.rows;
    this.bytesPerRow = align(this.particles * 16, 256);

    const forceCode = compileWgsl.fragment(forceNode(config));
    const positionCode = compileWgsl.fragment(positionNode(config));
    this.forceProgram = parseProgram(forceCode);
    this.positionProgram = parseProgram(positionCode);

    const vertex = device.createShaderModule({ code: FULLSCREEN_VERTEX });
    this.forcePipeline = this.createPipeline(vertex, this.forceProgram);
    this.positionPipeline = this.createPipeline(vertex, this.positionProgram);

    this.forceUniforms = device.createBuffer({
      size: this.forceProgram.uniformBytes,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.positionUniforms = device.createBuffer({
      size: this.positionProgram.uniformBytes,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const stateTexture = () =>
      device.createTexture({
        size: [this.particles, this.rows],
        format: "rgba32float",
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.RENDER_ATTACHMENT |
          GPUTextureUsage.COPY_SRC |
          GPUTextureUsage.COPY_DST,
      });

    this.posA = stateTexture();
    this.posB = stateTexture();
    this.velA = stateTexture();
    this.velB = stateTexture();

    const dataTexture = (width: number) =>
      device.createTexture({
        size: [width, 1],
        format: "rgba32float",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
    this.clauseVarsWidth = Math.max(1, clauseVars.length / 4);
    this.clauseQWidth = Math.max(1, clauseQ.length / 4);
    this.clauseVars = dataTexture(this.clauseVarsWidth);
    this.clauseQ = dataTexture(this.clauseQWidth);

    device.queue.writeTexture(
      { texture: this.clauseVars },
      clauseVars,
      { rowsPerImage: 1 },
      { width: this.clauseVarsWidth, height: 1 },
    );
    device.queue.writeTexture(
      { texture: this.clauseQ },
      clauseQ,
      { rowsPerImage: 1 },
      { width: this.clauseQWidth, height: 1 },
    );

    this.writeState(initial);

    const readSize = this.bytesPerRow * this.rows;
    this.readPos = device.createBuffer({
      size: readSize,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this.readVel = device.createBuffer({
      size: readSize,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  }

  private createPipeline(
    vertex: GPUShaderModule,
    program: ParsedProgram,
  ): GPURenderPipeline {
    const layouts: GPUBindGroupLayout[] = [
      this.device.createBindGroupLayout({
        entries: [
          {
            binding: 0,
            visibility: GPUShaderStage.FRAGMENT,
            buffer: { type: "uniform" },
          },
        ],
      }),
    ];
    if (program.textures.length > 0) {
      layouts.push(
        this.device.createBindGroupLayout({
          entries: program.textures.map((texture) => ({
            binding: texture.binding,
            visibility: GPUShaderStage.FRAGMENT,
            // The simulation state is rgba32float, which cannot be filtered.
            texture: { sampleType: "unfilterable-float" as const },
          })),
        }),
      );
    }
    return this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({
        bindGroupLayouts: layouts,
      }),
      vertex: { module: vertex, entryPoint: "vs" },
      fragment: {
        module: this.device.createShaderModule({ code: program.code }),
        entryPoint: "main",
        targets: [{ format: "rgba32float" }],
      },
      primitive: { topology: "triangle-list" },
    });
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
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("WebGPU is available but no adapter was found.");
    const device = await adapter.requestDevice();
    return new WebGpuPhysics(device, config, clauseVars, clauseQ, initial);
  }

  private writeState(state: CpuState): void {
    const bytesPerRow = this.bytesPerRow;
    const rowsPerImage = this.rows;
    const size = {
      width: this.particles,
      height: this.rows,
      depthOrArrayLayers: 1,
    };
    this.device.queue.writeTexture(
      { texture: this.posA },
      state.pos,
      { bytesPerRow, rowsPerImage },
      size,
    );
    this.device.queue.writeTexture(
      { texture: this.velA },
      state.vel,
      { bytesPerRow, rowsPerImage },
      size,
    );
    this.cur = 0;
  }

  reset(state: CpuState): void {
    if (this.disposed) return;
    this.writeState(state);
  }

  private textureFor(name: string, pos: GPUTexture, vel: GPUTexture): GPUTexture {
    switch (name) {
      case "uPos":
        return pos;
      case "uVel":
        return vel;
      case "uClauseVars":
        return this.clauseVars;
      case "uClauseQ":
        return this.clauseQ;
      default:
        throw new Error(`WebGPU physics shader asked for unknown texture "${name}".`);
    }
  }

  private uniformGroup(
    pipeline: GPURenderPipeline,
    buffer: GPUBuffer,
  ): GPUBindGroup {
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer } }],
    });
  }

  private textureGroup(
    pipeline: GPURenderPipeline,
    program: ParsedProgram,
    pos: GPUTexture,
    vel: GPUTexture,
  ): GPUBindGroup {
    if (program.textures.length === 0) {
      throw new Error("WebGPU physics shader has no texture bindings.");
    }
    const group = program.textures[0]!.group;
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(group),
      entries: program.textures.map((texture) => ({
        binding: texture.binding,
        resource: this.textureFor(texture.name, pos, vel).createView(),
      })),
    });
  }

  private runPass(
    pipeline: GPURenderPipeline,
    uniformGroup: GPUBindGroup,
    textureGroup: GPUBindGroup,
    target: GPUTexture,
  ): void {
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: target.createView(),
          loadOp: "clear",
          storeOp: "store",
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, uniformGroup);
    pass.setBindGroup(1, textureGroup);
    pass.draw(3);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  async advance(dt: number, substeps: number, params: SimParams): Promise<CpuState> {
    if (this.disposed) throw new Error("WebGPU physics has been disposed.");

    const steps = Math.max(1, Math.min(4, Math.round(substeps)));
    const stepDt = dt / steps;
    const forceValues = {
      uDt: stepDt,
      uDamping: params.damping,
      uClauseStrength: params.clauseStrength,
      uParticleStrength: params.particleStrength,
      uWallStrength: params.wallStrength,
      uWallRadius: params.wallRadius,
      uClauseEps: params.clauseEps,
      uParticleEps: params.particleEps,
      uMaxForce: params.maxForce,
    };

    for (let step = 0; step < steps; step++) {
      const next = 1 - this.cur;
      const posCur = this.cur === 0 ? this.posA : this.posB;
      const velCur = this.cur === 0 ? this.velA : this.velB;
      const posNext = next === 0 ? this.posA : this.posB;
      const velNext = next === 0 ? this.velA : this.velB;

      this.device.queue.writeBuffer(
        this.forceUniforms,
        0,
        uniformValues(this.forceProgram, forceValues),
      );
      this.runPass(
        this.forcePipeline,
        this.uniformGroup(this.forcePipeline, this.forceUniforms),
        this.textureGroup(this.forcePipeline, this.forceProgram, posCur, velCur),
        velNext,
      );

      this.device.queue.writeBuffer(
        this.positionUniforms,
        0,
        uniformValues(this.positionProgram, { uDt: stepDt }),
      );
      this.runPass(
        this.positionPipeline,
        this.uniformGroup(this.positionPipeline, this.positionUniforms),
        this.textureGroup(
          this.positionPipeline,
          this.positionProgram,
          posCur,
          velNext,
        ),
        posNext,
      );

      this.cur = next;
    }

    const posCur = this.cur === 0 ? this.posA : this.posB;
    const velCur = this.cur === 0 ? this.velA : this.velB;
    const encoder = this.device.createCommandEncoder();
    const copy = (texture: GPUTexture, buffer: GPUBuffer) =>
      encoder.copyTextureToBuffer(
        { texture, mipLevel: 0, origin: { x: 0, y: 0, z: 0 } },
        {
          buffer,
          offset: 0,
          bytesPerRow: this.bytesPerRow,
          rowsPerImage: this.rows,
        },
        {
          width: this.particles,
          height: this.rows,
          depthOrArrayLayers: 1,
        },
      );
    copy(posCur, this.readPos);
    copy(velCur, this.readVel);
    this.device.queue.submit([encoder.finish()]);

    await Promise.all([
      this.readPos.mapAsync(GPUMapMode.READ),
      this.readVel.mapAsync(GPUMapMode.READ),
    ]);
    const pos = new Float32Array(
      this.readPos.getMappedRange().slice(0),
    );
    const vel = new Float32Array(
      this.readVel.getMappedRange().slice(0),
    );
    this.readPos.unmap();
    this.readVel.unmap();

    return { pos, vel };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.posA.destroy();
    this.posB.destroy();
    this.velA.destroy();
    this.velB.destroy();
    this.clauseVars.destroy();
    this.clauseQ.destroy();
    this.readPos.destroy();
    this.readVel.destroy();
    this.forceUniforms.destroy();
    this.positionUniforms.destroy();
    this.device.destroy();
  }
}
