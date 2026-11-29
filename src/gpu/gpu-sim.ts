import type { Cnf } from "../cnf";
import { SliceBasis } from "../slice";
import { atlasVectors } from "../atlas";
import {
  bindTexture,
  compileProgram,
  createFloatDataTexture,
  createGL,
  createTarget,
  deleteTarget,
  type ProgramInfo,
  type RenderTarget,
  type StorageMode,
  uniform1f,
  uniform1i,
  uniform2f,
  uniform3f,
  updateFloatDataTexture,
  updateTarget,
} from "./gl";
import { compileWasmGrid } from "@random-mesh/rmsl/wasm";
import {
  buildShaders,
  forceNode,
  positionNode,
  POSITION_LIMIT,
  SHAPE_LIMIT,
  VELOCITY_LIMIT,
  type ShaderSet,
  type SimConfig,
} from "./shaders";
import { WebGpuPhysics } from "./physics-webgpu";
import type {
  GpuCallbacks,
  GpuStats,
  ShapeStats,
  SimParams,
  SolutionInfo,
  ViewInfo,
} from "./types";
import { LIMITS } from "../limits";

const MAX_VARS = LIMITS.maxVars;
const MAX_CLAUSES = LIMITS.maxClauses;
const MAX_PARTICLES = LIMITS.maxParticles;
const MIN_PARTICLES = LIMITS.minParticles;
const VIEW_EXTENT = 3.0;
const SPEED_SCALE = 8;
const SIGMA = 0.9;

type ViewState = {
  basis: SliceBasis;
  viewport: { x: number; y: number; w: number; h: number };
  aspect: number;
  fixed: boolean;
  label: string;
};

type Programs = {
  force: ProgramInfo;
  position: ProgramInfo;
  display: ProgramInfo;
  clauseDisplay: ProgramInfo;
  heat: ProgramInfo;
  solution: ProgramInfo;
  solutionData: ProgramInfo;
  shape: ProgramInfo;
  particle: ProgramInfo;
  clause: ProgramInfo;
};

type InitialData = {
  pos: Float32Array | Uint8Array;
  vel: Float32Array | Uint8Array;
};

type CpuTexture = {
  data: ArrayLike<number>;
  width: number;
  height: number;
  channels: 4;
};

type CpuGridFn = (
  ctx: {
    uniforms: Record<string, number>;
    textures: Record<string, CpuTexture>;
  },
  width: number,
  height: number,
  out?: Float32Array,
) => Float32Array;

function clampInt(value: number, low: number, high: number): number {
  return Math.max(low, Math.min(high, Math.round(value)));
}

function gaussian(): number {
  const a = Math.max(Math.random(), 1e-12);
  const b = Math.random();
  return Math.sqrt(-2 * Math.log(a)) * Math.cos(2 * Math.PI * b);
}

function pack16JS(value: number, low: number, high: number): [number, number] {
  const unit = Math.max(0, Math.min(1, (value - low) / (high - low))) * 65535;
  const highByte = Math.floor(unit / 256);
  const lowByte = Math.round(unit - highByte * 256);
  return [highByte, lowByte];
}

function unpack16JS(highByte: number, lowByte: number, low: number, high: number): number {
  return ((highByte * 256 + lowByte) / 65535) * (high - low) + low;
}

export class GpuSim {
  private readonly canvas: HTMLCanvasElement;
  private readonly callbacks: GpuCallbacks;
  private readonly gl: WebGL2RenderingContext;
  private readonly floatTargets: boolean;
  private readonly vao: WebGLVertexArrayObject;

  private cnf: Cnf;
  private particleCount: number;
  private params: SimParams;

  private mode: StorageMode = "packed16";
  private rows = 1;
  private cpuRows = 1;
  private numVars = 0;
  private clauseCount = 0;
  private config: SimConfig | null = null;
  private shaders: ShaderSet | null = null;
  private programs: Programs | null = null;

  private posA: RenderTarget | null = null;
  private posB: RenderTarget | null = null;
  private velA: RenderTarget | null = null;
  private velB: RenderTarget | null = null;
  private displayRT: RenderTarget | null = null;
  private clauseDisplayRT: RenderTarget | null = null;
  private solutionRT: RenderTarget | null = null;
  private solutionDataRT: RenderTarget | null = null;
  private shapeRT: RenderTarget | null = null;
  private clauseVarsTex: WebGLTexture | null = null;
  private clauseQTex: WebGLTexture | null = null;
  private anchorTex: WebGLTexture | null = null;
  private basisTex: WebGLTexture | null = null;

  private clauseVarsData = new Float32Array(0);
  private clauseQData = new Float32Array(0);
  private anchorData = new Float32Array(0);
  private basisData = new Float32Array(0);
  private basisU = new Float32Array(0);
  private basisV = new Float32Array(0);
  private initialData: InitialData | null = null;

  private views: ViewState[] = [];
  private viewSignature = "";
  private atlasSeed = 0;
  private cur = 0;
  private solutionRows = 1;
  private solutions: SolutionInfo[] = [];
  private solutionParticles = 0;
  private shape: ShapeStats | null = null;

  private cpuPos: Float32Array<ArrayBuffer> = new Float32Array(0);
  private cpuVel: Float32Array<ArrayBuffer> = new Float32Array(0);
  private cpuPosOut: Float32Array<ArrayBuffer> = new Float32Array(0);
  private cpuVelOut: Float32Array<ArrayBuffer> = new Float32Array(0);
  private wasmForce: CpuGridFn | null = null;
  private wasmPosition: CpuGridFn | null = null;
  private webgpuPhysics: WebGpuPhysics | null = null;
  private webgpuBusy = false;
  private webgpuGeneration = 0;
  private physicsLabel = "GPU · GLSL fragment";

  private paused = false;
  private disposed = false;
  private failed = false;
  private raf = 0;
  private lastTime = 0;
  private accumulator = 0;
  private statsTime = 0;
  private statsFrames = 0;

  constructor(
    canvas: HTMLCanvasElement,
    cnf: Cnf,
    particleCount: number,
    params: SimParams,
    callbacks: GpuCallbacks,
  ) {
    this.canvas = canvas;
    this.callbacks = callbacks;
    this.cnf = cnf;
    this.particleCount = clampInt(particleCount, MIN_PARTICLES, MAX_PARTICLES);
    this.params = { ...params };

    const { gl, floatTargets } = createGL(canvas);
    this.gl = gl;
    this.floatTargets = floatTargets;

    const vao = gl.createVertexArray();
    if (!vao) throw new Error("Could not create a vertex array.");
    this.vao = vao;
    gl.bindVertexArray(vao);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.SCISSOR_TEST);

    this.ensureViews();
    this.rebuild();
    this.resize();

    canvas.addEventListener("webglcontextlost", this.handleContextLost);
    this.lastTime = performance.now();
    this.raf = requestAnimationFrame(this.frame);
  }

  setProblem(cnf: Cnf): void {
    if (this.disposed) return;
    if (cnf.numVars > MAX_VARS || cnf.clauses.length > MAX_CLAUSES) {
      this.callbacks.onError(
        `The problem is outside this toy's limits (${MAX_VARS} variables, ${MAX_CLAUSES} clauses).`,
      );
      return;
    }
    this.cnf = cnf;
    try {
      this.rebuild();
    } catch (error) {
      this.fail(error);
    }
  }

  setParticleCount(count: number): void {
    if (this.disposed) return;
    const next = clampInt(count, MIN_PARTICLES, MAX_PARTICLES);
    if (next === this.particleCount) return;
    this.particleCount = next;
    try {
      this.rebuild();
    } catch (error) {
      this.fail(error);
    }
  }

  setParams(next: SimParams): void {
    if (this.disposed) return;
    const previous = this.params;
    const needsRebuild =
      next.physicsBackend !== previous.physicsBackend ||
      next.sampled !== previous.sampled ||
      next.neighborCount !== previous.neighborCount ||
      next.forcePacked !== previous.forcePacked;
    const layoutChanged =
      next.viewMode !== previous.viewMode ||
      next.atlasSize !== previous.atlasSize;

    this.params = { ...next };

    if (needsRebuild) {
      try {
        this.rebuild();
      } catch (error) {
        this.fail(error);
      }
      return;
    }

    if (layoutChanged) {
      this.ensureViews();
      this.resize();
    }
  }

  setPaused(paused: boolean): void {
    this.paused = paused;
  }

  reset(): void {
    if (this.disposed) return;

    const cpuBackend =
      this.params.physicsBackend === "wasm" ||
      this.params.physicsBackend === "webgpu";
    if (cpuBackend) {
      const state = this.makeInitialFloatState();
      this.cpuPos = state.pos;
      this.cpuVel = state.vel;
      this.cpuPosOut = new Float32Array(state.pos.length);
      this.cpuVelOut = new Float32Array(state.vel.length);
      this.webgpuPhysics?.reset(state);
      this.uploadFloatState(state);
    } else {
      this.uploadInitialState();
    }

    this.clearSolution();
    this.solutions = [];
    this.solutionParticles = 0;
    this.shape = null;
    this.cur = 0;
    this.accumulator = 0;
  }

  newSlices(): void {
    if (this.params.viewMode === "atlas") {
      this.atlasSeed++;
      this.ensureViews();
      this.resize();
      return;
    }
    for (const view of this.views) view.basis.randomize();
  }

  resize(): void {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(2, Math.round(rect.width * dpr));
    const height = Math.max(2, Math.round(rect.height * dpr));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }

    if (this.params.viewMode === "atlas") {
      const grid = Math.max(2, Math.round(this.params.atlasSize));
      for (let row = 0; row < grid; row++) {
        const y0 = height - Math.floor(((row + 1) * height) / grid);
        const y1 = height - Math.floor((row * height) / grid);
        for (let col = 0; col < grid; col++) {
          const x0 = Math.floor((col * width) / grid);
          const x1 = Math.floor(((col + 1) * width) / grid);
          const view = this.views[row * grid + col];
          if (!view) continue;
          view.viewport = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
          view.aspect = (x1 - x0) / Math.max(1, y1 - y0);
        }
      }
      return;
    }

    const view = this.views[0];
    if (view) {
      view.viewport = { x: 0, y: 0, w: width, h: height };
      view.aspect = width / Math.max(1, height);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.raf) cancelAnimationFrame(this.raf);
    this.canvas.removeEventListener("webglcontextlost", this.handleContextLost);
    this.disposeResources();
    this.gl.deleteVertexArray(this.vao);
  }

  private ensureViews(): void {
    const n = this.cnf.numVars;
    const mode = this.params.viewMode;
    const grid = mode === "atlas" ? Math.max(2, Math.round(this.params.atlasSize)) : 1;
    const count = mode === "atlas" ? grid * grid : 1;
    const signature = `${mode}:${grid}:${n}:${this.atlasSeed}`;
    if (this.views.length === count && this.viewSignature === signature) return;

    this.viewSignature = signature;

    if (mode === "atlas") {
      this.views = Array.from({ length: count }, (_, index) => {
        const vectors = atlasVectors(index, grid, n, this.atlasSeed);
        const basis = new SliceBasis(n);
        basis.setVectors(vectors.u, vectors.v);
        return {
          basis,
          viewport: { x: 0, y: 0, w: 1, h: 1 },
          aspect: 1,
          fixed: true,
          label: vectors.code,
        };
      });
      return;
    }

    this.views = [
      {
        basis: new SliceBasis(n),
        viewport: { x: 0, y: 0, w: 1, h: 1 },
        aspect: 1,
        fixed: false,
        label: "",
      },
    ];
  }

  private rebuild(): void {
    if (this.cnf.numVars > MAX_VARS) {
      throw new Error(
        `This toy supports up to ${MAX_VARS} variables; the problem declares ${this.cnf.numVars}.`,
      );
    }
    if (this.cnf.clauses.length > MAX_CLAUSES) {
      throw new Error(
        `This toy supports up to ${MAX_CLAUSES} clauses; the problem declares ${this.cnf.clauses.length}.`,
      );
    }

    this.disposeResources();
    this.ensureViews();

    const preferred: StorageMode =
      !this.params.forcePacked && this.floatTargets ? "float32" : "packed16";

    try {
      this.build(preferred);
    } catch (error) {
      if (preferred === "float32") {
        this.disposeResources();
        this.build("packed16");
      } else {
        throw error;
      }
    }

    this.resize();
  }

  private build(mode: StorageMode): void {
    const gl = this.gl;
    const n = this.cnf.numVars;
    const m = this.cnf.clauses.length;

    this.mode = mode;
    this.numVars = n;
    this.clauseCount = m;
    this.rows = mode === "float32" ? Math.ceil(n / 4) : Math.ceil(n / 2);
    this.cpuRows = Math.max(1, Math.ceil(n / 4));
    this.solutionRows = this.cpuRows;
    this.solutions = [];
    this.solutionParticles = 0;

    this.config = {
      particleCount: this.particleCount,
      numVars: n,
      clauseCount: m,
      rows: this.rows,
      mode,
      sampled: this.params.sampled,
      neighborCount: this.params.neighborCount,
    };

    this.buildClauseData();
    this.clauseVarsTex = createFloatDataTexture(
      gl,
      m,
      1,
      this.clauseVarsData,
    );
    this.clauseQTex = createFloatDataTexture(gl, m, 1, this.clauseQData);
    this.anchorTex = createFloatDataTexture(
      gl,
      m,
      this.rows,
      this.anchorData,
    );

    this.basisData = new Float32Array(this.rows * 2 * 4);
    this.basisTex = createFloatDataTexture(
      gl,
      this.rows,
      2,
      this.basisData,
    );
    this.basisU = new Float32Array(n);
    this.basisV = new Float32Array(n);

    this.shaders = buildShaders(this.config);
    const vertex = this.shaders.fullscreenVertex;
    this.programs = {
      force: compileProgram(gl, vertex, this.shaders.forceFragment),
      position: compileProgram(gl, vertex, this.shaders.positionFragment),
      display: compileProgram(gl, vertex, this.shaders.displayFragment),
      clauseDisplay: compileProgram(
        gl,
        vertex,
        this.shaders.clauseDisplayFragment,
      ),
      heat: compileProgram(gl, vertex, this.shaders.heatFragment),
      solution: compileProgram(gl, vertex, this.shaders.solutionFragment),
      solutionData: compileProgram(
        gl,
        vertex,
        this.shaders.solutionDataFragment,
      ),
      shape: compileProgram(gl, vertex, this.shaders.shapeFragment),
      particle: compileProgram(
        gl,
        this.shaders.particleVertex,
        this.shaders.particleFragment,
      ),
      clause: compileProgram(
        gl,
        this.shaders.clauseVertex,
        this.shaders.clauseFragment,
      ),
    };

    const initialState = this.makeInitialFloatState();
    this.cpuPos = initialState.pos;
    this.cpuVel = initialState.vel;
    this.cpuPosOut = new Float32Array(initialState.pos.length);
    this.cpuVelOut = new Float32Array(initialState.vel.length);
    this.initialData = this.packInitialState(initialState);
    this.posA = createTarget(
      gl,
      this.particleCount,
      this.rows,
      mode,
      this.initialData.pos,
    );
    this.posB = createTarget(gl, this.particleCount, this.rows, mode);
    this.velA = createTarget(
      gl,
      this.particleCount,
      this.rows,
      mode,
      this.initialData.vel,
    );
    this.velB = createTarget(gl, this.particleCount, this.rows, mode);
    this.displayRT = createTarget(gl, this.particleCount, 1, "packed16");
    this.clauseDisplayRT = createTarget(
      gl,
      Math.max(1, m),
      1,
      "packed16",
    );
    this.solutionRT = createTarget(
      gl,
      this.particleCount,
      1,
      "packed16",
      new Uint8Array(this.particleCount * 4),
    );
    this.solutionDataRT = createTarget(
      gl,
      this.particleCount,
      this.solutionRows,
      "packed16",
    );
    this.shapeRT = createTarget(gl, 1, 1, "packed16");
    this.shape = null;
    this.cur = 0;
    this.accumulator = 0;
    this.setupPhysicsBackend();
  }

  private buildClauseData(): void {
    const m = this.cnf.clauses.length;
    const rows = this.rows;

    this.clauseVarsData = new Float32Array(m * 4);
    this.clauseQData = new Float32Array(m * 4);
    this.anchorData = new Float32Array(m * rows * 4);

    for (let j = 0; j < m; j++) {
      const clause = this.cnf.clauses[j]!;
      const q = clause.map((literal) => (literal.positive ? -1 : 1));

      for (let k = 0; k < 3; k++) {
        const variable = clause[k]!.variable;
        this.clauseVarsData[j * 4 + k] = variable;
        this.clauseQData[j * 4 + k] = q[k]!;

        const row = Math.floor(variable / 4);
        const lane = variable % 4;
        this.anchorData[(row * m + j) * 4 + lane] = q[k]!;
      }
      this.clauseVarsData[j * 4 + 3] = 1;
    }
  }

  private makeInitialFloatState(): {
    pos: Float32Array<ArrayBuffer>;
    vel: Float32Array<ArrayBuffer>;
  } {
    const p = this.particleCount;
    const rows = this.cpuRows;
    const n = this.numVars;
    const pos = new Float32Array(p * rows * 4);
    const vel = new Float32Array(p * rows * 4);

    for (let i = 0; i < p; i++) {
      for (let k = 0; k < n; k++) {
        const position = Math.max(
          -3.5,
          Math.min(3.5, gaussian() * 0.55),
        );
        const velocity = Math.max(
          -2,
          Math.min(2, gaussian() * 0.04),
        );
        const index =
          (i * rows + Math.floor(k / 4)) * 4 + (k % 4);
        pos[index] = position;
        vel[index] = velocity;
      }
    }

    return { pos, vel };
  }

  private packInitialState(state: {
    pos: Float32Array<ArrayBuffer>;
    vel: Float32Array<ArrayBuffer>;
  }): InitialData {
    if (this.mode === "float32") return state;

    const p = this.particleCount;
    const rows = this.rows;
    const cpuRows = this.cpuRows;
    const n = this.numVars;
    const pos = new Uint8Array(p * rows * 4);
    const vel = new Uint8Array(p * rows * 4);

    for (let i = 0; i < p; i++) {
      for (let k = 0; k < n; k++) {
        const source =
          (i * cpuRows + Math.floor(k / 4)) * 4 + (k % 4);
        const index =
          (i * rows + Math.floor(k / 2)) * 4 + (k % 2) * 2;
        const [ph, pl] = pack16JS(
          state.pos[source]!,
          -POSITION_LIMIT,
          POSITION_LIMIT,
        );
        const [vh, vl] = pack16JS(
          state.vel[source]!,
          -VELOCITY_LIMIT,
          VELOCITY_LIMIT,
        );
        pos[index] = ph;
        pos[index + 1] = pl;
        vel[index] = vh;
        vel[index + 1] = vl;
      }
    }

    return { pos, vel };
  }

  private uploadFloatState(state: {
    pos: Float32Array<ArrayBuffer>;
    vel: Float32Array<ArrayBuffer>;
  }): void {
    if (!this.posA || !this.velA) return;
    const packed = this.packInitialState(state);
    updateTarget(this.gl, this.posA, this.mode, packed.pos);
    updateTarget(this.gl, this.velA, this.mode, packed.vel);
    this.cur = 0;
  }

  private uploadInitialState(): void {
    if (!this.initialData || !this.posA || !this.velA) return;
    updateTarget(
      this.gl,
      this.posA,
      this.mode,
      this.initialData.pos,
    );
    updateTarget(
      this.gl,
      this.velA,
      this.mode,
      this.initialData.vel,
    );
  }

  private fallbackToGlsl(label = "GPU · GLSL fragment (fallback)"): void {
    this.params = { ...this.params, physicsBackend: "glsl" };
    this.physicsLabel = label;
    this.callbacks.onPhysicsBackend?.("glsl");
  }

  private setupPhysicsBackend(): void {
    this.wasmForce = null;
    this.wasmPosition = null;
    this.physicsLabel = "GPU · GLSL fragment";

    if (this.params.physicsBackend === "wasm") {
      if (!this.config) return;
      try {
        const cpuConfig: SimConfig = {
          ...this.config,
          mode: "float32",
          rows: this.cpuRows,
        };
        this.wasmForce = compileWasmGrid(
          () => forceNode(cpuConfig),
          { name: "force", params: [], float: "f32" },
        ) as CpuGridFn;
        this.wasmPosition = compileWasmGrid(
          () => positionNode(cpuConfig),
          { name: "position", params: [], float: "f32" },
        ) as CpuGridFn;
        this.physicsLabel = "CPU · WASM grid";
      } catch (error) {
        this.callbacks.onError(
          `Could not compile the WASM physics target: ${
            error instanceof Error ? error.message : String(error)
          }`,
        );
        this.fallbackToGlsl();
      }
      return;
    }

    if (this.params.physicsBackend === "webgpu") {
      this.physicsLabel = "GPU · WebGPU starting…";
      void this.startWebGpuPhysics();
    }
  }

  private async startWebGpuPhysics(): Promise<void> {
    const config = this.config;
    if (!config) return;
    const generation = ++this.webgpuGeneration;
    try {
      const physics = await WebGpuPhysics.create(
        { ...config, mode: "float32", rows: this.cpuRows },
        this.clauseVarsData,
        this.clauseQData,
        { pos: this.cpuPos.slice(), vel: this.cpuVel.slice() },
      );
      if (this.disposed || generation !== this.webgpuGeneration) {
        physics.dispose();
        return;
      }
      this.webgpuPhysics?.dispose();
      this.webgpuPhysics = physics;
      this.physicsLabel = "GPU · WebGPU compute";
    } catch (error) {
      if (this.disposed || generation !== this.webgpuGeneration) return;
      this.callbacks.onError(
        `WebGPU physics is unavailable: ${
          error instanceof Error ? error.message : String(error)
        } Falling back to GLSL.`,
      );
      this.fallbackToGlsl();
    }
  }

  private frame = (time: number): void => {
    if (this.disposed || this.failed) return;
    const dt = this.lastTime
      ? Math.min(Math.max((time - this.lastTime) / 1000, 0), 0.05)
      : 0;
    this.lastTime = time;

    try {
      for (const view of this.views) {
        if (!view.fixed) {
          view.basis.update(dt, this.params.driftSpeed, this.params.spinSpeed);
        }
      }

      if (!this.paused) {
        if (
          this.params.physicsBackend === "webgpu" &&
          this.webgpuPhysics
        ) {
          this.stepWebGpuPhysics(dt);
        } else {
          this.accumulator += dt;
          const step = 1 / 120;
          let steps = 0;
          while (this.accumulator >= step && steps < 4) {
            this.simulate(step);
            this.accumulator -= step;
            steps++;
          }
          if (steps === 4) this.accumulator = 0;
          if (steps > 0 && this.params.physicsBackend === "wasm") {
            this.uploadFloatState({
              pos: this.cpuPos,
              vel: this.cpuVel,
            });
          }
        }
      }

      this.renderSolution();
      for (let i = 0; i < this.views.length; i++) this.renderView(i);

      this.statsTime += dt;
      this.statsFrames++;
      if (this.statsTime >= 0.35) {
        this.emitStats(this.statsFrames / this.statsTime);
        this.statsTime = 0;
        this.statsFrames = 0;
      }
    } catch (error) {
      this.fail(error);
      return;
    }

    this.raf = requestAnimationFrame(this.frame);
  };

  private stepWebGpuPhysics(dt: number): void {
    if (this.webgpuBusy || !this.webgpuPhysics) return;
    const physics = this.webgpuPhysics;
    this.webgpuBusy = true;
    const steps = Math.max(1, Math.min(4, Math.round(dt / (1 / 120)) || 1));
    physics
      .advance(dt, steps, this.params)
      .then((state) => {
        if (this.disposed || this.webgpuPhysics !== physics) return;
        this.cpuPos = state.pos;
        this.cpuVel = state.vel;
        this.uploadFloatState(state);
      })
      .catch((error: unknown) => {
        if (this.disposed || this.webgpuPhysics !== physics) return;
        this.callbacks.onError(
          `WebGPU physics failed: ${
            error instanceof Error ? error.message : String(error)
          } Falling back to GLSL.`,
        );
        this.fallbackToGlsl();
        physics.dispose();
        this.webgpuPhysics = null;
      })
      .finally(() => {
        this.webgpuBusy = false;
      });
  }

  private simulateWasm(dt: number): void {
    const force = this.wasmForce;
    const position = this.wasmPosition;
    if (!force || !position) return;

    const p = this.particleCount;
    const rows = this.cpuRows;
    const m = Math.max(1, this.clauseCount);
    const posTexture: CpuTexture = {
      data: this.cpuPos,
      width: p,
      height: rows,
      channels: 4,
    };
    const velTexture: CpuTexture = {
      data: this.cpuVel,
      width: p,
      height: rows,
      channels: 4,
    };
    const clauseVarsTexture: CpuTexture = {
      data: this.clauseVarsData,
      width: m,
      height: 1,
      channels: 4,
    };
    const clauseQTexture: CpuTexture = {
      data: this.clauseQData,
      width: m,
      height: 1,
      channels: 4,
    };

    const params = this.params;
    try {
      force(
        {
          uniforms: {
            uDt: dt,
            uDamping: params.damping,
            uClauseStrength: params.clauseStrength,
            uParticleStrength: params.particleStrength,
            uWallStrength: params.wallStrength,
            uWallRadius: params.wallRadius,
            uClauseEps: params.clauseEps,
            uParticleEps: params.particleEps,
            uMaxForce: params.maxForce,
          },
          textures: {
            uPos: posTexture,
            uVel: velTexture,
            uClauseVars: clauseVarsTexture,
            uClauseQ: clauseQTexture,
          },
        },
        p,
        rows,
        this.cpuVelOut,
      );

      position(
        {
          uniforms: { uDt: dt },
          textures: {
            uPos: posTexture,
            uVel: {
              ...velTexture,
              data: this.cpuVelOut,
            },
          },
        },
        p,
        rows,
        this.cpuPosOut,
      );
    } catch (error) {
      this.callbacks.onError(
        `WASM physics failed: ${
          error instanceof Error ? error.message : String(error)
        } Falling back to GLSL.`,
      );
      this.fallbackToGlsl();
      this.wasmForce = null;
      this.wasmPosition = null;
      return;
    }

    const pos = this.cpuPos;
    this.cpuPos = this.cpuPosOut;
    this.cpuPosOut = pos;
    const vel = this.cpuVel;
    this.cpuVel = this.cpuVelOut;
    this.cpuVelOut = vel;
  }

  private simulate(dt: number): void {
    if (this.params.physicsBackend === "wasm") {
      this.simulateWasm(dt);
      return;
    }
    if (
      !this.programs ||
      !this.posA ||
      !this.posB ||
      !this.velA ||
      !this.velB
    ) {
      return;
    }
    const gl = this.gl;
    const next = 1 - this.cur;
    const posCur = this.posTarget(this.cur);
    const velCur = this.velTarget(this.cur);
    const posNext = this.posTarget(next);
    const velNext = this.velTarget(next);

    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.bindVertexArray(this.vao);

    // Velocity / force pass.
    gl.bindFramebuffer(gl.FRAMEBUFFER, velNext.framebuffer);
    gl.viewport(0, 0, this.particleCount, this.rows);
    gl.useProgram(this.programs.force.program);
    bindTexture(gl, 0, posCur.texture);
    bindTexture(gl, 1, velCur.texture);
    bindTexture(gl, 2, this.clauseVarsTex);
    bindTexture(gl, 3, this.clauseQTex);
    uniform1i(gl, this.programs.force, "uPos", 0);
    uniform1i(gl, this.programs.force, "uVel", 1);
    uniform1i(gl, this.programs.force, "uClauseVars", 2);
    uniform1i(gl, this.programs.force, "uClauseQ", 3);
    this.setSimulationUniforms(this.programs.force, dt);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // Position integration pass.
    gl.bindFramebuffer(gl.FRAMEBUFFER, posNext.framebuffer);
    gl.viewport(0, 0, this.particleCount, this.rows);
    gl.useProgram(this.programs.position.program);
    bindTexture(gl, 0, posCur.texture);
    bindTexture(gl, 1, velNext.texture);
    uniform1i(gl, this.programs.position, "uPos", 0);
    uniform1i(gl, this.programs.position, "uVel", 1);
    uniform1f(gl, this.programs.position, "uDt", dt);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    this.cur = next;
  }

  private setSimulationUniforms(program: ProgramInfo, dt: number): void {
    const p = this.params;
    uniform1f(this.gl, program, "uDt", dt);
    uniform1f(this.gl, program, "uDamping", p.damping);
    uniform1f(this.gl, program, "uClauseStrength", p.clauseStrength);
    uniform1f(this.gl, program, "uParticleStrength", p.particleStrength);
    uniform1f(this.gl, program, "uWallStrength", p.wallStrength);
    uniform1f(this.gl, program, "uWallRadius", p.wallRadius);
    uniform1f(this.gl, program, "uClauseEps", p.clauseEps);
    uniform1f(this.gl, program, "uParticleEps", p.particleEps);
    uniform1f(this.gl, program, "uMaxForce", p.maxForce);
  }

  private clearSolution(): void {
    if (!this.solutionRT) return;
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.solutionRT.framebuffer);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  private renderSolution(): void {
    if (
      !this.programs ||
      !this.solutionRT ||
      !this.solutionDataRT ||
      !this.posA ||
      !this.posB ||
      !this.clauseVarsTex ||
      !this.clauseQTex
    ) {
      return;
    }
    const gl = this.gl;
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.bindVertexArray(this.vao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.solutionRT.framebuffer);
    gl.viewport(0, 0, this.particleCount, 1);
    gl.useProgram(this.programs.solution.program);
    bindTexture(gl, 0, this.posTarget(this.cur).texture);
    bindTexture(gl, 1, this.clauseVarsTex);
    bindTexture(gl, 2, this.clauseQTex);
    uniform1i(gl, this.programs.solution, "uPos", 0);
    uniform1i(gl, this.programs.solution, "uClauseVars", 1);
    uniform1i(gl, this.programs.solution, "uClauseQ", 2);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // Pack each particle's rounded ±1 assignment into a small RGBA8 texture so
    // the CPU can list the distinct solutions without reading float state.
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.solutionDataRT.framebuffer);
    gl.viewport(0, 0, this.particleCount, this.solutionRows);
    gl.useProgram(this.programs.solutionData.program);
    bindTexture(gl, 0, this.posTarget(this.cur).texture);
    uniform1i(gl, this.programs.solutionData, "uPos", 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  private renderView(index: number): void {
    if (
      !this.programs ||
      !this.displayRT ||
      !this.clauseDisplayRT ||
      !this.solutionRT ||
      !this.basisTex ||
      !this.posA ||
      !this.posB ||
      !this.velA ||
      !this.velB
    ) {
      return;
    }

    const gl = this.gl;
    const view = this.views[index];
    if (!view) return;

    view.basis.writeSpun(this.basisU, this.basisV);
    this.uploadBasis();

    const posCur = this.posTarget(this.cur);
    const velCur = this.velTarget(this.cur);

    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.bindVertexArray(this.vao);

    // Project particles into this slice's display texture.
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.displayRT.framebuffer);
    gl.viewport(0, 0, this.particleCount, 1);
    gl.useProgram(this.programs.display.program);
    bindTexture(gl, 0, posCur.texture);
    bindTexture(gl, 1, velCur.texture);
    bindTexture(gl, 2, this.basisTex);
    uniform1i(gl, this.programs.display, "uPos", 0);
    uniform1i(gl, this.programs.display, "uVel", 1);
    uniform1i(gl, this.programs.display, "uBasis", 2);
    this.setViewUniforms(this.programs.display, view);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // Project the clause anchors too.
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.clauseDisplayRT.framebuffer);
    gl.viewport(0, 0, Math.max(1, this.clauseCount), 1);
    gl.useProgram(this.programs.clauseDisplay.program);
    bindTexture(gl, 0, this.anchorTex);
    bindTexture(gl, 1, this.basisTex);
    uniform1i(gl, this.programs.clauseDisplay, "uAnchor", 0);
    uniform1i(gl, this.programs.clauseDisplay, "uBasis", 1);
    this.setViewUniforms(this.programs.clauseDisplay, view);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // Compose the viewport on the canvas.
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const box = view.viewport;
    gl.viewport(box.x, box.y, box.w, box.h);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(box.x, box.y, box.w, box.h);
    gl.clearColor(0.012, 0.016, 0.03, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);

    if (this.params.showHeat && this.params.heatOpacity > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      gl.useProgram(this.programs.heat.program);
      bindTexture(gl, 0, this.basisTex);
      bindTexture(gl, 1, this.clauseVarsTex);
      bindTexture(gl, 2, this.clauseQTex);
      uniform1i(gl, this.programs.heat, "uBasis", 0);
      uniform1i(gl, this.programs.heat, "uClauseVars", 1);
      uniform1i(gl, this.programs.heat, "uClauseQ", 2);
      uniform2f(gl, this.programs.heat, "uQuadOrigin", box.x, box.y);
      uniform2f(gl, this.programs.heat, "uViewport", box.w, box.h);
      this.setViewUniforms(this.programs.heat, view);
      uniform1f(gl, this.programs.heat, "uClauseEps", this.params.clauseEps);
      uniform1f(gl, this.programs.heat, "uHeatGain", this.params.heatGain);
      uniform1f(gl, this.programs.heat, "uHeatOpacity", this.params.heatOpacity);
      uniform3f(gl, this.programs.heat, "uHeatLow", 0.015, 0.03, 0.075);
      uniform3f(gl, this.programs.heat, "uHeatHigh", 1.0, 0.32, 0.08);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    const atlas = this.params.viewMode === "atlas";
    const atlasScale = this.params.atlasSize >= 16 ? 0.45 : 0.7;
    const pointSize = atlas
      ? Math.max(1.5, Math.min(5, this.params.pointSize * atlasScale))
      : this.params.pointSize;
    const clauseSize = atlas
      ? Math.max(1.8, pointSize * 1.15)
      : Math.min(9, this.params.pointSize + 3);

    // Particles.
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    gl.useProgram(this.programs.particle.program);
    bindTexture(gl, 0, this.displayRT.texture);
    bindTexture(gl, 1, this.solutionRT.texture);
    uniform1i(gl, this.programs.particle, "uDisplay", 0);
    uniform1i(gl, this.programs.particle, "uSolution", 1);
    uniform2f(gl, this.programs.particle, "uViewport", box.w, box.h);
    uniform1f(gl, this.programs.particle, "uPointSize", pointSize);
    uniform3f(gl, this.programs.particle, "uCool", 0.22, 0.82, 1.0);
    uniform3f(gl, this.programs.particle, "uWarm", 1.0, 0.48, 0.16);
    uniform3f(gl, this.programs.particle, "uSolutionColor", 0.18, 1.0, 0.42);
    gl.drawArraysInstanced(
      gl.TRIANGLE_STRIP,
      0,
      4,
      this.particleCount,
    );

    // Clause markers.
    if (this.params.showClauses && this.clauseCount > 0) {
      gl.useProgram(this.programs.clause.program);
      bindTexture(gl, 0, this.clauseDisplayRT.texture);
      uniform1i(gl, this.programs.clause, "uDisplay", 0);
      uniform2f(gl, this.programs.clause, "uViewport", box.w, box.h);
      uniform1f(gl, this.programs.clause, "uPointSize", clauseSize);
      uniform3f(gl, this.programs.clause, "uAccent", 1.0, 0.25, 0.32);
      gl.drawArraysInstanced(
        gl.TRIANGLE_STRIP,
        0,
        4,
        this.clauseCount,
      );
    }

    gl.disable(gl.BLEND);
  }

  private setViewUniforms(program: ProgramInfo, view: ViewState): void {
    const scale = Math.sqrt(this.numVars / 2) * this.params.zoom;
    uniform1f(this.gl, program, "uScale", scale);
    uniform1f(this.gl, program, "uExtent", VIEW_EXTENT);
    uniform1f(this.gl, program, "uAspect", view.aspect);
    uniform1f(this.gl, program, "uSpeedScale", SPEED_SCALE);
    uniform1f(this.gl, program, "uDepthFalloff", this.params.depthFalloff);
    uniform1f(this.gl, program, "uSigma", SIGMA);
  }

  private uploadBasis(): void {
    if (!this.basisTex) return;
    const n = this.numVars;
    const rows = this.rows;
    for (let r = 0; r < rows; r++) {
      for (let lane = 0; lane < 4; lane++) {
        const k = r * 4 + lane;
        const u = k < n ? this.basisU[k]! : 0;
        const v = k < n ? this.basisV[k]! : 0;
        this.basisData[(r) * 4 + lane] = u;
        this.basisData[(rows + r) * 4 + lane] = v;
      }
    }
    updateFloatDataTexture(
      this.gl,
      this.basisTex,
      rows,
      2,
      this.basisData,
    );
  }

  private posTarget(index: number): RenderTarget {
    return (index === 0 ? this.posA : this.posB)!;
  }

  private velTarget(index: number): RenderTarget {
    return (index === 0 ? this.velA : this.velB)!;
  }

  private renderShape(): void {
    if (
      !this.programs ||
      !this.shapeRT ||
      !this.posA ||
      !this.posB
    ) {
      return;
    }
    const gl = this.gl;
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.bindVertexArray(this.vao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shapeRT.framebuffer);
    gl.viewport(0, 0, 1, 1);
    gl.useProgram(this.programs.shape.program);
    bindTexture(gl, 0, this.posTarget(this.cur).texture);
    uniform1i(gl, this.programs.shape, "uPos", 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  private readShape(): ShapeStats | null {
    if (!this.shapeRT) return null;
    const gl = this.gl;
    const bytes = new Uint8Array(4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shapeRT.framebuffer);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    const radius = unpack16JS(bytes[0]!, bytes[1]!, 0, SHAPE_LIMIT);
    const spread = unpack16JS(bytes[2]!, bytes[3]!, 0, SHAPE_LIMIT);
    const relativeSpread = radius > 1e-6 ? spread / radius : 0;
    return {
      sphere: radius > 0.25 && relativeSpread < 0.2,
      radius,
      spread,
      relativeSpread,
    };
  }

  private readSolutions(): void {
    if (
      this.disposed ||
      !this.solutionRT ||
      !this.solutionDataRT ||
      this.numVars < 1
    ) {
      return;
    }

    const gl = this.gl;
    const p = this.particleCount;
    const flags = new Uint8Array(p * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.solutionRT.framebuffer);
    gl.readPixels(0, 0, p, 1, gl.RGBA, gl.UNSIGNED_BYTE, flags);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    const green: number[] = [];
    for (let i = 0; i < p; i++) {
      if (flags[i * 4]! > 127) green.push(i);
    }
    this.solutionParticles = green.length;
    if (green.length === 0) {
      this.solutions = [];
      return;
    }

    const rows = this.solutionRows;
    const data = new Uint8Array(p * rows * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.solutionDataRT.framebuffer);
    gl.readPixels(0, 0, p, rows, gl.RGBA, gl.UNSIGNED_BYTE, data);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    type Entry = SolutionInfo & { key: string };
    const unique = new Map<string, Entry>();
    for (const particle of green) {
      const assignment: boolean[] = [];
      for (let row = 0; row < rows && assignment.length < this.numVars; row++) {
        const base = (row * p + particle) * 4;
        for (let lane = 0; lane < 4 && assignment.length < this.numVars; lane++) {
          assignment.push(data[base + lane]! > 127);
        }
      }

      const key = assignment.map((value) => (value ? "1" : "0")).join("");
      const margin = flags[particle * 4 + 1]! / 255;
      const closeness = flags[particle * 4 + 2]! / 255;
      const entry = unique.get(key);
      if (entry) {
        entry.count++;
        entry.margin = Math.max(entry.margin, margin);
        entry.closeness = Math.max(entry.closeness, closeness);
      } else {
        unique.set(key, {
          key,
          assignment,
          count: 1,
          margin,
          closeness,
        });
      }
    }

    this.solutions = [...unique.values()]
      .sort((a, b) => b.count - a.count || a.key.localeCompare(b.key))
      .map(({ assignment, count, margin, closeness }) => ({
        assignment,
        count,
        margin,
        closeness,
      }));
  }

  private emitStats(fps: number): void {
    this.renderShape();
    this.shape = this.readShape();
    this.readSolutions();

    const views: ViewInfo[] =
      this.params.viewMode === "atlas"
        ? []
        : this.views.map((view, index) => {
            const top = view.basis.topVariables(2);
            return {
              index,
              uTop: top.u.map((value) => value + 1),
              vTop: top.v.map((value) => value + 1),
            };
          });

    const stats: GpuStats = {
      fps: Math.round(fps),
      backend: this.mode === "float32" ? "GPU · float32" : "GPU · packed16",
      physics: this.physicsLabel,
      particleCount: this.particleCount,
      numVars: this.numVars,
      clauseCount: this.clauseCount,
      views,
      solutions: this.solutions,
      solutionParticles: this.solutionParticles,
      shape: this.shape,
    };
    this.callbacks.onStats(stats);
  }

  private fail(error: unknown): void {
    if (this.failed) return;
    this.failed = true;
    if (this.raf) cancelAnimationFrame(this.raf);
    const message = error instanceof Error ? error.message : String(error);
    this.callbacks.onError(message);
  }

  private handleContextLost = (event: Event): void => {
    event.preventDefault();
    this.fail(new Error("WebGL context lost. Reload the page to restart the simulation."));
  };

  private disposeResources(): void {
    const gl = this.gl;
    this.webgpuGeneration++;
    this.webgpuPhysics?.dispose();
    this.webgpuPhysics = null;
    this.webgpuBusy = false;
    this.wasmForce = null;
    this.wasmPosition = null;

    if (this.programs) {
      for (const program of Object.values(this.programs)) {
        gl.deleteProgram(program.program);
      }
      this.programs = null;
    }
    this.shaders = null;
    this.config = null;

    if (this.clauseVarsTex) gl.deleteTexture(this.clauseVarsTex);
    if (this.clauseQTex) gl.deleteTexture(this.clauseQTex);
    if (this.anchorTex) gl.deleteTexture(this.anchorTex);
    if (this.basisTex) gl.deleteTexture(this.basisTex);
    this.clauseVarsTex = null;
    this.clauseQTex = null;
    this.anchorTex = null;
    this.basisTex = null;

    const targets = [
      this.posA,
      this.posB,
      this.velA,
      this.velB,
      this.displayRT,
      this.clauseDisplayRT,
      this.solutionRT,
      this.solutionDataRT,
      this.shapeRT,
    ];
    for (const target of targets) {
      if (target) deleteTarget(gl, target);
    }
    this.posA = null;
    this.posB = null;
    this.velA = null;
    this.velB = null;
    this.displayRT = null;
    this.clauseDisplayRT = null;
    this.solutionRT = null;
    this.solutionDataRT = null;
    this.shapeRT = null;
    this.initialData = null;
    this.basisData = new Float32Array(0);
    this.basisU = new Float32Array(0);
    this.basisV = new Float32Array(0);
    this.clauseVarsData = new Float32Array(0);
    this.clauseQData = new Float32Array(0);
    this.anchorData = new Float32Array(0);
  }
}
