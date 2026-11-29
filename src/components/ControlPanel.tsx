import { For, Show } from "solid-js";
import {
  SAMPLE_PROBLEMS,
  type Cnf,
} from "../cnf";
import type { GpuStats, SimParams } from "../gpu/types";

type Props = {
  menuOpen: boolean;
  source: string;
  selectedSample: string;
  onSource: (text: string) => void;
  onSample: (id: string) => void;
  onApply: () => void;
  onFile: (file: File) => void;
  error: string | null;
  warnings: string[];
  cnf: Cnf;
  stats: GpuStats | null;
  particleCount: number;
  onParticleCount: (count: number) => void;
  params: SimParams;
  onParam: <K extends keyof SimParams>(key: K, value: SimParams[K]) => void;
  paused: boolean;
  onTogglePause: () => void;
  onReset: () => void;
  onNewSlices: () => void;
  webgpuAvailable: boolean;
};

function Range(props: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  digits?: number;
  onInput: (value: number) => void;
}) {
  return (
    <label class="range">
      <span class="range-label">{props.label}</span>
      <input
        type="range"
        min={props.min}
        max={props.max}
        step={props.step}
        value={props.value}
        onInput={(event) => props.onInput(Number(event.currentTarget.value))}
      />
      <output>{props.value.toFixed(props.digits ?? 2)}</output>
    </label>
  );
}

function Toggle(props: {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label class="toggle">
      <input
        type="checkbox"
        checked={props.checked}
        onChange={(event) => props.onChange(event.currentTarget.checked)}
      />
      <span>{props.label}</span>
    </label>
  );
}

export default function ControlPanel(props: Props) {
  let fileInput: HTMLInputElement | undefined;

  const pickFile = () => fileInput?.click();

  const acceptFile = (file: File | undefined) => {
    if (file) props.onFile(file);
  };

  return (
    <aside
      class={`panel ${props.menuOpen ? "is-open" : ""}`}
      id="controls"
    >
      <header class="brand">
        <div class="brand-mark">3</div>
        <div>
          <h1>3-SAT Particle Field</h1>
          <p>clauses push particles out of forbidden corners</p>
        </div>
      </header>

      <section class="section">
        <div class="section-head">
          <h2>Problem</h2>
          <span class="badge">
            {props.cnf.numVars}v · {props.cnf.clauses.length}c
          </span>
        </div>

        <select
          class="select"
          value={props.selectedSample}
          onChange={(event) => props.onSample(event.currentTarget.value)}
        >
          <For each={SAMPLE_PROBLEMS}>
            {(sample) => <option value={sample.id}>{sample.name}</option>}
          </For>
          <option value="custom">Custom / uploaded</option>
        </select>

        <div
          class="problem-box"
          onDragOver={(event) => event.preventDefault()}
          onDrop={(event) => {
            event.preventDefault();
            acceptFile(event.dataTransfer?.files[0]);
          }}
        >
          <textarea
            class="source"
            spellcheck={false}
            value={props.source}
            onInput={(event) => props.onSource(event.currentTarget.value)}
          />
          <div class="problem-actions">
            <button class="button ghost" onClick={pickFile}>
              Upload .cnf
            </button>
            <button class="button" onClick={props.onApply}>
              Apply problem
            </button>
          </div>
          <input
            class="hidden-input"
            type="file"
            accept=".cnf,.txt,text/plain"
            ref={(element) => (fileInput = element)}
            onChange={(event) => {
              acceptFile(event.currentTarget.files?.[0]);
              event.currentTarget.value = "";
            }}
          />
        </div>

        {props.error ? (
          <div class="message error">{props.error}</div>
        ) : (
          <div class="message ok">
            {props.cnf.name} · {props.cnf.numVars} variables ·{" "}
            {props.cnf.clauses.length} clauses
          </div>
        )}

        <For each={props.warnings.slice(0, 3)}>
          {(warning) => <div class="message warn">{warning}</div>}
        </For>
      </section>

      <section class="section">
        <div class="section-head">
          <h2>Simulation</h2>
          <span class="badge">
            {props.stats?.physics ?? "starting physics…"}
          </span>
        </div>

        <Range
          label="Particles"
          value={props.particleCount}
          min={32}
          max={2048}
          step={32}
          digits={0}
          onInput={props.onParticleCount}
        />

        <label class="select-row">
          <span>Physics target</span>
          <select
            class="select compact"
            value={props.params.physicsBackend}
            onChange={(event) =>
              props.onParam(
                "physicsBackend",
                event.currentTarget.value as SimParams["physicsBackend"],
              )
            }
          >
            <option value="glsl">GLSL fragment</option>
            <option value="wasm">WASM grid</option>
            <option value="webgpu" disabled={!props.webgpuAvailable}>
              {props.webgpuAvailable
                ? "WebGPU (experimental)"
                : "WebGPU (unavailable)"}
            </option>
          </select>
        </label>

        <p class="fineprint">
          All three implement the same force and position equations. WebGPU
          uses a storage-buffer compute graph. Changing the target rebuilds and
          resets the particle state. GLSL is the default; compare FPS with WASM
          on the same problem and particle count.
        </p>

        <p class="fineprint solution-hint">
          A particle whose sign-rounded assignment satisfies every clause and
          sits near a ±1 corner grows, glows green, and freezes. Found
          assignments are listed as booleans in the Solutions panel.
        </p>

        <div class="row">
          <button class="button" onClick={props.onTogglePause}>
            {props.paused ? "Resume" : "Pause"}
          </button>
          <button class="button ghost" onClick={props.onReset}>
            Reset particles
          </button>
          <button class="button ghost" onClick={props.onNewSlices}>
            {props.params.viewMode === "atlas" ? "Re-permute atlas" : "New slice"}
          </button>
        </div>

        <Range
          label="Clause force"
          value={props.params.clauseStrength}
          min={0}
          max={8}
          step={0.05}
          onInput={(value) => props.onParam("clauseStrength", value)}
        />
        <Range
          label="Particle force"
          value={props.params.particleStrength}
          min={0}
          max={0.8}
          step={0.005}
          onInput={(value) => props.onParam("particleStrength", value)}
        />
        <Range
          label="Damping"
          value={props.params.damping}
          min={0}
          max={4}
          step={0.05}
          onInput={(value) => props.onParam("damping", value)}
        />
        <Range
          label="Wall radius"
          value={props.params.wallRadius}
          min={1}
          max={4}
          step={0.05}
          onInput={(value) => props.onParam("wallRadius", value)}
        />
      </section>

      <section class="section">
        <div class="section-head">
          <h2>Slice view</h2>
          <span class="badge">{props.stats?.fps ?? "–"} fps</span>
        </div>

        <label class="select-row">
          <span>Layout</span>
          <select
            class="select compact"
            value={props.params.viewMode}
            onChange={(event) =>
              props.onParam(
                "viewMode",
                event.currentTarget.value as SimParams["viewMode"],
              )
            }
          >
            <option value="atlas">Gray atlas</option>
            <option value="single">Single slice</option>
          </select>
        </label>

        <Show when={props.params.viewMode === "atlas"}>
          <label class="select-row">
            <span>Atlas grid</span>
            <select
              class="select compact"
              value={String(props.params.atlasSize)}
              onChange={(event) =>
                props.onParam("atlasSize", Number(event.currentTarget.value))
              }
            >
              <option value="8">8 × 8</option>
              <option value="16">16 × 16</option>
            </select>
          </label>
          <div class="codes-toggle">
            <Toggle
              label="Tile codes"
              checked={props.params.showAtlasCodes}
              onChange={(value) => props.onParam("showAtlasCodes", value)}
            />
          </div>
          <p class="fineprint">
            Each tile is a 2-D contrast projection. The tile label is its
            binary reflected Gray code; adjacent tiles flip one signed
            variable. 16 × 16 is 256 slices and is heavier than 8 × 8;
            Re-permute shifts which variables the Gray bits address. On a
            phone, tap a tile to read its code.
          </p>
        </Show>

        <Toggle
          label="Clause heat map"
          checked={props.params.showHeat}
          onChange={(value) => props.onParam("showHeat", value)}
        />
        <Range
          label="Heat intensity"
          value={props.params.heatGain}
          min={0}
          max={1}
          step={0.01}
          onInput={(value) => props.onParam("heatGain", value)}
        />
        <Range
          label="Heat opacity"
          value={props.params.heatOpacity}
          min={0}
          max={1}
          step={0.01}
          onInput={(value) => props.onParam("heatOpacity", value)}
        />

        <Toggle
          label="Clause markers"
          checked={props.params.showClauses}
          onChange={(value) => props.onParam("showClauses", value)}
        />

        <Show when={props.params.viewMode === "single"}>
          <Range
            label="Drift through N-space"
            value={props.params.driftSpeed}
            min={0}
            max={0.25}
            step={0.005}
            onInput={(value) => props.onParam("driftSpeed", value)}
          />
          <Range
            label="Spin"
            value={props.params.spinSpeed}
            min={0}
            max={0.25}
            step={0.005}
            onInput={(value) => props.onParam("spinSpeed", value)}
          />
        </Show>
        <Range
          label="Zoom"
          value={props.params.zoom}
          min={0.4}
          max={2.2}
          step={0.05}
          onInput={(value) => props.onParam("zoom", value)}
        />
        <Range
          label="Particle size"
          value={props.params.pointSize}
          min={2}
          max={12}
          step={0.5}
          digits={1}
          onInput={(value) => props.onParam("pointSize", value)}
        />
        <Range
          label="Depth cue"
          value={props.params.depthFalloff}
          min={0}
          max={2}
          step={0.05}
          onInput={(value) => props.onParam("depthFalloff", value)}
        />
      </section>

      <section class="section">
        <div class="section-head">
          <h2>Quality</h2>
          <span class="badge">
            {props.stats?.backend ?? "GPU"} · {props.particleCount}p
          </span>
        </div>

        <Toggle
          label="Sampled neighbours (faster, approximate)"
          checked={props.params.sampled}
          onChange={(value) => props.onParam("sampled", value)}
        />

        <label class="select-row">
          <span>Neighbour samples</span>
          <select
            class="select compact"
            value={String(props.params.neighborCount)}
            onChange={(event) =>
              props.onParam("neighborCount", Number(event.currentTarget.value))
            }
          >
            <option value="24">24</option>
            <option value="48">48</option>
            <option value="96">96</option>
          </select>
        </label>

        <Toggle
          label="Force packed16 fallback"
          checked={props.params.forcePacked}
          onChange={(value) => props.onParam("forcePacked", value)}
        />

        <p class="fineprint">
          Exact pairs are O(P²). Above a few hundred particles, sampled
          neighbours keep the frame budget sane. Packed16 renders the same
          state through RGBA8 when float render targets are unavailable.
        </p>
      </section>

      <footer class="panel-footer">
        <p>
          Brightness is depth: particles near the slice glow, particles in the
          hidden dimensions fade. The heat map is the clause potential in the
          current 2D slice.
        </p>
      </footer>
    </aside>
  );
}
