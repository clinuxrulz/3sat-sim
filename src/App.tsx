import { createSignal, Show } from "solid-js";
import ControlPanel from "./components/ControlPanel";
import SimulationView from "./components/SimulationView";
import SolutionsPanel from "./components/SolutionsPanel";
import {
  DEFAULT_SAMPLE,
  SAMPLE_PROBLEMS,
  parseCnf,
  type Cnf,
} from "./cnf";
import {
  DEFAULT_PARAMS,
  type GpuStats,
  type SimParams,
} from "./gpu/types";
import { LIMITS } from "./limits";

const initial = parseCnf(DEFAULT_SAMPLE.text, DEFAULT_SAMPLE.name);
const initialCnf: Cnf = initial.ok
  ? initial.cnf
  : { numVars: 3, clauses: [], name: "empty" };

export default function App() {
  const [source, setSource] = createSignal(DEFAULT_SAMPLE.text);
  const [selectedSample, setSelectedSample] = createSignal(DEFAULT_SAMPLE.id);
  const [cnf, setCnf] = createSignal<Cnf>(initialCnf);
  const [parseError, setParseError] = createSignal<string | null>(null);
  const [warnings, setWarnings] = createSignal<string[]>([]);
  const [particleCount, setParticleCount] = createSignal(512);
  const [committedParticleCount, setCommittedParticleCount] = createSignal(512);
  const [params, setParams] = createSignal<SimParams>({ ...DEFAULT_PARAMS });
  const [paused, setPaused] = createSignal(false);
  const [stats, setStats] = createSignal<GpuStats | null>(null);
  const [gpuError, setGpuError] = createSignal<string | null>(null);
  const [sliceEpoch, setSliceEpoch] = createSignal(0);
  const [resetEpoch, setResetEpoch] = createSignal(0);
  const [menuOpen, setMenuOpen] = createSignal(false);

  const applyText = (text: string, name: string): boolean => {
    const result = parseCnf(text, name);
    if (!result.ok) {
      setParseError(result.error);
      setWarnings([]);
      return false;
    }
    if (result.cnf.numVars > LIMITS.maxVars) {
      setParseError(
        `This toy supports up to ${LIMITS.maxVars} variables; this problem has ${result.cnf.numVars}.`,
      );
      setWarnings(result.warnings);
      return false;
    }
    if (result.cnf.clauses.length > LIMITS.maxClauses) {
      setParseError(
        `This toy supports up to ${LIMITS.maxClauses} clauses; this problem has ${result.cnf.clauses.length}.`,
      );
      setWarnings(result.warnings);
      return false;
    }
    setParseError(null);
    setWarnings(result.warnings);
    setCnf(result.cnf);
    setGpuError(null);
    return true;
  };

  const applyDraft = () => {
    applyText(
      source(),
      selectedSample() === "custom" ? "custom" : cnf().name,
    );
  };

  const handleFile = (file: File) => {
    void file
      .text()
      .then((text) => {
        setSource(text);
        setSelectedSample("custom");
        applyText(text, file.name);
      })
      .catch((error: unknown) => {
        setParseError(error instanceof Error ? error.message : String(error));
      });
  };

  const handleSample = (id: string) => {
    if (id === "custom") {
      setSelectedSample("custom");
      return;
    }
    const sample = SAMPLE_PROBLEMS.find((item) => item.id === id);
    if (!sample) return;
    setSelectedSample(id);
    setSource(sample.text);
    applyText(sample.text, sample.name);
  };

  const handleSource = (text: string) => {
    setSource(text);
    setSelectedSample("custom");
  };

  const updateParam = <K extends keyof SimParams>(key: K, value: SimParams[K]) => {
    setParams((current) => ({ ...current, [key]: value }));
  };

  let particleCommit: ReturnType<typeof setTimeout> | undefined;

  const handleParticleCount = (count: number) => {
    setParticleCount(count);
    setGpuError(null);
    if (particleCommit !== undefined) clearTimeout(particleCommit);
    // The particle count changes the shader's compile-time loop bound, so
    // rebuild once after the slider settles rather than on every tick.
    particleCommit = setTimeout(() => {
      setCommittedParticleCount(count);
      particleCommit = undefined;
    }, 220);
  };

  return (
    <div class={`app ${menuOpen() ? "menu-open" : ""}`}>
      <ControlPanel
        menuOpen={menuOpen()}
        source={source()}
        selectedSample={selectedSample()}
        onSource={handleSource}
        onSample={handleSample}
        onApply={applyDraft}
        onFile={handleFile}
        error={parseError()}
        warnings={warnings()}
        cnf={cnf()}
        stats={stats()}
        particleCount={particleCount()}
        onParticleCount={handleParticleCount}
        params={params()}
        onParam={updateParam}
        paused={paused()}
        onTogglePause={() => setPaused((value) => !value)}
        onReset={() => setResetEpoch((value) => value + 1)}
        onNewSlices={() => setSliceEpoch((value) => value + 1)}
        webgpuAvailable={
          typeof navigator !== "undefined" && "gpu" in navigator
        }
      />

      <main class="stage">
        <SimulationView
          cnf={cnf()}
          particleCount={committedParticleCount()}
          params={params()}
          paused={paused()}
          sliceEpoch={sliceEpoch()}
          resetEpoch={resetEpoch()}
          onStats={setStats}
          onError={setGpuError}
          onPhysicsBackend={(backend) =>
            setParams((current) =>
              current.physicsBackend === backend
                ? current
                : { ...current, physicsBackend: backend },
            )
          }
        />

        <SolutionsPanel solutions={stats()?.solutions ?? []} />

        <Show when={stats()?.shape}>
          {(shape) => (
            <Show when={shape().sphere}>
              <div class="shape-label">
                <span class="shape-dot" aria-hidden="true" />
                <span>Hyper-sphere detected</span>
                <span class="shape-meta">
                  r {shape().radius.toFixed(2)} · spread{" "}
                  {(shape().relativeSpread * 100).toFixed(0)}%
                </span>
              </div>
            </Show>
          )}
        </Show>

        <div
          class="menu-backdrop"
          aria-hidden="true"
          onClick={() => setMenuOpen(false)}
        />

        <button
          class="menu-button"
          type="button"
          aria-controls="controls"
          aria-expanded={menuOpen() ? "true" : "false"}
          onClick={() => setMenuOpen((open) => !open)}
        >
          <span class="menu-icon" aria-hidden="true">
            {menuOpen() ? "✕" : "☰"}
          </span>
          <span>{menuOpen() ? "Close" : "Controls"}</span>
        </button>

        <Show when={gpuError()}>
          <div class="stage-error">
            <b>GPU problem</b>
            <span>{gpuError()}</span>
          </div>
        </Show>
      </main>
    </div>
  );
}
