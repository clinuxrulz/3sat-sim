import {
  For,
  Show,
  createEffect,
  createMemo,
  createSignal,
  onSettled,
} from "solid-js";
import { atlasCode } from "../atlas";
import type { Cnf } from "../cnf";
import { GpuSim } from "../gpu/gpu-sim";
import type {
  GpuStats,
  PhysicsBackend,
  SimParams,
  ViewInfo,
} from "../gpu/types";

type Props = {
  cnf: Cnf;
  particleCount: number;
  params: SimParams;
  paused: boolean;
  sliceEpoch: number;
  resetEpoch: number;
  onStats: (stats: GpuStats) => void;
  onError: (message: string) => void;
  onPhysicsBackend: (backend: PhysicsBackend) => void;
};

function variableList(values: number[] | undefined): string {
  if (!values || values.length === 0) return "…";
  return values.map((value) => `x${value}`).join(", ");
}

export default function SimulationView(props: Props) {
  let canvas: HTMLCanvasElement | undefined;
  let sim: GpuSim | undefined;
  let observer: ResizeObserver | undefined;

  const [viewInfo, setViewInfo] = createSignal<ViewInfo[]>([]);
  const [ready, setReady] = createSignal(false);
  const [readout, setReadout] = createSignal("");

  onSettled(() => {
    if (!canvas) return;

    try {
      sim = new GpuSim(canvas, props.cnf, props.particleCount, props.params, {
        onStats: (stats) => {
          setViewInfo(stats.views);
          props.onStats(stats);
        },
        onError: (message) => props.onError(message),
        onPhysicsBackend: (backend) => props.onPhysicsBackend(backend),
      });
      sim.setPaused(props.paused);
      setReady(true);
    } catch (error) {
      setReady(true);
      props.onError(error instanceof Error ? error.message : String(error));
    }

    observer = new ResizeObserver(() => sim?.resize());
    observer.observe(canvas);

    return () => {
      observer?.disconnect();
      sim?.dispose();
      sim = undefined;
    };
  });

  createEffect(
    () => props.cnf,
    (cnf) => {
      sim?.setProblem(cnf);
    },
    { defer: true },
  );

  createEffect(
    () => props.particleCount,
    (count) => {
      sim?.setParticleCount(count);
    },
    { defer: true },
  );

  createEffect(
    () => props.params,
    (params) => {
      sim?.setParams(params);
    },
    { defer: true },
  );

  createEffect(
    () => props.paused,
    (paused) => {
      sim?.setPaused(paused);
    },
    { defer: true },
  );

  createEffect(
    () => props.sliceEpoch,
    (epoch) => {
      if (epoch > 0) sim?.newSlices();
    },
    { defer: true },
  );

  createEffect(
    () => props.resetEpoch,
    (epoch) => {
      if (epoch > 0) sim?.reset();
    },
    { defer: true },
  );

  const codes = createMemo(() => {
    const grid = Math.max(2, Math.round(props.params.atlasSize));
    return Array.from({ length: grid * grid }, (_, index) =>
      atlasCode(index, grid),
    );
  });

  const singleInfo = () => viewInfo()[0];
  const atlas = () => props.params.viewMode === "atlas";

  const readTile = (event: PointerEvent) => {
    if (!atlas() || !canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left) / Math.max(1, rect.width);
    const y = (event.clientY - rect.top) / Math.max(1, rect.height);
    if (x < 0 || x >= 1 || y < 0 || y >= 1) return;
    const grid = Math.max(2, Math.round(props.params.atlasSize));
    const col = Math.min(grid - 1, Math.max(0, Math.floor(x * grid)));
    const row = Math.min(grid - 1, Math.max(0, Math.floor(y * grid)));
    const index = row * grid + col;
    setReadout(
      `tile ${String(index).padStart(3, "0")} · code ${atlasCode(index, grid)}`,
    );
  };

  return (
    <div class="quad">
      <canvas
        class="quad-canvas"
        ref={(element) => (canvas = element)}
        onPointerDown={readTile}
      />

      <Show when={atlas()}>
        <div
          class="atlas-grid"
          style={`--atlas:${props.params.atlasSize}`}
          aria-hidden="true"
        />
        <Show when={props.params.showAtlasCodes}>
          <div
            class="atlas-codes"
            style={`--atlas:${props.params.atlasSize}`}
            aria-hidden="true"
          >
            <For each={codes()}>{(code) => <span>{code}</span>}</For>
          </div>
        </Show>
      </Show>

      <Show when={!atlas()}>
        <div class="single-label">
          <b>SLICE</b>
          <span>
            u≈{variableList(singleInfo()?.uTop)} · v≈
            {variableList(singleInfo()?.vTop)}
          </span>
        </div>
      </Show>

      <Show when={atlas() && readout()}>
        <div class="atlas-readout">{readout()}</div>
      </Show>

      <div class="quad-foot">
        <Show
          when={atlas()}
          fallback={<span>one random N-dimensional slice</span>}
        >
          <span>Gray atlas · adjacent tiles flip one signed variable</span>
        </Show>
        <span class="quad-hint">
          heat = clause repulsion potential in each slice
        </span>
      </div>

      <div class={`quad-starting ${ready() ? "is-hidden" : ""}`}>
        compiling the particle field…
      </div>
    </div>
  );
}
