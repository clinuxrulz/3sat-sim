import { For, Show, createMemo, createSignal } from "solid-js";
import type { SolutionInfo } from "../gpu/types";

type Props = {
  solutions: SolutionInfo[];
};

function dotLabel(count: number): string {
  return count === 1 ? "1 green dot" : `${count} green dots`;
}

export default function SolutionsPanel(props: Props) {
  // Keep the canvas clear on phones; desktop has room for the list by default.
  const [open, setOpen] = createSignal(
    typeof window === "undefined" ||
      window.matchMedia("(min-width: 901px)").matches,
  );

  const totals = createMemo(() => {
    let particles = 0;
    for (const solution of props.solutions) particles += solution.count;
    return { particles };
  });

  return (
    <aside class={`solutions-panel ${open() ? "is-open" : ""}`}>
      <button
        class="solutions-toggle"
        type="button"
        aria-expanded={open() ? "true" : "false"}
        aria-controls="solutions-body"
        onClick={() => setOpen((value) => !value)}
      >
        <span class="solutions-pulse" aria-hidden="true" />
        <span class="solutions-heading">Solutions</span>
        <span class="solutions-badge">{props.solutions.length}</span>
        <span class="solutions-chevron" aria-hidden="true">
          {open() ? "▾" : "▸"}
        </span>
      </button>

      <Show when={open()}>
        <div class="solutions-body" id="solutions-body">
          <Show
            when={props.solutions.length > 0}
            fallback={
              <p class="solutions-empty">
                No green dots yet. Satisfying assignments will appear here as
                particles settle on them.
              </p>
            }
          >
            <p class="solutions-summary">
              {props.solutions.length} distinct{" "}
              {props.solutions.length === 1 ? "assignment" : "assignments"} ·{" "}
              {dotLabel(totals().particles)}
            </p>

            <ol class="solution-list">
              <For each={props.solutions}>
                {(solution, index) => (
                  <li class="solution-item">
                    <div class="solution-meta">
                      <span class="solution-rank">#{index() + 1}</span>
                      <span class="solution-count">
                        {dotLabel(solution.count)}
                      </span>
                    </div>
                    <div class="solution-literals">
                      <For each={solution.assignment}>
                        {(value, variable) => (
                          <span
                            class={`solution-literal ${value ? "" : "is-false"}`}
                            title={`x${variable() + 1} = ${value}`}
                          >
                            <span class="literal-var">x{variable() + 1}</span>
                            <span class="literal-eq">=</span>
                            <span class="literal-value">
                              {value ? "true" : "false"}
                            </span>
                          </span>
                        )}
                      </For>
                    </div>
                  </li>
                )}
              </For>
            </ol>
          </Show>
        </div>
      </Show>
    </aside>
  );
}
