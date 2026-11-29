# 3-SAT Particle Field

A toy N-dimensional particle simulation where the clauses of a 3-SAT problem
are repulsion objects. Particles are pushed out of the forbidden corner each
clause describes, repel each other, and are shown through a drifting 2-D slice
(or an optional atlas of Gray-coded projections) of the N-dimensional state. A
particle whose sign-rounded assignment satisfies every clause grows, glows
green, and freezes in place.

The UI is **Solid 2**, the shaders are authored in **RMSL**, and rendering uses
a WebGL 2 ping-pong fragment-shader pipeline. The physics equations are also
compiled to WASM and to a WebGPU compute graph.

## Run it

This project uses **pnpm** (a `pnpm-lock.yaml` and `pnpm-workspace.yaml` are
included). The `packageManager` field pins pnpm 11.

```bash
pnpm install
pnpm dev
```

Then open the printed local URL. Build a production bundle with:

```bash
pnpm build
```

## Deploy to GitHub Pages

`.github/workflows/gh-pages.yml` builds on every push to `main` and publishes
`dist` to the `gh-pages` branch with `peaceiris/actions-gh-pages`. You can also
run it manually from **Actions → Deploy to GitHub Pages → Run workflow**.

For the site to be served, set **Settings → Pages → Build and deployment →
Source** to **Deploy from a branch**, then choose the `gh-pages` branch and the
`/ (root)` folder. The site is available at
`https://<user>.github.io/3sat-sim/`; Vite uses `base: "./"`, so the same build
also works under a custom domain or a different repository path.

## Example problems

The problem dropdown includes several built-in instances, so you do not need to
find a CNF file:

- **Tiny** — 3 variables, 2 clauses
- **Unsat** — all eight clauses over 3 variables
- **Unsat 24×120** — a larger random unsatisfiable instance
- **Planted 8×16**, **Random 10×24**, **Planted 12×30**, **Planted 16×40**
- **Hard 24×102** — two satisfying assignments
- **Hard 28×119** — a single satisfying assignment
- **Hard 32×160** — a denser single-solution instance
- **Extreme 96×600** — a unique satisfying assignment at the simulator's
  variable and clause limits

The hard samples are near or above the 3-SAT satisfiability threshold, so the
particles usually need a while to find a green corner (and the 32-variable
problem is noticeably heavier on the GPU). The 96-variable instance is
deliberately beyond the easy regime: it is satisfiable, but the particle field
is very unlikely to find its isolated corner in a reasonable amount of time,
and it will run at a low frame rate because every particle row evaluates all
600 clauses.

You can also paste DIMACS CNF into the textarea, drop a `.cnf` file on it, or
use the **Upload .cnf** button. The header is optional; clauses may span lines.

## What is being simulated

For a clause such as `(x3 ∨ ¬x5 ∨ x7)`, the falsifying assignment is the corner
where every literal is false. In ±1 coordinates:

- a positive literal `x` is false at `-1`
- a negative literal `¬x` is false at `+1`

So the clause contributes a forbidden corner `q` on its three variables. The
other `N-3` variables are free: a clause forbids a 3-coordinate **subcube**, not
a single full assignment. The shader uses the nearest point in that subcube,
which reduces to the intuitive 3-D repulsion point when only three variables
exist.

For each particle `p`, the clause force is applied only on the clause's three
variables:

```
d_k = p[a_k] - q_k
r²  = d_0² + d_1² + d_2²
F[a_k] += k_c · d_k / (r² + ε_c²)²
```

This is the "inverted distance squared, squared" force with softening.

Particles also repel each other with a softened inverse-square force:

```
F_i += k_p · (p_i - p_j) / (|p_i - p_j|² + ε_p²)
```

A soft spherical wall at radius `R`, damping, force caps, and a fixed 1/120 s
substep keep the system bounded and stable.

## The Gray slice atlas

The simulation state is an `N`-component position per particle. A view is an
orthonormal pair `(u, v) ∈ R^N`:

```
screen x = p · u
screen y = p · v
residual = sqrt(|p|² - (p·u)² - (p·v)²)
```

The optional atlas is an **8 × 8 grid** of 64 different 2-D contrast projections
of the same simulation; **16 × 16** gives the full 256-tile version. This is
not Huffman coding — it is a **binary reflected Gray code**
(`g = i ^ (i >> 1)`). Each tile's index gives a Gray-code bit pattern; the bits
set a sign for each variable, and the tile's `u` direction is that signed
diagonal. The next tile flips exactly one bit, so adjacent tiles differ by one
signed variable. The tile labels at the top-left of each cell are those Gray
codes.

The atlas is a contact sheet of the N-dimensional state. A change of one sign
flips a variable's contribution, so the projection changes by one axis
reflection rather than jumping to an unrelated basis. The heat map is
continuous inside a tile, but it is not a single continuous field across tile
boundaries, because each tile is a different projection. The **Single slice**
layout is the continuous version and is the default; the atlas is for browsing
many projections at once. `Re-permute atlas` rotates which variables the Gray
bits address.

The **Single slice** layout uses one random orthonormal
pair, with a slow Givens drift through N-space and an independent in-plane
spin. The depth cue maps `residual` to brightness: particles near the slice
glow, particles in the hidden dimensions fade. Screen coordinates are
multiplied by `sqrt(N/2)`, so the cloud stays a useful size as `N` grows.

## Green solution particles

A separate solution pass evaluates every clause against each particle's
sign-rounded assignment. The literal truth is `-q · p`: a positive literal
(q = -1) is true when p > 0, and a negative literal (q = +1) is true when
p < 0. The pass takes the minimum clause margin and marks the particle as a
solution when every clause is satisfied with a small positive margin.

Those particles are frozen (their velocity is zeroed), drawn 1.8× larger, and
tinted green in every atlas tile and in the single-slice view. If the formula
is unsatisfiable, none glow.

The **Solutions** panel in the lower-left lists the distinct assignments found
so far. Each row shows the sign-rounded coordinates as boolean variable values
(`x3 = true`, `x7 = false`, …) and how many green particles share that corner.
The list is collapsed by default on phones and expands from the bottom of the
canvas. A small solution-data pass packs each particle's rounded assignment
into an RGBA8 texture; the CPU reads it back a few times per second, which is
cheap compared with reading the floating-point particle state.

## Hyper-sphere detection

A separate 1×1 reduction pass computes the mean particle position, the mean
distance of particles from that mean, and the RMS spread of those distances.
When the mean radius is non-trivial and the relative spread is below 0.2, a
**Hyper-sphere detected** label appears in the top-right of the stage. It is
meant for unsat instances, where the particle field often settles onto a shell
instead of a satisfying corner. The label also shows the measured radius and
relative spread.

## The heat map

The optional heat map is a full-screen fragment-shader pass over each slice. For
each pixel it lifts the screen coordinate back to the slice point `x·u + y·v`,
then evaluates the strongest clause potential at that point:

```
heat = max_j  1 / (Σ_{k=1..3} (x·u[a_k] + y·v[a_k] - q_k)² + ε²)
```

That is the actual clause repulsion field restricted to the current 2-D slice,
not a projection of a precomputed blob. The result is colour-mapped from dark
blue to hot orange and composited under the particles.

## Physics targets

The force and position equations can be compiled for three targets, selectable
under **Physics target**:

- **GLSL fragment** (default) — the velocity/force and position passes run as
  WebGL 2 fragment shaders, ping-ponging RGBA32F state textures.
- **WASM grid** — `compileWasmGrid` compiles the same fragment graphs to
  WebAssembly and evaluates them over the whole particle grid on the CPU. The
  resulting positions and velocities are uploaded to the WebGL renderer each
  frame.
- **WebGPU** — a compute graph built with RMSL `instancedArray` storage buffers
  and `invocationIndex()`, dispatched through `createWgslCompute`. The force
  root writes velocity and the integration root reads it back in the same
  invocation. The final state is copied to the host and uploaded to the WebGL
  renderer. This target requires `navigator.gpu`; the readback is intentional
  so the renderer can stay the same, but the physics itself is GPU-resident
  across multi-substep frames.

GLSL is the default target. Switching targets rebuilds the simulation and
resets the particle state, so compare them on the same problem and particle
count. WASM is usually much slower with exact all-pairs forces because every
neighbour lookup is a CPU texture fetch; turn on **Sampled neighbours** for a
fairer large-`P` test. WebGPU is disabled in the selector when the browser has
no WebGPU support, and any target that fails to initialise falls back to GLSL
and updates the selector.

## GPU pipeline

The scene is rendered with a small custom WebGL 2 harness; all shaders are
authored with RMSL and compiled with `compileGlsl`. This is deliberate: RMSL
1.17's scene renderer has RGBA8-only render targets and always owns the full
canvas, while this simulation needs float/packed state targets and many
sub-viewports for the atlas.

- **State:** ping-pong RGBA32F textures (`posA/posB`, `velA/velB`) when
  `EXT_color_buffer_float` is available.
- **Fallback:** RGBA8 textures with 16-bit fixed-point packing when float render
  targets are unavailable. No extensions are required for this path.
- **Passes:** velocity/force → position → per-view display projection → particle
  and clause-marker draws.
- **Clause data:** read-only float `DataTexture`s. Basis vectors and clause
  anchors are also read-only float textures.
- **Particles:** instanced quads sample a small `P × 1` display texture. The
  display texture stores normalized x, y, depth brightness, and speed.
- **Views:** one canvas. The atlas draws each tile with `gl.viewport` +
  `gl.scissor`; the single-slice layout uses the whole canvas. The simulation
  runs once per frame; only the projection and draw are repeated per tile.
- **Solutions:** one extra `P × 1` pass after integration marks particles whose
  rounded assignment satisfies the whole formula; the particle vertex shader
  uses that flag for size and green tint. A companion `P × ceil(N/4)` pass
  packs the boolean assignment into bytes for the Solutions panel.

### Quality

Exact particle-particle forces are `O(P²)`. For larger particle counts, enable
**Sampled neighbours**, which gives each particle a deterministic set of 24, 48,
or 96 interaction partners. The clause loop is cheap by comparison.

Approximate comfortable ranges:

- float32 + exact pairs: around 512–1024 particles, depending on `N` and GPU
- packed16 + exact pairs: roughly half that
- sampled neighbours: a few thousand particles
- hard limits: 128 variables, 600 clauses, 2048 particles

## Controls

- **Problem:** sample dropdown, textarea, upload/drop, Apply
- **Simulation:** particle count, physics target (GLSL / WASM / WebGPU), pause,
  reset, new/re-permute slices, clause force, particle force, damping, wall
  radius
- **Slice view:** layout (Gray atlas / single slice), atlas grid and tile
  codes, heat map on/off and intensity, clause markers, drift/spin (single
  slice), zoom, particle size, depth cue
- **Quality:** sampled neighbours and count, force packed16 fallback
- **Solutions:** expandable lower-left panel with boolean assignments and the
  number of green particles at each one
- **Mobile:** the canvas fills the screen and a floating **Controls** button
  opens the settings drawer; tap a tile to read its Gray code. The Solutions
  panel starts collapsed and expands upward above the safe-area inset.

The frame rate, state storage backend, and active physics target are shown in
the panel. `Force packed16 fallback` is useful for testing the portable path
even when float targets are available.

## Files

```
src/
  cnf.ts                   DIMACS parser, clause corners, sample problems
  slice.ts                 random 2-D slice, Givens drift, spin, projection
  atlas.ts                 Gray code and tile sign-vector projections
  gpu/gl.ts                WebGL helpers: programs, targets, textures
  gpu/shaders.ts           RMSL shader graphs for all passes
  gpu/gpu-sim.ts           ping-pong simulation, atlas views, stats
  gpu/physics-compute.ts   RMSL storage-buffer compute graph for WebGPU
  gpu/physics-webgpu.ts    WebGPU compute adapter and state readback
  gpu/types.ts             params and stats types
  components/SimulationView.tsx  canvas, atlas codes, single label, lifecycle
  components/ControlPanel.tsx    the control surface
  components/SolutionsPanel.tsx  expandable list of found assignments
  App.tsx                  app state, parsing, uploads
```

## Notes

This is a relaxation, not a SAT solver. The particles settle into regions that
are far from the forbidden corners; they are not rounded to a binary assignment
or checked for satisfiability.

The heat map uses the strongest clause potential at each pixel (a max, not a
sum), which keeps the forbidden regions readable instead of washing the whole
slice in orange.

The one-bit-at-a-time ordering is a binary reflected Gray code. Huffman coding
is a different prefix code used for compression.
