---
name: meshfixer-surface-recon
description: >-
  Surface reconstruction from point clouds in Smesher: algorithm choice
  (Kazhdan / Rust Poisson / BPA), optional efficiency knobs, empirical runtime
  estimates, and mandatory Chain of Verification before publishing numbers or
  CUDA claims. Use when meshing clouds, tuning --algo/--depth/--threads/--voxel/--cuda,
  or advising on reconstruction quality vs speed.
---

# Smesher surface reconstruction

## When to use

- Cloud → mesh (STL/OBJ/3MF), CLI `--mesh-cloud` / `--convert`, or UI SURFACE MESH panel.
- Choosing or explaining `kazhdan` | `poisson` | `bpa`.
- Publishing runtime / triangle estimates or CUDA advice.

## Algorithm guide

| Algo | Role | Notes |
|------|------|--------|
| `kazhdan` | Default quality | Original Screened Poisson (C++). Needs C++ toolchain. CPU solver. |
| `poisson` | Pure-Rust fallback | Vendored `poisson_reconstruction`. Good when Kazhdan build unavailable. |
| `bpa` | Speed | Ball pivoting; needs radius (or Auto from kNN density). Can leave holes. |

Never recommend 2.5D XY Delaunay for general 3D objects (produces strip artifacts).

## Efficiency knobs (all optional)

- `--depth` / UI depth (4–12): Poisson/Kazhdan detail; −1 ≈ ÷3 time.
- `--radius` / Auto: BPA only.
- `--threads`: Rayon pool size (default = logical CPUs). Does **not** parallelize Kazhdan layers linearly.
- `--voxel S`: merge near-duplicates before solve (reduces N).
- `--screening`, `--cg-iters`: advanced; map carefully per backend.
- `--cuda` (**Windows + `cuda` feature**): accelerates **preprocess** (voxel / helpers), **not** the Kazhdan Poisson solve. Never claim “Poisson on GPU”.

## Estimates

1. Call / mirror `meshing::estimate_mesh_job(points, &MeshParams)` — do not invent seconds.
2. Calibration anchors (Dec 2026 micro-bench + prior large-cloud notes):
   - **Micro ~40k pts @ depth 5:** BPA ~0.7s · Kazhdan ~0.4s · Rust Poisson ~27s.
   - Rust Poisson large-cloud: ~4.26M @ depth 5 often **7–25 min** total (~150 s/M center in `estimate_mesh_job`).
   - Scale depth with ~3.2× per +1 from depth 5 for Poisson/Kazhdan.
   - Kazhdan estimator uses ~0.25× the Rust Poisson center (wide high band remains).
   - BPA estimator ~20 s/M center.
   - `--cuda` only shaves preprocess (~0.92×); never treat as Poisson-GPU.
3. Prefer micro-bench at 100k / 500k before full multi-million runs.

## Mandatory Chain of Verification

Before stating estimates, recommending depth/threads/CUDA, or claiming performance:

1. Answer the user question.
2. Write 3–5 verification questions that would catch wrong assumptions (e.g. “Does CUDA run the Poisson solver?”, “Is default algo kazhdan when feature is off?”, “Does % progress linear with time?”).
3. Answer each independently.
4. Revise the recommendation; state what changed.

Also follow the `chain-of-verification` skill.

## Cloud classification

- Aerial / DSM-like (dominant up axis): positive-Z normal bias OK; Kazhdan or BPA.
- Closed object / scan: prefer Kazhdan; check normal orientation.
- Need fast preview: BPA or lower depth + voxel, not depth 9+ on millions of points.
