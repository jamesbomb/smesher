# Capability: point clouds, meshes, and plane cut

## CAPABILITY

An operator can open LAS/LAZ point clouds or STL/OBJ/3MF meshes in Smesher, orient a cutting plane (yaw / pitch / offset in model units with a Fine nudge), preview the plane, apply the cut, undo up to two steps, and export without overwriting the source.

- **Clouds:** keep vs remove sides are highlighted (teal / amber); Apply updates a keep-mask.
- **Meshes:** Apply clips triangles against the plane and caps new cut loops with flat triangulation. If the input was already closed (no open / non-manifold edges), the result is expected to stay **watertight**.

## CONSTRAINTS

- Plane cut applies to **point-cloud and mesh** documents.
- Supported cloud I/O: **LAS and LAZ** for points; **vertex-only OBJ** (no `f` faces) opens as a cloud. Export may write STL/OBJ/3MF via selectable surface recon: **Kazhdan** (default quality, C++ PoissonRecon), **Rust Poisson**, or **BPA** (speed), with optional `--depth` / threads / voxel merge / screening / CG iters; Windows **CUDA** may accelerate voxel preprocess only (not the Poisson solve).
- Offset is in **model units** (± bbox radius) plus an optional **Fine** delta (±2% of radius).
- One interactive plane at a time; repeated Apply produces sequential cuts.
- Cloud: points exactly on the plane are **kept**.
- Mesh: watertight guarantee only when the pre-cut analysis reported closed edges; open inputs only close new cut loops (pre-existing openings remain).
- Source file is never overwritten; export uses temporary staging + no-clobber publish.
- Coordinates: absolute survey values preserved on cloud export; viewport uses local rebase for precision. Mesh cut uses mesh model coordinates.
- Undo for clouds stores **keep-masks** (and GPU scene rebuilds). Undo for meshes stores document snapshots. Depth capped at two steps.
- One background worker at a time; Apply is transactional (failure leaves the previous document).
- Preview while adjusting the plane does not mutate geometry / keep-mask.

## IMPLEMENTATION CONTRACT

- Actors: desktop operator; no network service.
- Surfaces: native egui workspace; drag-drop / open dialog; inspector plane controls; export dialog.
- States: empty → Doc loaded → plane preview → Applied (dirty) → Exported (clean); undo/redo between applied states.
- Data: immutable `Arc<PointCloud>` or `Arc<Mesh>` after load; `cut::Plane` in model space; mesh clip in `mesh_cut`.

## NON-GOALS

- E57/PLY, multi-plane CSG in one Apply, per-point paint editing, code signing, GPU Poisson solve (CUDA accelerates preprocess only on Windows), GPU mesh boolean.

## OPEN QUESTIONS

- None blocking this capability.

## HANDOFF

Modules: `cloud`, `cut`, `mesh_cut`, `cloud_io`, `repair` (cap triangulation), UI in `app`.
