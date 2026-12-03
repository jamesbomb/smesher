# Architecture

```
Native egui workspace (main thread)
    ├── camera, selection, preview, undo, progress
    ├── wgpu paint callback → chunked full-resolution GPU mesh
    └── one worker at a time → transactional result channel
            ├── streamed STL / OBJ import
            ├── CUDA metrics → portable WGSL metrics → parallel CPU
            ├── sorted-edge topology + boundary tracing
            ├── conservative polygon triangulation / cleanup
            └── temporary-file export → no-clobber publication
```

- `mesh.rs`: validated indexed triangle mesh; f32 storage, f64 geometric predicates and bounding normalization. Unit-less coordinates retained.
- `io.rs`: bounded binary batches and line readers, exact STL welding, negative OBJ indices, concave polygon triangulation, staged exports.
- `topology.rs`: 16-byte sorted directed edge records, face connectivity, winding conflicts, boundary loops. Parallel sort, linear grouped-edge walk. This is edge-manifold analysis, not a full solid verifier.
- `repair.rs`: validated planar projection and ear clipping; cap winding reverses its incident boundary; exact seam welding and face cleanup.
- `compute/`: actual CUDA and WGSL kernels with bounded transfers, f64 accumulation on host, CPU fallback. Metrics alone do not modify geometry. A compute failure cannot discard the current document.
- `viewer.rs`: 3D pipeline with a depth buffer, analytic flat normals, barycentric wireframe, clipping plane, GPU chunks, sampled navigation indices. Normalized positions are display-only and do not replace source vertices.
- `app.rs`: one in-flight job; state changes occur only after a worker returns success. Main meshes, analyses and GPU scenes are shared through `Arc`; cap repairs retain only added faces and patch buffers. Two undo snapshots bound retained operations. Cleanup creates a new full mesh and scene.

## Memory and scaling

No complete source-file string or binary byte array is retained. The indexed mesh and exact-coordinate welding map are still memory-resident. Analysis creates three 16-byte edge records per triangle and a 4-byte face parent array, then frees them before retaining only the report and boundaries. Rendering uses 36 bytes per triangle in GPU position buffers and a smaller navigation index set. CPU staging for an upload is bounded by the 262,144-triangle chunk size.

Full-resolution triangles are stored on the GPU; the application does not implement GPU residency paging. Maximum individual allocation sizes are bounded, but total GPU memory can still be exceeded. A huge boundary list, OBJ n-gons, duplicate-heavy mesh or cleanup snapshots can materially change memory use. Allocation errors are handled where practical; OS-level out-of-memory termination is not recoverable. Real supplied files remain necessary for acceptance testing.

## Safety and numerical behavior

Imports reject non-finite coordinates and invalid indices. Binary STL recognition uses the declared count and exact byte length, including files whose binary header begins with `solid`. Trailing binary payloads are currently rejected. ASCII STL validates facet boundaries. Source indices are u32; oversized meshes are rejected.

Caps reject repeated vertices, crossed projected boundaries, degenerate results and substantial non-planarity. Triangulation does not prove that the patch is disjoint from the rest of the mesh. Winding conflicts, non-manifold edges and intersection diagnosis are separate concepts; UI copy intentionally avoids the broad claim “watertight”.

Output is buffered to a temporary file beside the requested destination, flushed and synced, then published without overwriting an existing file. Cancellation leaves no destination file. No geometry is uploaded over the network.

## Platforms

Windows builds enable runtime-loaded CUDA by default and use wgpu's DirectX 12/Vulkan graphics. Apple Silicon enables Metal graphics/compute and never links CUDA. The fallback stack remains useful when NVIDIA drivers, NVRTC, adapter features or GPU memory are unavailable. Backend labels identify actual measurement execution, not just compiled support.

## Point clouds (LAS/LAZ) and oriented plane cut

Product constraints: [CLOUD.md](CLOUD.md).

- `cloud.rs`: `PointCloud` (f64 origin + f32 offsets, optional RGB/intensity), `KeepMask`, display normalization. Geometry is not a `Mesh`.
- `cut.rs`: oriented `Plane`, CPU `classify` / `apply_mask` (rayon + `Task`). Points on the plane are kept. GPU only tints preview.
- `cloud_io.rs` / `io::load_point_cloud` / `save_point_cloud`: streamed LAS/LAZ via `las` (+ LAZ), staged no-clobber export of the kept subset.
- Workspace: `MeshDoc | CloudDoc`. Mesh repair tools stay mesh-only; plane cut stays cloud-only.
- Cloud undo: up to two `KeepMask` snapshots; point buffers remain shared `Arc`s. Preview does not push undo.
- Viewport: separate point pipeline (`points.wgsl`), chunked upload, navigation subsample, keep/remove colors from plane uniforms while previewing.
