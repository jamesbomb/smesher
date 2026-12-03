# Smesher

A native Rust desktop workspace for viewing and repairing large STL and OBJ meshes, and for editing **LAS/LAZ point clouds** with an oriented cutting plane. **Windows x64 is the primary target**; Apple Silicon uses the same workspace with Metal rendering and compute.

## Run

Windows: see [Windows setup](docs/WINDOWS.md). Build the portable app with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-windows.ps1
```

macOS (Apple Silicon):

```sh
# Kazhdan needs Xcode CLT + macOS SDK (scripts/build-macos.sh sets SDKROOT).
cargo run --release --bin smesher
# or create a local .app bundle (includes assets/Smesher.icns):
sh scripts/build-macos.sh
```

Use a release build for large files. Rust 1.94 or newer is recommended. Dependencies are pinned through `Cargo.lock`; CUDA is loaded at runtime on Windows (no toolkit link at compile time).

## The workflow

### Mesh repair

1. **Open** or drag in a binary/ASCII STL, OBJ or 3MF. Try **Explore a practice mesh** first. On macOS, choose the **Wavefront OBJ** filter if `.obj` files are hidden (the system otherwise treats `.obj` as Objective-C).
2. **Inspect** with orbit, pan, zoom, wireframe and a Z section view. Amber lines show open loops, including boundaries behind surfaces. Select an opening in the list to focus it, or click its edge.
3. **Plane cut** (yaw / pitch / **Offset** in model units + **Fine** nudge). The keep half is retained; cut faces are capped so a previously closed mesh stays watertight when topology allows.
4. **Preview selected caps** on remaining openings. Cyan surfaces show proposed flat caps. Concave planar loops are supported; crossed, degenerate, strongly non-planar and oversized loops are rejected with a reason.
5. **Apply repair**. The app reanalyzes the result. Undo/redo keeps two steps. Additional tools clean exact seams and make neighboring face winding consistent.
6. **Export / convert** to binary STL, OBJ or 3MF (any → any). The source and existing destination files are never overwritten. Only applied edits are exported; discard or apply a preview first. CLI: `smesher --convert in.obj out.stl`.

### Point cloud cut

1. **Open** or drag a `.las` / `.laz` file (or use **Explore a practice cloud**).
2. Orient the **cutting plane** (yaw / pitch / offset in model units + Fine). Teal marks the keep side, amber the remove side. Points on the plane are kept.
3. **Apply cut** to drop the amber side. Undo keeps two mask steps without cloning the full cloud.
4. **Export** kept points as LAS/LAZ, or **convert to mesh** as STL/OBJ/3MF. Algorithms (UI + CLI `--algo`): **kazhdan** (default, original C++ PoissonRecon), **poisson** (pure Rust), **bpa** (fast ball pivoting). Optional: `--depth`, `--radius`, `--threads`, `--voxel`, `--screening`, `--cg-iters`, `--cuda` (Windows preprocess only - not the Poisson solve). Vertex-only OBJ opens as a cloud. Example: `smesher --mesh-cloud in.las out.stl --algo bpa`.

**Build notes:** `kazhdan` (default feature) needs a C++17 toolchain (Xcode CLT / MSVC). Windows CUDA meshing preprocess needs the NVIDIA driver + CUDA toolkit (`cuda` feature).

See [docs/CLOUD.md](docs/CLOUD.md) for capability invariants.

## Performance and GPU work

- Rust throughout, native `egui` UI, direct `wgpu` rendering. No browser, JavaScript mesh copies or network service.
- STL is read in batches; ASCII STL and OBJ are streamed line by line. Binary STL parsing, rendering preparation and edge sorting use Rayon workers. STL vertices are welded by exact coordinate equality.
- All source triangles are retained. The renderer uploads bounded chunks of 262,144 triangles. Fast navigation temporarily samples triangles during orbit/pan/zoom, then restores full detail. This is a display optimization, never a mesh edit.
- **Windows + NVIDIA:** CUDA C kernel through `cudarc`/NVRTC measures triangle surface area and signed-volume contributions in batches of 65,536. CUDA is enabled by default in Windows builds.
- **Apple Silicon:** the same measurements run as WGSL compute on Metal. Windows can fall back to DirectX 12/Vulkan compute; parallel CPU is the final fallback. The inspector reports the backend actually used and fallback reasons.
- Boundary extraction, connectivity, triangulation and topology repair run on CPU workers. These are not advertised as CUDA algorithms. GPU batches are bounded; the mesh and topology remain in RAM.
- Task progress and cancellation are modeless. Cancellation is checked between import/compute/export batches and around edge sorts. A running parallel sort must finish before cancellation takes effect.

An 800 MB binary STL can contain about 16 million triangles. It needs substantially more RAM than its file size: compact mesh arrays, welding maps, edge records (48 bytes/triangle), GPU buffers (approximately 36 bytes/triangle plus navigation indices), and retained undo state. This is an in-memory application, **not an out-of-core engine**. Start with 16 GB RAM / 4 GB GPU memory; 32 GB RAM offers more room for difficult inputs and cleanup history. These are engineering starting points, not minimum-spec guarantees. See [validation](docs/VALIDATION.md) for measured results.

## Scope and limits

- Geometry only: materials, texture coordinates, colors, smoothing groups, OBJ object/group labels and imported normals are not preserved. Export normals are computed from triangle winding. Coordinates and model units are retained as 32-bit floats.
- Reports boundary edges, simple boundary loops, non-manifold edges, winding conflicts, zero-area faces and edge-connected parts. Non-manifold vertices and triangle self-intersections are **not** tested. “Edges closed” does not guarantee a printable solid.
- Flat capping supports simple loops of 3–4,096 vertices, with maximum plane deviation of 1% of the loop extent. A cap may cover an intentional opening; the preview is for that decision. Caps are not checked against intersections with other surfaces.
- Branched boundaries, intersecting shells, non-orientable surfaces, large sculptural gaps and remeshing are outside automatic repair coverage. There is no shrink-wrap/voxel reconstruction or arbitrary sculpting tool in this version.
- OBJ polygons support concave triangulation and negative indices. Polygons over 4,096 vertices and forward references are rejected. OBJ line continuations and free-form surfaces are not supported.
- Exact seam cleanup can join touching shells. It does not merge nearly coincident points with a tolerance.
- No session recovery yet. Export valuable work before closing. Undo holds at most two operations; cleanup can retain an additional full mesh and viewport allocation per history step.

## Developer tools

```sh
cargo test --locked --all-targets
cargo clippy --locked --all-targets -- -D warnings
cargo run --release -- --demo
cargo run --release -- --inspect model.stl --cpu
cargo run --release -- --repair input.stl output.stl --all
cargo run --release -- --gpu-self-test
cargo test --test mesh_workflow gpu_matches_cpu_for_multiple_batches -- --ignored
cargo run --release --example generate_benchmark -- 300 /tmp/mesh-300.stl
```

`--repair --all` explicitly caps every supported simple loop, reports skipped loops, and writes a new file. `--inspect` prints a JSON report. GPU tests require real hardware; hosted CI compiles both platforms and runs the CPU/geometry tests.

Architecture and interaction behavior: [ARCHITECTURE.md](docs/ARCHITECTURE.md), [INTERACTIONS.md](docs/INTERACTIONS.md). Native dependencies: [eframe](https://docs.rs/eframe/0.33.3/eframe/), [wgpu](https://docs.rs/wgpu/27.0.1/wgpu/), [cudarc](https://docs.rs/cudarc/0.19.10/cudarc/).

## License

Smesher is source-available under the [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0) - see [LICENSE](LICENSE). Noncommercial use, modification, and distribution are allowed; commercial use requires a separate license from the copyright holder. This is **not** an OSI-approved open-source license.
