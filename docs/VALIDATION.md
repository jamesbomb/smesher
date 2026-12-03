# Validation record

Test machine: Apple M5, 24 GiB unified memory, macOS. Rust 1.94.1, release profile. Synthetic benchmarks are not guarantees for real scan data.

## Geometry and integration

- 13 CPU/geometry tests pass: closed-cube cap orientation and expected volume, concave triangulation, unsafe-cap rejection, STL/OBJ round-trips, negative OBJ indices, ASCII STL, binary `solid` headers, malformed input, cancellation/no-clobber export, duplicate/degenerate cleanup, winding repair, connectivity and practice-part closure.
- Metal self-test passes on Apple M5. Relative area error against the f64 CPU reference: `4.15e-8`; relative signed-volume error: `1.57e-8`.
- A separate real-GPU test across multiple 65,536-triangle batches passes against the CPU reference.
- Native UI manually exercised: practice import, 3D rendering, boundary selection, cyan cap preview, Apply, closed-edge status, keyboard Undo and Redo. Preview/export gating behaves as intended.
- Export into a macOS protected Downloads directory was denied by the current environment; the document remained intact and displayed the OS error. Temporary-directory exports and STL/OBJ round-trip tests pass.

## Large binary STL tests

Generated tiled cubes with one missing cell, using `examples/generate_benchmark.rs`. Data was freshly generated and may have remained in the OS file cache. Measurements below are **CLI CPU import + topology + metrics**, excluding the viewport and GPU upload.

| File size | Triangles | Unique vertices | Import | Topology | Total | Peak resident process memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 300.76 MB | 6,015,166 | 3,007,586 | 0.266 s | 0.170 s | 0.444 s | 593 MB |
| 800.41 MB | 16,008,298 | 8,004,152 | 0.911 s | 0.481 s | 1.412 s | 1,632 MB |

Both reports find one component, one four-edge opening, no non-manifold edges, no winding conflicts and no zero-area faces. The 800 MB repair adds two triangles, reanalyzes with zero open edges and writes an 800,415,084-byte STL copy.

Reproduce with:

```sh
cargo run --release --example generate_benchmark -- 800 /tmp/smesher-test.stl
/usr/bin/time -l target/release/smesher --inspect /tmp/smesher-test.stl --cpu
target/release/smesher --repair /tmp/smesher-test.stl /tmp/smesher-repaired.stl --all --cpu
```

## Pending target-hardware acceptance

The user's real 300–800 MB STL/OBJ files have not been supplied. Windows/NVIDIA runtime validation, CUDA numerical/performance validation, GPU-memory behavior on the user's card, difficult scan topology, large OBJ throughput, sustained frame rates and installer/signing behavior need testing on the target machine. Windows compilation and physical macOS execution are distinct checks; neither substitutes for testing CUDA on NVIDIA hardware.
