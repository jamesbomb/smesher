# Windows build and first run

Windows 10/11, 64-bit. An NVIDIA GPU is required for CUDA. The app can still render and operate on other supported GPUs through DirectX 12/Vulkan with CPU fallback for measurements.

## Run the supplied unsigned EXE

Extract `Smesher-Windows.zip` to a folder, then double-click `smesher.exe`. No installation or administrator privileges are required. The portable build is a single EXE: Windows 10/11 already provide the Universal CRT API sets it references. Rust and Visual Studio are only needed to build from source.

For the usual **Windows protected your PC** SmartScreen prompt, choose **More info → Run anyway**, when offered. This approves that launch without globally disabling SmartScreen.

Unsigned apps cannot guarantee execution on every Windows policy configuration. **Smart App Control**, Windows S mode, or organizational application-control policy may block unsigned applications without a per-app override. That is a Windows policy restriction, not a requirement implemented by Smesher. See [Microsoft's Smart App Control documentation](https://learn.microsoft.com/en-us/windows/apps/develop/smart-app-control/overview). The app does not change security settings or install a certificate.

## Build

1. Install [Rust](https://www.rust-lang.org/tools/install) with its default MSVC toolchain.
2. Install Visual Studio Build Tools with **Desktop development with C++** and a Windows SDK (required for the default **Kazhdan** / `poissonrecon` C++ binding).
3. In this project folder run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-windows.ps1
```

Optional switches: `-WithoutCuda`, `-WithoutKazhdan` (keeps the other default feature when possible).

The result is `dist/Smesher-Windows.zip`. Extract it and run `smesher.exe`. There is no server, account or browser dependency. The app is currently unsigned.

The project also includes a GitHub Actions workflow for Windows MSVC and macOS. It does not execute CUDA on hosted runners. From macOS with [llvm-mingw](https://github.com/mstorsjo/llvm-mingw) on `PATH` (or `LLVM_MINGW` set), `sh scripts/package-windows-cross.sh` produces a zip via `x86_64-pc-windows-gnullvm`. Cross-builds default to `--features cuda` without Kazhdan (set `MESHFIXER_FEATURES` to override). The MSVC script remains the primary on-Windows build for full Kazhdan + CUDA.

## Enable CUDA (metrics + meshing preprocess)

Install a current NVIDIA display driver and the [CUDA 12.x toolkit](https://developer.nvidia.com/cuda-toolkit-archive), including **NVRTC**. Make its `bin` directory available on `PATH` when launching Smesher. NVRTC compiles bundled kernels at runtime. CUDA device 0 is selected; multi-GPU scheduling is not implemented.

CUDA is used for:

- Triangle area / signed-volume **measurements** (inspector).
- Optional cloud→mesh **preprocess** (`--cuda` / UI checkbox): GPU voxel key assignment before merge. Normals and the Kazhdan/Poisson **solver stay on CPU**.

If CUDA cannot load, Smesher reports the reason under **Geometry & performance** and uses portable GPU compute or the CPU. Meshing falls back to CPU voxel merge. Rendering uses DirectX 12/Vulkan; the compute label should read **CUDA · GPU name** after importing a mesh if CUDA is active.

## CLI from PowerShell / cmd

Release `smesher.exe` is a **GUI-subsystem** app (no black console on double-click). Current builds attach a console automatically for `--mesh-cloud`, `--convert`, `--help`, and other CLI flags. If an older zip still looks like it “does nothing”, redirect output:

```powershell
$in  = "$env:USERPROFILE\Downloads\transfer-01a238ea\2025.07.14 Iceberg n. 2_cut.las"
$out = "$env:USERPROFILE\Downloads\transfer-01a238ea\2025.07.14 Iceberg n. 2_cut_poisson.stl"
$exe = ".\smesher.exe"   # folder where you extracted the zip

Start-Process -FilePath $exe -ArgumentList @(
  '--mesh-cloud', $in, $out, '--depth', '8'
) -Wait -NoNewWindow -RedirectStandardOutput mesh-out.txt -RedirectStandardError mesh-err.txt

Get-Content mesh-out.txt, mesh-err.txt
# Or watch Task Manager: smesher.exe using CPU = it is running (Poisson can take many minutes).
```

To validate on the actual NVIDIA PC:

```powershell
Start-Process .\smesher.exe -ArgumentList '--gpu-self-test' -Wait -NoNewWindow -RedirectStandardOutput gpu-check.json -RedirectStandardError gpu-error.txt
Get-Content gpu-check.json
```

Check that `backend` starts with `CUDA` and `passed` is `true`. A passing result with a different backend verifies fallback compute, not CUDA. For stricter source-level GPU validation:

```powershell
cargo test --release --test mesh_workflow gpu_matches_cpu_for_multiple_batches -- --ignored
```

To build without CUDA support, pass `-WithoutCuda` to `scripts/build-windows.ps1`. This does not disable GPU rendering or portable compute.

## Large-file first run

Use the release executable. Open the practice part, select its single opening, preview and apply the cap, then export a copy. Next try a real mesh and record the file size, triangle count, GPU, RAM, import time and any reported issue. Use **Fast navigation** while manipulating dense meshes. Keep the two-step undo history in mind when planning larger cleanup operations.

The app does not infer millimeters from STL/OBJ. All dimensions use the source's model units.
