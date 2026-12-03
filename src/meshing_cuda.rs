//! Windows CUDA helpers for meshing preprocess (voxel assignment).
//! Does **not** run Kazhdan/Poisson on the GPU.

#![cfg(all(target_os = "windows", feature = "cuda"))]

use anyhow::{Context, Result, bail};
use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc::compile_ptx,
};
use nalgebra::Point3;

const VOXEL_CU: &str = r#"
extern "C" __global__ void voxel_keys(
    const double* xyz,
    int n,
    double inv_size,
    long long* out_keys
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double x = xyz[i * 3 + 0];
    double y = xyz[i * 3 + 1];
    double z = xyz[i * 3 + 2];
    long long ix = (long long)floor(x * inv_size);
    long long iy = (long long)floor(y * inv_size);
    long long iz = (long long)floor(z * inv_size);
    // Pack into 63 bits (21 per axis) — coarse but fine for merge keys.
    const long long B = 1LL << 21;
    const long long HALF = B / 2;
    ix = max(-HALF, min(HALF - 1, ix)) + HALF;
    iy = max(-HALF, min(HALF - 1, iy)) + HALF;
    iz = max(-HALF, min(HALF - 1, iz)) + HALF;
    out_keys[i] = (ix << 42) | (iy << 21) | iz;
}
"#;

/// Assign a packed voxel key per point on the GPU. Caller merges on CPU.
pub fn voxel_keys_cuda(points: &[Point3<f64>], voxel_size: f64) -> Result<Vec<i64>> {
    anyhow::ensure!(voxel_size > 0.0, "voxel size must be positive");
    anyhow::ensure!(
        unsafe { cudarc::driver::sys::is_culib_present() },
        "NVIDIA CUDA driver library was not found"
    );
    anyhow::ensure!(
        unsafe { cudarc::nvrtc::sys::is_culib_present() },
        "NVRTC was not found; add the CUDA toolkit bin directory to PATH"
    );
    let n = points.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let ctx = CudaContext::new(0).context("Cannot create CUDA context")?;
    let stream = ctx.default_stream();
    let ptx = compile_ptx(VOXEL_CU).context("Failed to compile voxel CUDA kernel")?;
    let module = ctx.load_module(ptx)?;
    let kernel = module.load_function("voxel_keys")?;

    let mut flat = Vec::with_capacity(n * 3);
    for p in points {
        flat.push(p.x);
        flat.push(p.y);
        flat.push(p.z);
    }
    let input = stream.clone_htod(&flat)?;
    let mut output = stream.alloc_zeros::<i64>(n)?;
    let n_u32 = n as u32;
    let inv = 1.0 / voxel_size;
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(&input)
            .arg(&n_u32)
            .arg(&inv)
            .arg(&mut output)
            .launch(LaunchConfig::for_num_elems(n_u32))?;
    }
    let keys = stream.clone_dtoh(&output)?;
    Ok(keys)
}

pub fn cuda_available() -> bool {
    unsafe {
        cudarc::driver::sys::is_culib_present() && cudarc::nvrtc::sys::is_culib_present()
    }
}

pub fn ensure_cuda() -> Result<()> {
    if cuda_available() {
        let _ = CudaContext::new(0).context("CUDA device 0 unavailable")?;
        Ok(())
    } else {
        bail!("CUDA requested but NVIDIA driver/NVRTC is not available on this Windows host.")
    }
}
