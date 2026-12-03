use super::*;
use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc::compile_ptx,
};

pub fn measure(mesh: &Mesh, added: &[Face], task: &Task) -> Result<Metrics> {
    // Probe the same driver/NVRTC libraries cudarc uses before its lazy loader.
    // Loading the installed CUDA libraries executes their normal initialization.
    anyhow::ensure!(
        unsafe { cudarc::driver::sys::is_culib_present() },
        "NVIDIA CUDA driver library was not found"
    );
    anyhow::ensure!(
        unsafe { cudarc::nvrtc::sys::is_culib_present() },
        "NVRTC was not found; add the CUDA toolkit bin directory to PATH"
    );
    let ctx = CudaContext::new(0)?;
    let name = ctx.name()?;
    let stream = ctx.default_stream();
    let ptx = compile_ptx(include_str!("../shaders/metrics.cu"))?;
    let module = ctx.load_module(ptx)?;
    let kernel = module.load_function("triangle_metrics")?;
    let total = mesh.faces.len() + added.len();
    let mut area = 0.0;
    let mut volume = 0.0;
    for start in (0..total).step_by(BATCH) {
        task.set(
            format!("Measuring triangles · CUDA · {name}"),
            start as f32 / total as f32,
        )?;
        let data = batch(mesh, added, start);
        let n = (data.len() / 3) as u32;
        let flat: &[f32] = bytemuck::cast_slice(&data);
        let input = stream.clone_htod(flat)?;
        let mut output = stream.alloc_zeros::<f32>(n as usize * 4)?;
        // Kernel bounds-checks n; input has 12 floats per triangle and output 4.
        // cudarc tracks stream dependencies and the readback synchronizes completion.
        unsafe {
            stream
                .launch_builder(&kernel)
                .arg(&input)
                .arg(&mut output)
                .arg(&n)
                .launch(LaunchConfig::for_num_elems(n))?;
        }
        let result = stream.clone_dtoh(&output)?;
        for r in result.chunks_exact(4) {
            area += r[0] as f64;
            volume += r[1] as f64;
        }
    }
    Ok(finish(mesh, area, volume, format!("CUDA · {name}")))
}
