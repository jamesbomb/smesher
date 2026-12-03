use super::*;
use wgpu::util::DeviceExt;

pub fn measure(mesh: &Mesh, added: &[Face], gpu: &Gpu, task: &Task) -> Result<Metrics> {
    let device = &gpu.device;
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Triangle metrics"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/metrics.wgsl").into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Triangle metrics"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(err) = pollster::block_on(device.pop_error_scope()) {
        anyhow::bail!("{err}");
    }
    let layout = pipeline.get_bind_group_layout(0);
    let total = mesh.faces.len() + added.len();
    let mut area = 0.0;
    let mut volume = 0.0;
    for start in (0..total).step_by(BATCH) {
        task.set(
            format!("Measuring triangles · {}", gpu.name),
            start as f32 / total as f32,
        )?;
        let data = batch(mesh, added, start);
        let n = data.len() / 3;
        let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Triangle batch"),
            contents: bytemuck::cast_slice(&data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let size = (n * 16) as u64;
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GPU metrics"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Metrics readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Metrics buffers"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(256), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &read, 0, size);
        let submission = gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(std::time::Duration::from_secs(30)),
        })?;
        rx.recv_timeout(std::time::Duration::from_secs(30))??;
        {
            let mapped = read.slice(..).get_mapped_range();
            for value in bytemuck::cast_slice::<u8, [f32; 4]>(&mapped) {
                area += value[0] as f64;
                volume += value[1] as f64;
            }
        }
        read.unmap();
    }
    Ok(finish(mesh, area, volume, gpu.name.clone()))
}
