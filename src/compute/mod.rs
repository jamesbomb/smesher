use crate::{
    mesh::{Face, Mesh},
    task::Task,
};
use anyhow::Result;
use eframe::wgpu;
use rayon::prelude::*;
use serde::Serialize;

#[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
mod cuda;
mod portable;

pub const BATCH: usize = 65_536;

#[derive(Clone, Debug, Default, Serialize)]
pub struct Metrics {
    pub surface_area: f64,
    pub signed_volume: f64,
    pub backend: String,
    pub note: String,
}

#[derive(Clone)]
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub name: String,
}

impl Gpu {
    pub fn headless() -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))?;
        let info = adapter.get_info();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))?;
        Ok(Self {
            device,
            queue,
            name: format!("{:?} · {}", info.backend, info.name),
        })
    }
}

pub fn measure(mesh: &Mesh, added: &[Face], gpu: Option<&Gpu>, task: &Task) -> Result<Metrics> {
    task.set("Measuring triangle geometry", 0.0)?;
    let mut notes = Vec::new();
    #[cfg(all(feature = "cuda", any(target_os = "windows", target_os = "linux")))]
    {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cuda::measure(mesh, added, task)
        }));
        match result {
            Ok(Ok(metrics)) => return Ok(metrics),
            Ok(Err(e)) => notes.push(format!("CUDA unavailable: {e}")),
            Err(_) => notes.push("CUDA driver / NVRTC could not be loaded".into()),
        }
        task.check()?;
    }
    if let Some(gpu) = gpu {
        match portable::measure(mesh, added, gpu, task) {
            Ok(mut metrics) => {
                metrics.note = notes.join("; ");
                return Ok(metrics);
            }
            Err(e) => notes.push(format!("GPU compute unavailable: {e}")),
        }
        task.check()?;
    }
    let mut metrics = cpu(mesh, added, task)?;
    metrics.note = notes.join("; ");
    Ok(metrics)
}

pub fn cpu(mesh: &Mesh, added: &[Face], task: &Task) -> Result<Metrics> {
    let total = mesh.faces.len() + added.len();
    let mut area = 0.0;
    let mut volume = 0.0;
    let origin = mesh.bounds.center();
    for start in (0..total).step_by(BATCH) {
        task.set(
            "Measuring geometry · parallel CPU",
            start as f32 / total as f32,
        )?;
        let (a, v) = (start..(start + BATCH).min(total))
            .into_par_iter()
            .map(|i| {
                let f = face(mesh, added, i);
                let [a, b, c] = f.map(|j| mesh.point(j) - origin);
                ((b - a).cross(c - a).length() * 0.5, a.dot(b.cross(c)) / 6.0)
            })
            .reduce(|| (0.0, 0.0), |(a, b), (c, d)| (a + c, b + d));
        area += a;
        volume += v;
    }
    Ok(Metrics {
        surface_area: area,
        signed_volume: volume,
        backend: format!("CPU · {} threads", rayon::current_num_threads()),
        note: String::new(),
    })
}

fn face(mesh: &Mesh, added: &[Face], i: usize) -> Face {
    if i < mesh.faces.len() {
        mesh.faces[i]
    } else {
        added[i - mesh.faces.len()]
    }
}

fn batch(mesh: &Mesh, added: &[Face], start: usize) -> Vec<[f32; 4]> {
    let end = (start + BATCH).min(mesh.faces.len() + added.len());
    (start..end)
        .into_par_iter()
        .flat_map_iter(|i| {
            face(mesh, added, i).map(|j| {
                let p = mesh.bounds.normalized(mesh.vertices[j as usize]);
                [p[0], p[1], p[2], 0.0]
            })
        })
        .collect()
}

fn finish(mesh: &Mesh, area: f64, volume: f64, backend: String) -> Metrics {
    let r = mesh.bounds.radius();
    Metrics {
        surface_area: area * r * r,
        signed_volume: volume * r * r * r,
        backend,
        note: String::new(),
    }
}
