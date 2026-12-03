use eframe::{
    egui,
    egui_wgpu::{self, wgpu},
};
use glam::{Mat4, Vec3};
use meshfixer::{
    cloud::{KeepMask, PointCloud},
    cut::{KeepSide, Plane},
    mesh::{Face, Mesh},
    task::Task,
};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const CHUNK: usize = 262_144;

pub struct Chunk {
    buffer: wgpu::Buffer,
    preview: wgpu::Buffer,
    count: u32,
    preview_count: u32,
}
#[derive(Default)]
pub struct Scene {
    chunks: Vec<Chunk>,
    pub triangles: usize,
    pub bytes: usize,
}

impl Scene {
    pub fn build(
        mesh: &Mesh,
        faces: &[Face],
        device: &wgpu::Device,
        task: &Task,
    ) -> anyhow::Result<Self> {
        use rayon::prelude::*;
        let mut scene = Self::default();
        let total = faces.len().max(1);
        let stride = faces.len().div_ceil(500_000).max(1);
        for (i, faces) in faces.chunks(CHUNK).enumerate() {
            task.set(
                "Uploading mesh to the viewport",
                i as f32 * CHUNK as f32 / total as f32,
            )?;
            let points: Vec<[f32; 3]> = faces
                .par_iter()
                .flat_map_iter(|f| f.map(|j| mesh.bounds.normalized(mesh.vertices[j as usize])))
                .collect();
            let indices: Vec<u32> = (0..faces.len())
                .step_by(stride)
                .flat_map(|j| [j as u32 * 3, j as u32 * 3 + 1, j as u32 * 3 + 2])
                .collect();
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Mesh chunk"),
                contents: bytemuck::cast_slice(&points),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let preview = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Navigation indices"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            scene.triangles += faces.len();
            scene.bytes += points.len() * 12 + indices.len() * 4;
            scene.chunks.push(Chunk {
                buffer,
                preview,
                count: points.len() as u32,
                preview_count: indices.len() as u32,
            });
        }
        Ok(scene)
    }
}

#[derive(Clone)]
pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
}
impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: 0.65,
            pitch: 0.55,
            distance: 3.4,
            target: Vec3::ZERO,
        }
    }
}
impl Camera {
    pub fn matrix(&self, aspect: f32) -> Mat4 {
        let direction = Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            -self.yaw.cos() * self.pitch.cos(),
            self.pitch.sin(),
        );
        let eye = self.target + direction * self.distance;
        Mat4::perspective_rh(40f32.to_radians(), aspect.max(0.01), 0.001, 1000.0)
            * Mat4::look_at_rh(eye, self.target, Vec3::Z)
    }
    pub fn interact(&mut self, ui: &egui::Ui, response: &egui::Response) {
        if response.dragged() {
            let delta = ui.input(|i| i.pointer.delta());
            if response.dragged_by(egui::PointerButton::Secondary)
                || response.dragged_by(egui::PointerButton::Middle)
                || ui.input(|i| i.modifiers.shift)
            {
                let right = Vec3::new(self.yaw.cos(), self.yaw.sin(), 0.0);
                let direction = Vec3::new(
                    self.yaw.sin() * self.pitch.cos(),
                    -self.yaw.cos() * self.pitch.cos(),
                    self.pitch.sin(),
                );
                let up = direction.cross(right);
                self.target += (-right * delta.x + up * delta.y) * self.distance * 0.0015;
            } else {
                self.yaw -= delta.x * 0.008;
                self.pitch = (self.pitch + delta.y * 0.008).clamp(-1.54, 1.54);
            }
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            self.distance = (self.distance * (-scroll * 0.003).exp()).clamp(0.008, 100.0);
        }
    }
    pub fn project(&self, p: [f32; 3], rect: egui::Rect) -> Option<egui::Pos2> {
        let p = self.matrix(rect.aspect_ratio()) * Vec3::from(p).extend(1.0);
        if p.w <= 0.0 {
            return None;
        }
        let p = p.truncate() / p.w;
        if p.z < 0.0 || p.z > 1.0 {
            return None;
        }
        Some(egui::pos2(
            rect.center().x + p.x * rect.width() * 0.5,
            rect.center().y - p.y * rect.height() * 0.5,
        ))
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    matrix: [[f32; 4]; 4],
    color: [f32; 4],
    options: [f32; 4],
}

struct Resources {
    pipeline: wgpu::RenderPipeline,
    uniforms: [wgpu::Buffer; 2],
    groups: [wgpu::BindGroup; 2],
}

pub fn initialize(state: &egui_wgpu::RenderState) {
    let device = &state.device;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Mesh viewport"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/viewer.wgsl").into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Camera"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Mesh surface"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: 12,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0=>Float32x3],
            }],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: state.target_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview: None,
        cache: None,
    });
    let uniforms = std::array::from_fn(|_| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Camera uniform"),
            size: std::mem::size_of::<Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    let groups = std::array::from_fn(|i| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms[i].as_entire_binding(),
            }],
        })
    });
    state.renderer.write().callback_resources.insert(Resources {
        pipeline,
        uniforms,
        groups,
    });
    initialize_points(state);
}

fn initialize_points(state: &egui_wgpu::RenderState) {
    let device = &state.device;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Point viewport"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/points.wgsl").into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Point camera"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Point cloud"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: 12,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0=>Float32x3],
            }],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: state.target_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::PointList,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview: None,
        cache: None,
    });
    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Point uniform"),
        size: std::mem::size_of::<PointUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        }],
    });
    state
        .renderer
        .write()
        .callback_resources
        .insert(PointResources {
            pipeline,
            uniform,
            group,
        });
}

pub struct PointChunk {
    buffer: wgpu::Buffer,
    preview: wgpu::Buffer,
    count: u32,
    preview_count: u32,
}

#[derive(Default)]
pub struct PointScene {
    chunks: Vec<PointChunk>,
    pub points: usize,
    pub bytes: usize,
}

impl PointScene {
    pub fn build(
        cloud: &PointCloud,
        keep: &KeepMask,
        device: &wgpu::Device,
        task: &Task,
    ) -> anyhow::Result<Self> {
        let mut indices = Vec::new();
        for i in 0..cloud.len() {
            if keep.get(i) {
                indices.push(i);
            }
        }
        let mut scene = Self::default();
        let total = indices.len().max(1);
        let stride = indices.len().div_ceil(500_000).max(1);
        for (chunk_i, slice) in indices.chunks(CHUNK).enumerate() {
            task.set(
                "Uploading points to the viewport",
                chunk_i as f32 * CHUNK as f32 / total as f32,
            )?;
            let points: Vec<[f32; 3]> = slice.iter().map(|&i| cloud.display(i)).collect();
            let preview: Vec<u32> = (0..slice.len() as u32).step_by(stride).collect();
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Point chunk"),
                contents: bytemuck::cast_slice(&points),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let preview_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Point navigation indices"),
                contents: bytemuck::cast_slice(&preview),
                usage: wgpu::BufferUsages::INDEX,
            });
            scene.points += slice.len();
            scene.bytes += points.len() * 12 + preview.len() * 4;
            scene.chunks.push(PointChunk {
                buffer,
                preview: preview_buf,
                count: points.len() as u32,
                preview_count: preview.len() as u32,
            });
        }
        Ok(scene)
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PointUniform {
    matrix: [[f32; 4]; 4],
    plane: [f32; 4],
    options: [f32; 4],
}

struct PointResources {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    group: wgpu::BindGroup,
}

pub struct PointDraw {
    pub scene: Arc<PointScene>,
    pub matrix: Mat4,
    pub plane: Plane,
    pub cloud: Arc<PointCloud>,
    pub preview_cut: bool,
    pub keep_side: KeepSide,
    pub navigation: bool,
    pub point_size: f32,
}

impl egui_wgpu::CallbackTrait for PointDraw {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let r: &PointResources = resources.get().unwrap();
        let (n, c) = self.plane.to_display(&self.cloud);
        let uniform = PointUniform {
            matrix: self.matrix.to_cols_array_2d(),
            plane: [n[0], n[1], n[2], c],
            options: [
                self.point_size,
                self.preview_cut as u32 as f32,
                matches!(self.keep_side, KeepSide::Positive) as u32 as f32,
                0.0,
            ],
        };
        queue.write_buffer(&r.uniform, 0, bytemuck::bytes_of(&uniform));
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let r: &PointResources = resources.get().unwrap();
        pass.set_pipeline(&r.pipeline);
        pass.set_bind_group(0, &r.group, &[]);
        for chunk in &self.scene.chunks {
            pass.set_vertex_buffer(0, chunk.buffer.slice(..));
            if self.navigation {
                pass.set_index_buffer(chunk.preview.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..chunk.preview_count, 0, 0..1);
            } else {
                pass.draw(0..chunk.count, 0..1);
            }
        }
    }
}

pub struct Draw {
    pub scene: Arc<Scene>,
    pub patches: Arc<Scene>,
    pub matrix: Mat4,
    pub wire: bool,
    pub navigation: bool,
    pub preview: bool,
    pub section: f32,
}
impl egui_wgpu::CallbackTrait for Draw {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let r: &Resources = resources.get().unwrap();
        for (i, buffer) in r.uniforms.iter().enumerate() {
            let color = if i == 0 {
                [0.49, 0.59, 0.66, 1.0]
            } else if self.preview {
                [0.18, 0.76, 0.94, 1.0]
            } else {
                [0.24, 0.78, 0.55, 1.0]
            };
            let uniform = Uniform {
                matrix: self.matrix.to_cols_array_2d(),
                color,
                options: [self.wire as u32 as f32, self.section, 0.0, 0.0],
            };
            queue.write_buffer(buffer, 0, bytemuck::bytes_of(&uniform));
        }
        Vec::new()
    }
    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let r: &Resources = resources.get().unwrap();
        pass.set_pipeline(&r.pipeline);
        for (i, scene) in [&self.scene, &self.patches].into_iter().enumerate() {
            pass.set_bind_group(0, &r.groups[i], &[]);
            for chunk in &scene.chunks {
                pass.set_vertex_buffer(0, chunk.buffer.slice(..));
                if self.navigation && i == 0 {
                    pass.set_index_buffer(chunk.preview.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..chunk.preview_count, 0, 0..1);
                } else {
                    pass.draw(0..chunk.count, 0..1);
                }
            }
        }
    }
}
