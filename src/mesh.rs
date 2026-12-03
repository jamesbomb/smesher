use anyhow::{Result, ensure};
use glam::{DVec3, Vec3};
use serde::Serialize;

pub type Face = [u32; 3];

#[derive(Debug, Clone)]
pub struct Mesh {
    pub vertices: Vec<[f32; 3]>,
    pub faces: Vec<Face>,
    pub bounds: Bounds,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Bounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Bounds {
    pub fn from_vertices(vertices: &[[f32; 3]]) -> Self {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for &v in vertices {
            min = min.min(Vec3::from(v));
            max = max.max(Vec3::from(v));
        }
        if vertices.is_empty() {
            min = Vec3::ZERO;
            max = Vec3::ZERO;
        }
        Self {
            min: min.to_array(),
            max: max.to_array(),
        }
    }
    pub fn center(&self) -> DVec3 {
        (DVec3::from(Vec3::from(self.min)) + DVec3::from(Vec3::from(self.max))) * 0.5
    }
    pub fn radius(&self) -> f64 {
        (DVec3::from(Vec3::from(self.max)) - DVec3::from(Vec3::from(self.min)))
            .length()
            .max(1e-20)
            * 0.5
    }
    pub fn normalized(&self, point: [f32; 3]) -> [f32; 3] {
        ((DVec3::from(Vec3::from(point)) - self.center()) / self.radius())
            .as_vec3()
            .to_array()
    }
    pub fn dimensions(&self) -> DVec3 {
        DVec3::from(Vec3::from(self.max)) - DVec3::from(Vec3::from(self.min))
    }
}

impl Mesh {
    pub fn new(vertices: Vec<[f32; 3]>, faces: Vec<Face>) -> Result<Self> {
        ensure!(
            !vertices.is_empty() && !faces.is_empty(),
            "The file contains no triangle mesh."
        );
        ensure!(
            vertices.len() <= u32::MAX as usize,
            "This mesh exceeds the 32-bit vertex limit."
        );
        ensure!(
            faces.len() <= u32::MAX as usize,
            "This mesh exceeds the 32-bit face limit."
        );
        ensure!(
            vertices.iter().flatten().all(|v| v.is_finite()),
            "The mesh contains non-finite coordinates."
        );
        ensure!(
            faces
                .iter()
                .flatten()
                .all(|&i| (i as usize) < vertices.len()),
            "A face references a missing vertex."
        );
        let bounds = Bounds::from_vertices(&vertices);
        Ok(Self {
            vertices,
            faces,
            bounds,
        })
    }
    pub fn point(&self, i: u32) -> DVec3 {
        DVec3::from(Vec3::from(self.vertices[i as usize]))
    }
    pub fn normal(&self, f: Face) -> DVec3 {
        (self.point(f[1]) - self.point(f[0])).cross(self.point(f[2]) - self.point(f[0]))
    }
    pub fn bytes(&self) -> usize {
        self.vertices.len() * 12 + self.faces.len() * 12
    }
}

/// A hollow demonstration part with a deliberately missing top face.
pub fn demo() -> Mesh {
    let mut vertices = Vec::new();
    let sides = 96;
    for z in [-0.75f32, 0.75] {
        for i in 0..sides {
            let a = i as f32 / sides as f32 * std::f32::consts::TAU;
            let r = 0.85 + 0.07 * (a * 6.0).cos();
            vertices.push([r * a.cos(), r * a.sin(), z]);
        }
    }
    vertices.push([0.0, 0.0, -0.75]);
    let mut faces = Vec::new();
    for i in 0..sides as u32 {
        let j = (i + 1) % sides as u32;
        let n = sides as u32;
        faces.extend([[i, j, j + n], [i, j + n, i + n], [2 * n, j, i]]);
    }
    Mesh::new(vertices, faces).unwrap()
}
