use crate::{
    cloud::{KeepMask, PointCloud},
    task::Task,
};
use anyhow::{Result, ensure};
use glam::DVec3;
use rayon::prelude::*;

const BLOCK: usize = 1_048_576;

#[derive(Clone, Copy, Debug)]
pub struct Plane {
    /// Unit normal in model (absolute) space.
    pub normal: DVec3,
    /// Plane equation: normal · p = constant (absolute coordinates).
    pub constant: f64,
}

impl Plane {
    pub fn through_point_normal(origin: DVec3, normal: DVec3) -> Result<Self> {
        let len = normal.length();
        ensure!(len > 1e-12, "The cutting plane normal is degenerate.");
        let normal = normal / len;
        Ok(Self {
            normal,
            constant: normal.dot(origin),
        })
    }

    pub fn signed_distance(&self, p: DVec3) -> f64 {
        self.normal.dot(p) - self.constant
    }

    /// Display-space plane for the point shader (normalized positions).
    pub fn to_display(&self, cloud: &PointCloud) -> ([f32; 3], f32) {
        let center = cloud.bounds.center();
        let radius = cloud.bounds.radius();
        let n = self.normal.as_vec3();
        let c = ((self.constant - self.normal.dot(center)) / radius) as f32;
        (n.to_array(), c)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeepSide {
    /// Keep points with signed distance >= 0 (normal side and on-plane).
    Positive,
    /// Keep points with signed distance <= 0.
    Negative,
}

#[derive(Clone, Debug, Default)]
pub struct CutStats {
    pub keep: usize,
    pub remove: usize,
    pub on_plane: usize,
}

/// Classify currently-kept points into a new mask (already-removed stay false).
pub fn classify_mask(
    cloud: &PointCloud,
    current: &KeepMask,
    plane: &Plane,
    keep: KeepSide,
    epsilon: f64,
    task: &Task,
) -> Result<(KeepMask, CutStats)> {
    ensure!(current.len() == cloud.len(), "Keep mask length mismatch.");
    let mut bits = KeepMask::all(cloud.len());
    // Start empty, then mark kept points.
    for i in 0..cloud.len() {
        bits.set(i, false);
    }

    let mut stats = CutStats::default();
    let total = cloud.len().max(1);
    for start in (0..cloud.len()).step_by(BLOCK) {
        let end = (start + BLOCK).min(cloud.len());
        task.set(
            "Classifying points against plane",
            start as f32 / total as f32,
        )?;
        let decisions: Vec<(bool, bool)> = (start..end)
            .into_par_iter()
            .map(|i| {
                if !current.get(i) {
                    return (false, false);
                }
                let d = plane.signed_distance(cloud.absolute(i));
                let on = d.abs() <= epsilon;
                let keep_point = match keep {
                    KeepSide::Positive => d >= -epsilon,
                    KeepSide::Negative => d <= epsilon,
                };
                (keep_point, on)
            })
            .collect();
        for (j, (keep_point, on)) in decisions.into_iter().enumerate() {
            let i = start + j;
            if !current.get(i) {
                continue;
            }
            if on {
                stats.on_plane += 1;
            }
            if keep_point {
                bits.set(i, true);
                stats.keep += 1;
            } else {
                stats.remove += 1;
            }
        }
    }
    task.set("Classifying points against plane", 1.0)?;
    Ok((bits, stats))
}

pub fn apply_mask(current: &KeepMask, classified: &KeepMask) -> KeepMask {
    current.and_with(classified)
}

/// Default plane through cloud center with +Z normal.
pub fn default_plane(cloud: &PointCloud) -> Plane {
    Plane::through_point_normal(cloud.bounds.center(), DVec3::Z).unwrap()
}

/// Build a cutting plane from yaw/pitch (radians) and an offset in **model units**
/// along the normal from `center`.
pub fn plane_from_gizmo(center: DVec3, yaw: f32, pitch: f32, offset_units: f64) -> Plane {
    let normal = DVec3::new(
        yaw.sin() as f64 * pitch.cos() as f64,
        -(yaw.cos() as f64) * pitch.cos() as f64,
        pitch.sin() as f64,
    );
    let origin = center + normal.normalize_or_zero() * offset_units;
    Plane::through_point_normal(origin, normal).expect("gizmo normal")
}

/// Display-space plane equation for a mesh (normalized by mesh bounds).
pub fn plane_to_display_bounds(
    plane: &Plane,
    center: DVec3,
    radius: f64,
) -> ([f32; 3], f32) {
    let n = plane.normal.as_vec3();
    let c = ((plane.constant - plane.normal.dot(center)) / radius.max(1e-20)) as f32;
    (n.to_array(), c)
}
