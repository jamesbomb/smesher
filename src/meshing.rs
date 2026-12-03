use crate::{
    cloud::{KeepMask, PointCloud},
    mesh::{Face, Mesh},
    task::Task,
};
use ahash::AHashMap;
use anyhow::{Context, Result, bail, ensure};
use glam::DVec3;
use kiddo::{KdTree, SquaredEuclidean};
use nalgebra::{Point3, Vector3};
use rayon::prelude::*;
use std::{
    fmt,
    str::FromStr,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::Duration,
};

const BLOCK: usize = 65_536;
const NORMAL_K: usize = 16;

pub const DEFAULT_POISSON_DEPTH: usize = 8;
pub const MIN_POISSON_DEPTH: usize = 4;
pub const MAX_POISSON_DEPTH: usize = 12;
pub const DEFAULT_SCREENING: f64 = 0.5;
pub const DEFAULT_CG_ITERS: usize = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MeshAlgo {
    #[default]
    Kazhdan,
    Poisson,
    Bpa,
}

impl MeshAlgo {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Kazhdan => "kazhdan",
            Self::Poisson => "poisson",
            Self::Bpa => "bpa",
        }
    }
}

impl fmt::Display for MeshAlgo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MeshAlgo {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "kazhdan" | "poissonrecon" | "psr" => Ok(Self::Kazhdan),
            "poisson" | "rust" | "poisson-rust" => Ok(Self::Poisson),
            "bpa" | "ball" | "ball-pivoting" => Ok(Self::Bpa),
            other => bail!("Unknown meshing algo '{other}' (use kazhdan|poisson|bpa)"),
        }
    }
}

/// All meshing knobs. Optional fields use sentinels: radius/voxel 0 = auto/off.
#[derive(Clone, Debug)]
pub struct MeshParams {
    pub algo: MeshAlgo,
    pub poisson_depth: usize,
    /// BPA ball radius; `0.0` = auto from kNN density.
    pub bpa_radius: f64,
    pub threads: usize,
    /// Voxel edge length for pre-merge; `0.0` = disabled.
    pub voxel_size: f64,
    pub screening: f64,
    pub cg_iters: usize,
    /// Windows CUDA preprocess when feature + host allow it.
    pub use_cuda: bool,
}

impl Default for MeshParams {
    fn default() -> Self {
        Self {
            algo: default_algo(),
            poisson_depth: DEFAULT_POISSON_DEPTH,
            bpa_radius: 0.0,
            threads: default_threads(),
            voxel_size: 0.0,
            screening: DEFAULT_SCREENING,
            cg_iters: DEFAULT_CG_ITERS,
            use_cuda: false,
        }
    }
}

pub fn default_algo() -> MeshAlgo {
    #[cfg(feature = "kazhdan")]
    {
        MeshAlgo::Kazhdan
    }
    #[cfg(not(feature = "kazhdan"))]
    {
        MeshAlgo::Poisson
    }
}

pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 256)
}

pub fn clamp_poisson_depth(depth: usize) -> usize {
    depth.clamp(MIN_POISSON_DEPTH, MAX_POISSON_DEPTH)
}

pub fn normalize_params(mut p: MeshParams) -> MeshParams {
    p.poisson_depth = clamp_poisson_depth(p.poisson_depth);
    p.threads = p.threads.clamp(1, 256);
    p.cg_iters = p.cg_iters.clamp(1, 64);
    p.screening = p.screening.clamp(0.0, 16.0);
    if p.voxel_size < 0.0 {
        p.voxel_size = 0.0;
    }
    if p.bpa_radius < 0.0 {
        p.bpa_radius = 0.0;
    }
    #[cfg(not(feature = "kazhdan"))]
    if p.algo == MeshAlgo::Kazhdan {
        p.algo = MeshAlgo::Poisson;
    }
    #[cfg(not(all(target_os = "windows", feature = "cuda")))]
    {
        p.use_cuda = false;
    }
    p
}

#[derive(Clone, Debug)]
pub struct MeshJobEstimate {
    pub points: usize,
    pub params: MeshParams,
    pub seconds_low: f32,
    pub seconds_high: f32,
    pub triangles_low: usize,
    pub triangles_high: usize,
}

impl MeshJobEstimate {
    pub fn format_time_range(&self) -> String {
        format!(
            "{} – {}",
            format_secs(self.seconds_low),
            format_secs(self.seconds_high)
        )
    }

    pub fn format_triangle_range(&self) -> String {
        format!(
            "{} – {} tris",
            format_count(self.triangles_low),
            format_count(self.triangles_high)
        )
    }

    pub fn summary_line(&self) -> String {
        format!(
            "~{} pts · {} · depth {} → est. {} · ~{}",
            format_count(self.points),
            self.params.algo,
            self.params.poisson_depth,
            self.format_time_range(),
            self.format_triangle_range()
        )
    }
}

/// Empirical estimate. Anchors: Rust Poisson ~4.26M @ depth5 ≈ 7–25 min total.
pub fn estimate_mesh_job(points: usize, params: &MeshParams) -> MeshJobEstimate {
    let params = normalize_params(params.clone());
    let depth = params.poisson_depth;
    let mut n = points.max(1) as f64;
    if params.voxel_size > 0.0 {
        // Rough: voxel merge often drops 20–60% on dense survey clouds.
        n *= 0.65;
    }
    let (center, tri_per) = match params.algo {
        MeshAlgo::Bpa => {
            // Micro-bench ~40k pts → ~0.7s with sane radius (~17 s/M).
            let c = (n / 1.0e6) * 20.0;
            (c, 1.5_f64)
        }
        MeshAlgo::Kazhdan => {
            let scale = 3.2f64.powi(depth as i32 - 5);
            // Micro-bench ~40k @ depth5: Kazhdan ~0.4s vs Rust Poisson ~27s.
            // Keep a conservative band for multi-M clouds (≠ small-N ratio).
            let c = (n / 1.0e6) * 150.0 * scale * 0.25;
            (c, 1.2 + 0.15 * (depth as f64 - 5.0).max(0.0))
        }
        MeshAlgo::Poisson => {
            let scale = 3.2f64.powi(depth as i32 - 5);
            // Large-cloud anchor ~150 s/M @ depth5; small-N has higher fixed cost.
            let c = (n / 1.0e6) * 150.0 * scale;
            (c, 1.2 + 0.15 * (depth as f64 - 5.0).max(0.0))
        }
    };
    let mut center = center;
    if params.use_cuda {
        // Preprocess only - modest win on voxel key stage (Windows).
        center *= 0.92;
    }
    let floor = match params.algo {
        MeshAlgo::Bpa | MeshAlgo::Kazhdan => 1.0,
        MeshAlgo::Poisson => 3.0,
    };
    let seconds_low = (center * 0.70).max(floor) as f32;
    let seconds_high = ((center * 2.4) as f32).max(seconds_low * 1.5);
    let tri_center = n * tri_per;
    MeshJobEstimate {
        points,
        params,
        seconds_low,
        seconds_high,
        triangles_low: (tri_center * 0.5).round() as usize,
        triangles_high: (tri_center * 2.2).round() as usize,
    }
}

pub fn format_secs(secs: f32) -> String {
    if secs < 90.0 {
        format!("{:.0}s", secs)
    } else if secs < 3600.0 {
        let m = (secs / 60.0).floor();
        let s = (secs % 60.0).round();
        format!("{m:.0}m {s:.0}s")
    } else {
        let h = (secs / 3600.0).floor();
        let m = ((secs % 3600.0) / 60.0).round();
        format!("{h:.0}h {m:.0}m")
    }
}

fn format_count(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1e6)
    } else if n >= 10_000 {
        format!("{:.0}k", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

/// Reconstruct a mesh from kept points using the selected algorithm.
pub fn cloud_to_mesh(
    cloud: &PointCloud,
    keep: &KeepMask,
    params: MeshParams,
    task: &Task,
) -> Result<Mesh> {
    ensure!(keep.len() == cloud.len(), "Keep mask length mismatch.");
    let params = normalize_params(params);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(params.threads)
        .build()
        .context("Cannot build Rayon thread pool for meshing")?;

    pool.install(|| cloud_to_mesh_inner(cloud, keep, params, task))
}

fn cloud_to_mesh_inner(
    cloud: &PointCloud,
    keep: &KeepMask,
    params: MeshParams,
    task: &Task,
) -> Result<Mesh> {
    task.set("Collecting kept points", 0.0)?;
    let mut points: Vec<Point3<f64>> = Vec::new();
    for i in 0..cloud.len() {
        if i % BLOCK == 0 {
            task.set(
                "Collecting kept points",
                i as f32 / cloud.len().max(1) as f32 * 0.08,
            )?;
        }
        if keep.get(i) {
            // Local offsets (meters from cloud.origin). Absolute UTM as f32 destroys XY
            // (~0.5 m ULP at Y≈5e6) while Z stays precise → meshes look vertically stretched.
            let o = cloud.offsets[i];
            ensure!(
                o[0].is_finite() && o[1].is_finite() && o[2].is_finite(),
                "The point cloud contains non-finite coordinates."
            );
            points.push(Point3::new(
                f64::from(o[0]),
                f64::from(o[1]),
                f64::from(o[2]),
            ));
        }
    }
    ensure!(
        points.len() >= 3,
        "Need at least three kept points to build a mesh."
    );

    if params.voxel_size > 0.0 {
        task.set("Voxel merge", 0.08)?;
        points = voxel_merge(&points, params.voxel_size, params.use_cuda, task)?;
        ensure!(
            points.len() >= 3,
            "After voxel merge fewer than three points remain."
        );
    }

    // Kiddo v5 panics when >32 exact-duplicate coordinates land in one leaf.
    let before = points.len();
    points = dedupe_exact_points(points);
    if points.len() < before {
        task.set(
            format!(
                "Dropped {} exact duplicate points before normals",
                before - points.len()
            ),
            0.11,
        )?;
    }
    ensure!(
        points.len() >= 3,
        "Need at least three unique points to build a mesh."
    );

    task.set("Estimating normals (kNN PCA)", 0.12)?;
    let normals = estimate_normals(&points, task)?;

    let mesh = match params.algo {
        MeshAlgo::Poisson => mesh_poisson_rust(&points, &normals, &params, task)?,
        MeshAlgo::Kazhdan => mesh_kazhdan(&points, &normals, &params, task)?,
        MeshAlgo::Bpa => mesh_bpa(&points, &normals, &params, task)?,
    };
    // Poisson/Kazhdan build a closed iso-surface that balloons into empty space
    // (huge Z "skirt" on thin survey sheets). Trim faces far from samples.
    match params.algo {
        MeshAlgo::Bpa => Ok(mesh),
        MeshAlgo::Poisson | MeshAlgo::Kazhdan => trim_mesh_to_samples(mesh, &points, task),
    }
}

fn dedupe_exact_points(points: Vec<Point3<f64>>) -> Vec<Point3<f64>> {
    let mut seen = ahash::AHashSet::with_capacity(points.len());
    points
        .into_iter()
        .filter(|p| seen.insert([p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]))
        .collect()
}

fn voxel_merge(
    points: &[Point3<f64>],
    size: f64,
    use_cuda: bool,
    task: &Task,
) -> Result<Vec<Point3<f64>>> {
    ensure!(size > 0.0, "voxel size must be positive");
    let inv = 1.0 / size;

    #[cfg(all(target_os = "windows", feature = "cuda"))]
    if use_cuda {
        match crate::meshing_cuda::voxel_keys_cuda(points, size) {
            Ok(keys) => {
                task.set("Voxel merge (CUDA keys)", 0.10)?;
                return merge_by_keys(points, &keys, task);
            }
            Err(e) => {
                task.set(
                    format!("CUDA voxel failed ({e:#}); falling back to CPU"),
                    0.09,
                )?;
            }
        }
    }
    #[cfg(not(all(target_os = "windows", feature = "cuda")))]
    let _ = use_cuda;

    let mut bins: AHashMap<(i64, i64, i64), (DVec3, u32)> = AHashMap::new();
    for (i, p) in points.iter().enumerate() {
        if i % BLOCK == 0 {
            task.set(
                "Voxel merge (CPU)",
                0.08 + 0.04 * i as f32 / points.len().max(1) as f32,
            )?;
        }
        let key = (
            (p.x * inv).floor() as i64,
            (p.y * inv).floor() as i64,
            (p.z * inv).floor() as i64,
        );
        let v = DVec3::new(p.x, p.y, p.z);
        bins.entry(key)
            .and_modify(|(sum, n)| {
                *sum += v;
                *n += 1;
            })
            .or_insert((v, 1));
    }
    Ok(bins
        .into_values()
        .map(|(sum, n)| {
            let p = sum / f64::from(n);
            Point3::new(p.x, p.y, p.z)
        })
        .collect())
}

#[cfg_attr(not(all(target_os = "windows", feature = "cuda")), allow(dead_code))]
fn merge_by_keys(points: &[Point3<f64>], keys: &[i64], task: &Task) -> Result<Vec<Point3<f64>>> {
    ensure!(points.len() == keys.len(), "voxel key length mismatch");
    let mut bins: AHashMap<i64, (DVec3, u32)> = AHashMap::new();
    for (i, (p, &key)) in points.iter().zip(keys).enumerate() {
        if i % BLOCK == 0 {
            task.set(
                "Voxel merge (CUDA→CPU)",
                0.10 + 0.02 * i as f32 / points.len().max(1) as f32,
            )?;
        }
        let v = DVec3::new(p.x, p.y, p.z);
        bins.entry(key)
            .and_modify(|(sum, n)| {
                *sum += v;
                *n += 1;
            })
            .or_insert((v, 1));
    }
    Ok(bins
        .into_values()
        .map(|(sum, n)| {
            let p = sum / f64::from(n);
            Point3::new(p.x, p.y, p.z)
        })
        .collect())
}

fn mesh_poisson_rust(
    points: &[Point3<f64>],
    normals: &[Vector3<f64>],
    params: &MeshParams,
    task: &Task,
) -> Result<Mesh> {
    use poisson_reconstruction::PoissonReconstruction;
    let depth = params.poisson_depth;
    let density_depth = depth.saturating_sub(2).max(1);
    let mut last_err: Option<anyhow::Error> = None;
    let poisson = PoissonReconstruction::from_points_and_normals_with_progress(
        points,
        normals,
        params.screening,
        density_depth,
        depth,
        params.cg_iters,
        |stage, frac| {
            if last_err.is_some() {
                return;
            }
            if let Err(e) = task.set(stage, 0.40 + 0.45 * frac) {
                last_err = Some(e);
            }
        },
    );
    if let Some(e) = last_err {
        return Err(e);
    }
    last_err = None;
    let buffers = poisson.reconstruct_mesh_buffers_with_progress(|stage, frac| {
        if last_err.is_some() {
            return;
        }
        if let Err(e) = task.set(stage, 0.85 + 0.14 * frac) {
            last_err = Some(e);
        }
    });
    if let Some(e) = last_err {
        return Err(e);
    }
    buffers_to_mesh(buffers.vertices(), buffers.indices(), task)
}

/// Drop Poisson faces that lie far from the input samples (removes empty-space balloon).
fn trim_mesh_to_samples(mesh: Mesh, samples: &[Point3<f64>], task: &Task) -> Result<Mesh> {
    ensure!(!samples.is_empty(), "No samples to trim against.");
    let radius = trim_radius_from_samples(samples)?;
    let r2 = radius * radius;
    task.set(
        format!("Trimming Poisson faces farther than {radius:.3} from samples"),
        0.92,
    )?;

    let mut tree: KdTree<f64, 3> = KdTree::with_capacity(samples.len());
    for (i, p) in samples.iter().enumerate() {
        tree.add(&[p.x, p.y, p.z], i as u64);
    }

    let mut keep_face = vec![false; mesh.faces.len()];
    let mut keep_vert = vec![false; mesh.vertices.len()];
    for (fi, face) in mesh.faces.iter().enumerate() {
        if fi % 8192 == 0 {
            task.set(
                "Trimming Poisson faces",
                0.92 + 0.06 * fi as f32 / mesh.faces.len().max(1) as f32,
            )?;
        }
        let mut near = true;
        for &vi in face {
            let v = mesh.vertices[vi as usize];
            let nn = tree.nearest_n::<SquaredEuclidean>(
                &[f64::from(v[0]), f64::from(v[1]), f64::from(v[2])],
                1,
            );
            if nn.first().map(|n| n.distance > r2).unwrap_or(true) {
                near = false;
                break;
            }
        }
        if near {
            keep_face[fi] = true;
            for &vi in face {
                keep_vert[vi as usize] = true;
            }
        }
    }

    let kept = keep_face.iter().filter(|&&k| k).count();
    ensure!(
        kept > 0,
        "Trim removed every triangle (radius {radius:.4}). Try BPA or a larger depth."
    );

    let mut remap = vec![u32::MAX; mesh.vertices.len()];
    let mut vertices = Vec::with_capacity(keep_vert.iter().filter(|&&k| k).count());
    for (i, (&keep, v)) in keep_vert.iter().zip(mesh.vertices.iter()).enumerate() {
        if keep {
            remap[i] = vertices.len() as u32;
            vertices.push(*v);
        }
    }
    let mut faces = Vec::with_capacity(kept);
    for (face, &keep) in mesh.faces.iter().zip(keep_face.iter()) {
        if !keep {
            continue;
        }
        faces.push([
            remap[face[0] as usize],
            remap[face[1] as usize],
            remap[face[2] as usize],
        ]);
    }
    task.set(
        format!(
            "Trimmed Poisson mesh: {kept}/{} faces kept",
            mesh.faces.len()
        ),
        1.0,
    )?;
    Mesh::new(vertices, faces)
}

fn trim_radius_from_samples(samples: &[Point3<f64>]) -> Result<f64> {
    // Median nearest-neighbour spacing on a subsample, then a generous multiple.
    let n = samples.len().min(40_000);
    let step = (samples.len() / n).max(1);
    let mut pts: Vec<[f64; 3]> = Vec::with_capacity(n);
    for p in samples.iter().step_by(step).take(n) {
        pts.push([p.x, p.y, p.z]);
    }
    let mut tree: KdTree<f64, 3> = KdTree::with_capacity(pts.len());
    for (i, p) in pts.iter().enumerate() {
        tree.add(p, i as u64);
    }
    let mut dists = Vec::with_capacity(pts.len());
    for p in &pts {
        let nn = tree.nearest_n::<SquaredEuclidean>(p, 2.min(pts.len()));
        if let Some(second) = nn.get(1) {
            dists.push(second.distance.sqrt());
        }
    }
    ensure!(!dists.is_empty(), "Cannot estimate trim radius");
    dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = dists[dists.len() / 2];
    // Keep a band around the sheet; still cut the cubic Poisson skirt.
    let radius = (median * 12.0).clamp(0.05, 2.5);
    Ok(radius)
}

fn buffers_to_mesh(verts: &[Point3<f64>], idx: &[u32], task: &Task) -> Result<Mesh> {
    ensure!(
        !idx.is_empty() && idx.len().is_multiple_of(3),
        "Reconstruction produced no triangles."
    );
    let vertices: Vec<[f32; 3]> = verts
        .iter()
        .map(|p| [p.x as f32, p.y as f32, p.z as f32])
        .collect();
    let mut faces: Vec<Face> = Vec::with_capacity(idx.len() / 3);
    for tri in idx.chunks_exact(3) {
        faces.push([tri[0], tri[1], tri[2]]);
    }
    task.set("Building mesh", 1.0)?;
    Mesh::new(vertices, faces)
}

fn mesh_kazhdan(
    points: &[Point3<f64>],
    normals: &[Vector3<f64>],
    params: &MeshParams,
    task: &Task,
) -> Result<Mesh> {
    #[cfg(feature = "kazhdan")]
    {
        use poissonrecon::{PoissonParamsBuilder, SolutionParametersBuilder};
        // Hint OpenMP if the linked PoissonRecon build honors it (no Rust API).
        let prev_omp = std::env::var_os("OMP_NUM_THREADS");
        // SAFETY: single-threaded wrt env for this process section; restore after.
        unsafe {
            std::env::set_var("OMP_NUM_THREADS", params.threads.to_string());
        }
        task.set(
            format!(
                "Kazhdan PoissonRecon (depth {}, screening→point_weight {:.2})",
                params.poisson_depth, params.screening
            ),
            0.45,
        )?;
        // Map our knobs: depth → depth, screening → point_weight, cg_iters → iters.
        // Free boundary + tight scale: better for open/relief sheets than Neumann blob.
        let solution = SolutionParametersBuilder::default()
            .depth(params.poisson_depth as u32)
            .iters(params.cg_iters as u32)
            .point_weight(params.screening)
            .scale(1.01)
            .build();
        let kparams = PoissonParamsBuilder::default()
            .boundary_type(poissonrecon::BoundaryType::Free)
            .solution_params(solution)
            .build();
        let mesh_result = poissonrecon::reconstruct_surface(points, normals, &kparams);
        unsafe {
            match prev_omp {
                Some(v) => std::env::set_var("OMP_NUM_THREADS", v),
                None => std::env::remove_var("OMP_NUM_THREADS"),
            }
        }
        let mesh = mesh_result.map_err(|e| anyhow::anyhow!("Kazhdan PoissonRecon failed: {e}"))?;
        ensure!(
            !mesh.triangles.is_empty(),
            "Kazhdan PoissonRecon produced no triangles."
        );
        let vertices: Vec<[f32; 3]> = mesh
            .vertices
            .iter()
            .map(|p| [p.x as f32, p.y as f32, p.z as f32])
            .collect();
        let mut faces: Vec<Face> = Vec::with_capacity(mesh.triangles.len());
        for t in &mesh.triangles {
            ensure!(
                t[0] < vertices.len() && t[1] < vertices.len() && t[2] < vertices.len(),
                "Kazhdan face index out of range"
            );
            faces.push([t[0] as u32, t[1] as u32, t[2] as u32]);
        }
        task.set("Building mesh", 1.0)?;
        Mesh::new(vertices, faces)
    }
    #[cfg(not(feature = "kazhdan"))]
    {
        let _ = (points, normals, params);
        task.set("Kazhdan unavailable; using Rust Poisson", 0.40)?;
        mesh_poisson_rust(points, normals, params, task)
    }
}

fn mesh_bpa(
    points: &[Point3<f64>],
    normals: &[Vector3<f64>],
    params: &MeshParams,
    task: &Task,
) -> Result<Mesh> {
    let radius = if params.bpa_radius > 0.0 {
        params.bpa_radius as f32
    } else {
        task.set("Auto BPA radius (kNN density)", 0.42)?;
        auto_bpa_radius(points)?
    };
    ensure!(radius.is_finite() && radius > 0.0, "Invalid BPA radius");
    task.set(format!("Ball pivoting (radius {radius:.5})"), 0.50)?;
    let cloud: Vec<bpa_rs::Point> = points
        .iter()
        .zip(normals)
        .map(|(p, n)| bpa_rs::Point {
            pos: glam::Vec3::new(p.x as f32, p.y as f32, p.z as f32),
            normal: glam::Vec3::new(n.x as f32, n.y as f32, n.z as f32),
        })
        .collect();
    let tris = bpa_rs::reconstruct(&cloud, radius)
        .context("Ball pivoting failed (try a larger --radius or Auto)")?;
    ensure!(!tris.is_empty(), "Ball pivoting produced no triangles.");

    // Weld coincident vertices from triangle soup.
    let mut welder: AHashMap<[u32; 3], u32> = AHashMap::new();
    let mut vertices: Vec<[f32; 3]> = Vec::new();
    let mut faces: Vec<Face> = Vec::with_capacity(tris.len());
    let mut add = |p: glam::Vec3| -> Result<u32> {
        let key = [p.x, p.y, p.z].map(|x| if x == 0.0 { 0 } else { x.to_bits() });
        if let Some(&id) = welder.get(&key) {
            return Ok(id);
        }
        let id = u32::try_from(vertices.len()).context("Too many BPA vertices")?;
        welder.insert(key, id);
        vertices.push([p.x, p.y, p.z]);
        Ok(id)
    };
    for (i, t) in tris.iter().enumerate() {
        if i % 8192 == 0 {
            task.set(
                "Welding BPA triangles",
                0.70 + 0.25 * i as f32 / tris.len().max(1) as f32,
            )?;
        }
        let a = add(t.0[0])?;
        let b = add(t.0[1])?;
        let c = add(t.0[2])?;
        faces.push([a, b, c]);
    }
    task.set("Building mesh", 1.0)?;
    Mesh::new(vertices, faces)
}

fn auto_bpa_radius(points: &[Point3<f64>]) -> Result<f32> {
    let n = points.len().min(50_000);
    let step = (points.len() / n).max(1);
    let mut sample: Vec<[f64; 3]> = Vec::with_capacity(n);
    for p in points.iter().step_by(step).take(n) {
        sample.push([p.x, p.y, p.z]);
    }
    let mut tree: KdTree<f64, 3> = KdTree::with_capacity(sample.len());
    for (i, p) in sample.iter().enumerate() {
        tree.add(p, i as u64);
    }
    let mut dists = Vec::with_capacity(sample.len());
    for p in &sample {
        let nn = tree.nearest_n::<SquaredEuclidean>(p, 2.min(sample.len()));
        if let Some(second) = nn.get(1) {
            dists.push(second.distance.sqrt());
        }
    }
    ensure!(!dists.is_empty(), "Cannot estimate BPA radius");
    dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = dists[dists.len() / 2];
    Ok((median * 2.5).max(1e-6) as f32)
}

fn estimate_normals(points: &[Point3<f64>], task: &Task) -> Result<Vec<Vector3<f64>>> {
    let n = points.len();
    let mut tree: KdTree<f64, 3> = KdTree::with_capacity(n);
    for (i, p) in points.iter().enumerate() {
        if i % BLOCK == 0 {
            task.set(
                "Building spatial index",
                0.12 + i as f32 / n.max(1) as f32 * 0.08,
            )?;
        }
        tree.add(&[p.x, p.y, p.z], i as u64);
    }

    let k = NORMAL_K.min(n);
    ensure!(k >= 3, "Need at least three points to estimate normals.");

    let done = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let done_watch = Arc::clone(&done);
    let stop_watch = Arc::clone(&stop);
    let task_watch = task.clone();
    let total = n.max(1);
    let watcher = thread::spawn(move || {
        while !stop_watch.load(Ordering::Relaxed) {
            let finished = done_watch.load(Ordering::Relaxed);
            let frac = 0.20 + 0.20 * (finished as f32 / total as f32);
            let _ = task_watch.set(format!("Estimating normals ({finished}/{total})"), frac);
            thread::sleep(Duration::from_millis(80));
        }
    });

    let normals: Vec<Vector3<f64>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let p = &points[i];
            let neighbours = tree.nearest_n::<SquaredEuclidean>(&[p.x, p.y, p.z], k);
            let normal =
                pca_normal(points, &neighbours).unwrap_or_else(|| Vector3::new(0.0, 0.0, 1.0));
            done.fetch_add(1, Ordering::Relaxed);
            normal
        })
        .collect();

    stop.store(true, Ordering::Relaxed);
    let _ = watcher.join();
    task.set("Estimating normals (kNN PCA)", 0.40)?;
    Ok(normals)
}

fn pca_normal(
    points: &[Point3<f64>],
    neighbours: &[kiddo::NearestNeighbour<f64, u64>],
) -> Option<Vector3<f64>> {
    if neighbours.len() < 3 {
        return None;
    }
    let mut mean = DVec3::ZERO;
    for nn in neighbours {
        let p = &points[nn.item as usize];
        mean += DVec3::new(p.x, p.y, p.z);
    }
    mean /= neighbours.len() as f64;

    let mut cxx = 0.0;
    let mut cxy = 0.0;
    let mut cxz = 0.0;
    let mut cyy = 0.0;
    let mut cyz = 0.0;
    let mut czz = 0.0;
    for nn in neighbours {
        let p = &points[nn.item as usize];
        let d = DVec3::new(p.x, p.y, p.z) - mean;
        cxx += d.x * d.x;
        cxy += d.x * d.y;
        cxz += d.x * d.z;
        cyy += d.y * d.y;
        cyz += d.y * d.z;
        czz += d.z * d.z;
    }
    let cov = nalgebra::Matrix3::new(cxx, cxy, cxz, cxy, cyy, cyz, cxz, cyz, czz);
    let eig = cov.symmetric_eigen();
    let mut best = 0usize;
    for i in 1..3 {
        if eig.eigenvalues[i] < eig.eigenvalues[best] {
            best = i;
        }
    }
    let mut n = eig.eigenvectors.column(best).into_owned();
    let len = n.norm();
    if !len.is_finite() || len < 1e-18 {
        return None;
    }
    n /= len;
    if n.z < 0.0 {
        n = -n;
    }
    Some(n)
}

/// Backward-compatible helper used by older call sites/tests.
pub fn cloud_to_mesh_depth(
    cloud: &PointCloud,
    keep: &KeepMask,
    depth: usize,
    task: &Task,
) -> Result<Mesh> {
    let p = MeshParams {
        poisson_depth: depth,
        algo: MeshAlgo::Poisson,
        ..Default::default()
    };
    cloud_to_mesh(cloud, keep, p, task)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_algo_matches_feature() {
        let p = MeshParams::default();
        #[cfg(feature = "kazhdan")]
        assert_eq!(p.algo, MeshAlgo::Kazhdan);
        #[cfg(not(feature = "kazhdan"))]
        assert_eq!(p.algo, MeshAlgo::Poisson);
    }

    #[test]
    fn screening_maps_documented_range() {
        let p = normalize_params(MeshParams {
            screening: 99.0,
            cg_iters: 0,
            ..Default::default()
        });
        assert_eq!(p.screening, 16.0);
        assert_eq!(p.cg_iters, 1);
    }
}
