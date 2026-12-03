use crate::{
    mesh::{Face, Mesh},
    task::Task,
};
use ahash::{AHashMap, AHashSet};
use anyhow::{Result, ensure};
use glam::{DVec2, DVec3, Vec3};

/// Conservative planar cap. Concave simple polygons are supported; crossed,
/// collapsed and substantially non-planar loops require a different repair.
pub fn triangulate_polygon(
    vertices: &[[f32; 3]],
    polygon: &[u32],
    strict_planar: bool,
) -> Result<Vec<Face>> {
    ensure!(
        (3..=4096).contains(&polygon.len()),
        "Caps support 3–4096 boundary vertices."
    );
    let unique: AHashSet<_> = polygon.iter().collect();
    ensure!(
        unique.len() == polygon.len(),
        "The boundary repeats a vertex."
    );
    let origin = DVec3::from(Vec3::from(vertices[polygon[0] as usize]));
    let points: Vec<_> = polygon
        .iter()
        .map(|&i| DVec3::from(Vec3::from(vertices[i as usize])) - origin)
        .collect();
    let scale = points.iter().map(|p| p.length()).fold(0.0f64, f64::max);
    ensure!(scale > 0.0, "The boundary has no area.");
    let normal = points
        .iter()
        .zip(points.iter().cycle().skip(1))
        .take(points.len())
        .fold(DVec3::ZERO, |n, (a, b)| n + a.cross(*b));
    ensure!(
        normal.length() > scale * scale * 1e-12,
        "The boundary is collapsed or self-crossing."
    );
    let normal = normal.normalize();
    if strict_planar {
        ensure!(
            points.iter().all(|p| p.dot(normal).abs() <= scale * 0.01),
            "This opening is not planar enough for a safe flat cap (1% tolerance)."
        );
    }
    let axis = if normal.x.abs() > normal.y.abs() && normal.x.abs() > normal.z.abs() {
        0
    } else if normal.y.abs() > normal.z.abs() {
        1
    } else {
        2
    };
    let p2: Vec<_> = points.iter().map(|p|match axis { 0=>DVec2::new(p.y,p.z), 1=>DVec2::new(p.x,p.z), _=>DVec2::new(p.x,p.y) }/scale).collect();
    for i in 0..p2.len() {
        let next = (i + 1) % p2.len();
        ensure!(
            p2[i].distance(p2[next]) > 1e-12,
            "The boundary has a zero-length edge."
        );
        for j in i + 1..p2.len() {
            let jnext = (j + 1) % p2.len();
            if j == next || jnext == i {
                continue;
            }
            ensure!(
                !intersects(p2[i], p2[next], p2[j], p2[jnext]),
                "The projected boundary crosses or touches itself."
            );
        }
    }
    let flat: Vec<_> = p2.iter().flat_map(|p| [p.x, p.y]).collect();
    let indices = earcutr::earcut(&flat, &[], 2)
        .map_err(|e| anyhow::anyhow!("Triangulation failed: {e:?}"))?;
    ensure!(
        indices.len() == (polygon.len() - 2) * 3,
        "Could not triangulate the whole boundary."
    );
    let mut faces = Vec::with_capacity(indices.len() / 3);
    for &[i0, i1, i2] in indices.as_chunks::<3>().0 {
        let n = (points[i1] - points[i0]).cross(points[i2] - points[i0]);
        ensure!(
            n.length() > scale * scale * 1e-14,
            "Triangulation would create a degenerate triangle."
        );
        let mut face = [polygon[i0], polygon[i1], polygon[i2]];
        if n.dot(normal) < 0.0 {
            face.swap(1, 2);
        }
        faces.push(face);
    }
    Ok(faces)
}

fn intersects(a: DVec2, b: DVec2, c: DVec2, d: DVec2) -> bool {
    let orient = |p: DVec2, q: DVec2, r: DVec2| (q - p).perp_dot(r - p);
    let vals = [
        orient(a, b, c),
        orient(a, b, d),
        orient(c, d, a),
        orient(c, d, b),
    ];
    if vals[0] * vals[1] < -1e-24 && vals[2] * vals[3] < -1e-24 {
        return true;
    }
    let on = |p: DVec2, q: DVec2, r: DVec2| {
        r.x >= p.x.min(q.x) - 1e-12
            && r.x <= p.x.max(q.x) + 1e-12
            && r.y >= p.y.min(q.y) - 1e-12
            && r.y <= p.y.max(q.y) + 1e-12
    };
    (vals[0].abs() < 1e-12 && on(a, b, c))
        || (vals[1].abs() < 1e-12 && on(a, b, d))
        || (vals[2].abs() < 1e-12 && on(c, d, a))
        || (vals[3].abs() < 1e-12 && on(c, d, b))
}

pub fn cap(mesh: &Mesh, boundary: &[u32]) -> Result<Vec<Face>> {
    let reversed: Vec<_> = boundary.iter().rev().copied().collect();
    triangulate_polygon(&mesh.vertices, &reversed, true)
}

#[derive(Default, Debug)]
pub struct CleanupStats {
    pub welded: usize,
    pub degenerate: usize,
    pub duplicate: usize,
}

pub fn clean(mesh: &Mesh, added: &[Face], task: &Task) -> Result<(Mesh, CleanupStats)> {
    task.set("Welding exactly coincident vertices", 0.0)?;
    let mut stats = CleanupStats::default();
    let mut ids = AHashMap::new();
    let mut remap = Vec::with_capacity(mesh.vertices.len());
    let mut vertices = Vec::new();
    for (i, &p) in mesh.vertices.iter().enumerate() {
        if i % 32768 == 0 {
            task.set(
                "Welding exactly coincident vertices",
                0.4 * i as f32 / mesh.vertices.len() as f32,
            )?;
        }
        let key = p.map(|x| if x == 0.0 { 0 } else { x.to_bits() });
        let id = *ids.entry(key).or_insert_with(|| {
            vertices.push(p);
            (vertices.len() - 1) as u32
        });
        remap.push(id);
    }
    stats.welded = mesh.vertices.len() - vertices.len();
    drop(ids);
    let mut seen = AHashSet::new();
    let mut faces = Vec::new();
    let total = mesh.faces.len() + added.len();
    for (i, f) in mesh.faces.iter().chain(added).enumerate() {
        if i % 32768 == 0 {
            task.set(
                "Removing zero-area and duplicate faces",
                0.4 + 0.6 * i as f32 / total as f32,
            )?;
        }
        if mesh.normal(*f).length_squared() == 0.0 {
            stats.degenerate += 1;
            continue;
        }
        let mapped = f.map(|j| remap[j as usize]);
        let mut key = mapped;
        key.sort_unstable();
        if !seen.insert(key) {
            stats.duplicate += 1;
            continue;
        }
        faces.push(mapped);
    }
    Ok((Mesh::new(vertices, faces)?, stats))
}
