//! Plane clip of triangle meshes with flat caps on the cut loops.
//!
//! If the input is a closed manifold, a successful cut should leave zero boundary
//! edges (watertight). Open inputs only close the new cut loops.

use crate::{
    cut::{KeepSide, Plane},
    mesh::{Face, Mesh},
    repair,
    task::Task,
};
use ahash::{AHashMap, AHashSet};
use anyhow::{Result, bail, ensure};
use glam::DVec3;

const EPS: f64 = 1e-9;

/// Clip `mesh` to the keep half-space of `plane` and cap every simple cut loop.
pub fn cut_mesh(mesh: &Mesh, plane: &Plane, keep_side: KeepSide, task: &Task) -> Result<Mesh> {
    ensure!(!mesh.faces.is_empty(), "Cannot cut an empty mesh.");
    task.set("Clipping triangles against plane", 0.0)?;

    let mut vertices: Vec<[f32; 3]> = mesh.vertices.clone();
    let mut faces: Vec<Face> = Vec::with_capacity(mesh.faces.len());
    // Intersection vertices keyed by undirected original edge.
    let mut edge_vertex: AHashMap<(u32, u32), u32> = AHashMap::new();
    // Undirected cut edges on the plane (both endpoints on-plane).
    let mut cut_edges: Vec<[u32; 2]> = Vec::new();

    let nfaces = mesh.faces.len().max(1);
    for (fi, &face) in mesh.faces.iter().enumerate() {
        if fi % 8192 == 0 {
            task.set(
                "Clipping triangles against plane",
                fi as f32 / nfaces as f32 * 0.7,
            )?;
        }
        clip_triangle(
            mesh,
            face,
            plane,
            keep_side,
            &mut vertices,
            &mut faces,
            &mut edge_vertex,
            &mut cut_edges,
        )?;
    }

    ensure!(
        !faces.is_empty(),
        "The plane would remove every triangle. Invert the keep side or move the plane."
    );
    ensure!(
        faces.len() < mesh.faces.len() || !cut_edges.is_empty(),
        "The plane does not intersect the mesh. No changes were made."
    );

    task.set("Capping cut openings", 0.75)?;
    let loops = trace_cut_loops(&cut_edges)?;
    for (li, loop_verts) in loops.iter().enumerate() {
        task.set(
            "Capping cut openings",
            0.75 + 0.2 * li as f32 / loops.len().max(1) as f32,
        )?;
        let oriented = orient_loop(&vertices, loop_verts, plane, keep_side);
        match repair::triangulate_polygon(&vertices, &oriented, false) {
            Ok(caps) => faces.extend(caps),
            Err(e) => bail!(
                "Could not cap a cut opening ({} verts): {e:#}",
                oriented.len()
            ),
        }
    }

    task.set("Compacting cut mesh", 0.96)?;
    let compact = compact_mesh(vertices, faces)?;
    task.set("Cut complete", 1.0)?;
    Ok(compact)
}

fn is_kept(d: f64, side: KeepSide) -> bool {
    match side {
        KeepSide::Positive => d >= -EPS,
        KeepSide::Negative => d <= EPS,
    }
}

fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

#[allow(clippy::too_many_arguments)]
fn clip_triangle(
    mesh: &Mesh,
    face: Face,
    plane: &Plane,
    keep_side: KeepSide,
    vertices: &mut Vec<[f32; 3]>,
    faces: &mut Vec<Face>,
    edge_vertex: &mut AHashMap<(u32, u32), u32>,
    cut_edges: &mut Vec<[u32; 2]>,
) -> Result<()> {
    let ids = face;
    let dists = [
        plane.signed_distance(mesh.point(ids[0])),
        plane.signed_distance(mesh.point(ids[1])),
        plane.signed_distance(mesh.point(ids[2])),
    ];
    let kept = [
        is_kept(dists[0], keep_side),
        is_kept(dists[1], keep_side),
        is_kept(dists[2], keep_side),
    ];
    let keep_count = kept.iter().filter(|&&k| k).count();
    if keep_count == 3 {
        faces.push(face);
        return Ok(());
    }
    if keep_count == 0 {
        return Ok(());
    }

    // Sutherland–Hodgman against the keep half-space.
    let mut poly: Vec<u32> = Vec::with_capacity(4);
    let mut on_plane_flags: Vec<bool> = Vec::with_capacity(4);
    for i in 0..3 {
        let j = (i + 1) % 3;
        let (ai, bi) = (ids[i], ids[j]);
        let (da, db) = (dists[i], dists[j]);
        let (ka, kb) = (kept[i], kept[j]);
        if ka {
            poly.push(ai);
            on_plane_flags.push(da.abs() <= EPS);
        }
        if ka != kb {
            let t = da / (da - db);
            let t = t.clamp(0.0, 1.0);
            let key = edge_key(ai, bi);
            let vid = *edge_vertex.entry(key).or_insert_with(|| {
                let pa = mesh.point(ai);
                let pb = mesh.point(bi);
                let p = pa + (pb - pa) * t;
                // Snap onto plane for numerical cleanliness.
                let p = p - plane.normal * plane.signed_distance(p);
                let id = vertices.len() as u32;
                vertices.push([p.x as f32, p.y as f32, p.z as f32]);
                id
            });
            poly.push(vid);
            on_plane_flags.push(true);
        }
    }

    ensure!(poly.len() >= 3, "Clip produced a degenerate polygon.");

    // Record consecutive on-plane edges as cut edges.
    for i in 0..poly.len() {
        let j = (i + 1) % poly.len();
        if on_plane_flags[i] && on_plane_flags[j] && poly[i] != poly[j] {
            cut_edges.push([poly[i], poly[j]]);
        }
    }

    // Fan triangulation; preserve original winding as much as possible.
    let n_orig = mesh.normal(face);
    for k in 1..poly.len() - 1 {
        let mut tri = [poly[0], poly[k], poly[k + 1]];
        if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
            continue;
        }
        let a = DVec3::from(glam::Vec3::from(vertices[tri[0] as usize]));
        let b = DVec3::from(glam::Vec3::from(vertices[tri[1] as usize]));
        let c = DVec3::from(glam::Vec3::from(vertices[tri[2] as usize]));
        let n = (b - a).cross(c - a);
        if n.length_squared() < 1e-24 {
            continue;
        }
        if n_orig.length_squared() > 1e-24 && n.dot(n_orig) < 0.0 {
            tri.swap(1, 2);
        }
        faces.push(tri);
    }
    Ok(())
}

fn trace_cut_loops(cut_edges: &[[u32; 2]]) -> Result<Vec<Vec<u32>>> {
    if cut_edges.is_empty() {
        return Ok(Vec::new());
    }
    // Build undirected adjacency; each cut edge should appear once (or twice with opposite dirs).
    let mut adj: AHashMap<u32, Vec<u32>> = AHashMap::new();
    let mut seen_undirected = AHashSet::new();
    for &[a, b] in cut_edges {
        let key = edge_key(a, b);
        if !seen_undirected.insert(key) {
            continue;
        }
        adj.entry(a).or_default().push(b);
        adj.entry(b).or_default().push(a);
    }

    let mut loops = Vec::new();
    let mut visited_edge = AHashSet::new();
    for (&start, neighbors) in &adj {
        for &first in neighbors {
            let ek = edge_key(start, first);
            if visited_edge.contains(&ek) {
                continue;
            }
            // Walk the unique degree-2 cycle.
            let mut path = vec![start];
            let mut prev = start;
            let mut cur = first;
            visited_edge.insert(ek);
            let mut closed = false;
            for _ in 0..cut_edges.len() + 2 {
                path.push(cur);
                if cur == start {
                    closed = true;
                    break;
                }
                let nexts = adj.get(&cur).cloned().unwrap_or_default();
                let Some(&nxt) = nexts.iter().find(|&&n| n != prev) else {
                    break;
                };
                let nek = edge_key(cur, nxt);
                if !visited_edge.insert(nek) && nxt != start {
                    break;
                }
                prev = cur;
                cur = nxt;
            }
            if closed && path.len() > 3 {
                // path is [start, ..., start]
                path.pop();
                if path.len() >= 3 {
                    loops.push(path);
                }
            }
        }
    }
    Ok(loops)
}

fn orient_loop(
    vertices: &[[f32; 3]],
    loop_verts: &[u32],
    plane: &Plane,
    keep_side: KeepSide,
) -> Vec<u32> {
    // Newell normal of the loop.
    let mut n = DVec3::ZERO;
    for i in 0..loop_verts.len() {
        let a = DVec3::from(glam::Vec3::from(vertices[loop_verts[i] as usize]));
        let b = DVec3::from(glam::Vec3::from(
            vertices[loop_verts[(i + 1) % loop_verts.len()] as usize],
        ));
        n += a.cross(b);
    }
    // Outward for keep-positive solid (+side) is -plane.normal.
    let want = match keep_side {
        KeepSide::Positive => -plane.normal,
        KeepSide::Negative => plane.normal,
    };
    if n.length_squared() > 1e-24 && n.dot(want) < 0.0 {
        let mut rev: Vec<_> = loop_verts.iter().rev().copied().collect();
        // rotate so first vertex unchanged optional
        rev.rotate_right(1);
        rev
    } else {
        loop_verts.to_vec()
    }
}

fn compact_mesh(vertices: Vec<[f32; 3]>, faces: Vec<Face>) -> Result<Mesh> {
    let mut used = vec![false; vertices.len()];
    for f in &faces {
        for &i in f {
            used[i as usize] = true;
        }
    }
    let mut remap = vec![u32::MAX; vertices.len()];
    let mut compact_verts = Vec::new();
    for (i, (u, v)) in used.iter().zip(vertices.iter()).enumerate() {
        if *u {
            remap[i] = compact_verts.len() as u32;
            compact_verts.push(*v);
        }
    }
    let compact_faces: Vec<Face> = faces
        .into_iter()
        .map(|f| {
            [
                remap[f[0] as usize],
                remap[f[1] as usize],
                remap[f[2] as usize],
            ]
        })
        .filter(|f| f[0] != f[1] && f[1] != f[2] && f[0] != f[2])
        .collect();
    Mesh::new(compact_verts, compact_faces)
}
