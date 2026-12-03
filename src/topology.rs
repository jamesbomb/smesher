use crate::{
    mesh::{Face, Mesh},
    task::Task,
};
use ahash::{AHashMap, AHashSet};
use anyhow::Result;
use rayon::prelude::*;
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct BoundaryLoop {
    pub vertices: Vec<u32>,
    pub perimeter: f64,
    pub center: [f32; 3],
    pub radius: f32,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Analysis {
    pub triangles: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub inconsistent_edges: usize,
    pub degenerate_faces: usize,
    pub components: usize,
    pub ambiguous_boundary_edges: usize,
    pub loops: Vec<BoundaryLoop>,
    #[serde(skip)]
    pub boundary: Vec<[u32; 2]>,
}

#[derive(Clone, Copy, Default)]
struct Edge {
    key: u64,
    face: u32,
    forward: bool,
}

impl Edge {
    fn new(a: u32, b: u32, face: u32) -> Self {
        Self {
            key: ((a.min(b) as u64) << 32) | a.max(b) as u64,
            face,
            forward: a < b,
        }
    }
    fn vertices(self) -> [u32; 2] {
        let a = (self.key >> 32) as u32;
        let b = self.key as u32;
        if self.forward { [a, b] } else { [b, a] }
    }
}

struct UnionFind(Vec<u32>);
impl UnionFind {
    fn root(&mut self, mut a: u32) -> u32 {
        while self.0[a as usize] != a {
            self.0[a as usize] = self.0[self.0[a as usize] as usize];
            a = self.0[a as usize];
        }
        a
    }
    fn join(&mut self, a: u32, b: u32) {
        let a = self.root(a);
        let b = self.root(b);
        if a != b {
            self.0[a.max(b) as usize] = a.min(b);
        }
    }
}

/// Compact sorted edge records avoid a heavyweight hash entry for every edge.
/// Long parallel sorts are non-interruptible; cancellation is checked around them.
pub fn analyze(mesh: &Mesh, added: &[Face], task: &Task) -> Result<Analysis> {
    task.set("Building edge topology", 0.0)?;
    let total = mesh.faces.len() + added.len();
    anyhow::ensure!(
        total <= u32::MAX as usize,
        "Too many faces for topology analysis"
    );
    let mut edges = Vec::new();
    edges.try_reserve_exact(
        total
            .checked_mul(3)
            .ok_or_else(|| anyhow::anyhow!("Mesh size overflow"))?,
    )?;
    edges.resize(total * 3, Edge::default());
    let degenerate = std::sync::atomic::AtomicUsize::new(0);
    edges.par_chunks_mut(3).enumerate().for_each(|(i, e)| {
        let f = if i < mesh.faces.len() {
            mesh.faces[i]
        } else {
            added[i - mesh.faces.len()]
        };
        if mesh.normal(f).length_squared() == 0.0 {
            degenerate.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        for k in 0..3 {
            e[k] = Edge::new(f[k], f[(k + 1) % 3], i as u32);
        }
    });
    task.set(
        "Sorting edges in parallel · cancellation after this stage",
        0.25,
    )?;
    edges.par_sort_unstable_by_key(|e| e.key);
    task.set("Inspecting connectivity", 0.6)?;
    let mut uf = UnionFind((0..total as u32).collect());
    let mut out = Analysis {
        triangles: total,
        degenerate_faces: degenerate.into_inner(),
        ..Default::default()
    };
    let mut i = 0;
    while i < edges.len() {
        if i % 32768 < 4 {
            task.set(
                "Inspecting connectivity",
                0.6 + 0.25 * i as f32 / edges.len() as f32,
            )?;
        }
        let mut end = i + 1;
        while end < edges.len() && edges[end].key == edges[i].key {
            end += 1;
        }
        match end - i {
            1 => {
                out.boundary.push(edges[i].vertices());
            }
            2 => {
                if edges[i].forward == edges[i + 1].forward {
                    out.inconsistent_edges += 1;
                }
            }
            _ => {
                out.non_manifold_edges += 1;
            }
        }
        for j in i + 1..end {
            uf.join(edges[i].face, edges[j].face);
        }
        i = end;
    }
    out.components = (0..total as u32).filter(|&j| uf.root(j) == j).count();
    drop(edges);
    drop(uf);
    out.boundary_edges = out.boundary.len();
    task.set("Tracing open boundaries", 0.9)?;
    trace_loops(mesh, &mut out, task)?;
    task.set("Analysis complete", 1.0)?;
    Ok(out)
}

fn trace_loops(mesh: &Mesh, out: &mut Analysis, task: &Task) -> Result<()> {
    let mut outgoing: AHashMap<u32, Vec<u32>> = AHashMap::new();
    let mut incoming: AHashMap<u32, usize> = AHashMap::new();
    for &[a, b] in &out.boundary {
        outgoing.entry(a).or_default().push(b);
        *incoming.entry(b).or_default() += 1;
    }
    let mut visited = AHashSet::new();
    for (i, &[start, _]) in out.boundary.iter().enumerate() {
        if i % 8192 == 0 {
            task.check()?;
        }
        if visited.contains(&start) {
            continue;
        }
        let mut path = Vec::new();
        let mut current = start;
        let mut closed = false;
        loop {
            if visited.contains(&current) {
                closed = current == start;
                break;
            }
            visited.insert(current);
            if incoming.get(&current) != Some(&1) {
                break;
            }
            let Some(next) = outgoing.get(&current).filter(|v| v.len() == 1) else {
                break;
            };
            path.push(current);
            current = next[0];
        }
        if closed && path.len() >= 3 {
            let center =
                path.iter().map(|&v| mesh.point(v)).sum::<glam::DVec3>() / path.len() as f64;
            let radius = path
                .iter()
                .map(|&v| mesh.point(v).distance(center))
                .fold(0.0f64, f64::max);
            let perimeter = path
                .iter()
                .zip(path.iter().cycle().skip(1))
                .take(path.len())
                .map(|(&a, &b)| mesh.point(a).distance(mesh.point(b)))
                .sum();
            out.loops.push(BoundaryLoop {
                vertices: path,
                perimeter,
                center: center.as_vec3().to_array(),
                radius: radius as f32,
            });
        }
    }
    out.ambiguous_boundary_edges =
        out.boundary_edges - out.loops.iter().map(|l| l.vertices.len()).sum::<usize>();
    out.loops
        .sort_by(|a, b| b.perimeter.total_cmp(&a.perimeter));
    Ok(())
}

/// Solve relative face orientation constraints on manifold edges. Each component
/// retains an arbitrary seed orientation; this does not assert an outward solid.
pub fn orient(mesh: &Mesh, added: &[Face], task: &Task) -> Result<(Mesh, usize)> {
    task.set("Building winding constraints", 0.0)?;
    let mut faces: Vec<_> = mesh.faces.iter().chain(added).copied().collect();
    anyhow::ensure!(faces.len() <= u32::MAX as usize, "Too many faces");
    let mut edges = vec![Edge::default(); faces.len() * 3];
    edges
        .par_chunks_mut(3)
        .zip(faces.par_iter())
        .enumerate()
        .for_each(|(i, (e, f))| {
            for k in 0..3 {
                e[k] = Edge::new(f[k], f[(k + 1) % 3], i as u32);
            }
        });
    task.set(
        "Sorting winding constraints · cancellation after this stage",
        0.2,
    )?;
    edges.par_sort_unstable_by_key(|e| e.key);
    task.check()?;
    struct Parity {
        parent: Vec<u32>,
        size: Vec<u32>,
        flip: Vec<bool>,
    }
    impl Parity {
        fn find(&mut self, a: u32) -> (u32, bool) {
            let p = self.parent[a as usize];
            if p != a {
                let (root, flip) = self.find(p);
                self.parent[a as usize] = root;
                self.flip[a as usize] ^= flip;
            }
            (self.parent[a as usize], self.flip[a as usize])
        }
        fn join(&mut self, a: u32, b: u32, opposite: bool) -> Result<()> {
            let (mut a, fa) = self.find(a);
            let (mut b, fb) = self.find(b);
            if a == b {
                anyhow::ensure!(
                    fa ^ fb == opposite,
                    "The surface has contradictory orientation constraints; it may be non-orientable."
                );
                return Ok(());
            }
            if self.size[a as usize] < self.size[b as usize] {
                std::mem::swap(&mut a, &mut b);
            }
            self.parent[b as usize] = a;
            self.flip[b as usize] = fa ^ fb ^ opposite;
            self.size[a as usize] += self.size[b as usize];
            Ok(())
        }
    }
    let mut parity = Parity {
        parent: (0..faces.len() as u32).collect(),
        size: vec![1; faces.len()],
        flip: vec![false; faces.len()],
    };
    let mut i = 0;
    while i < edges.len() {
        if i % 32768 < 4 {
            task.set(
                "Solving face orientation",
                0.4 + 0.5 * i as f32 / edges.len() as f32,
            )?;
        }
        let mut end = i + 1;
        while end < edges.len() && edges[end].key == edges[i].key {
            end += 1;
        }
        anyhow::ensure!(
            end - i <= 2,
            "Resolve non-manifold edges before fixing winding."
        );
        if end - i == 2 {
            parity.join(
                edges[i].face,
                edges[i + 1].face,
                edges[i].forward == edges[i + 1].forward,
            )?;
        }
        i = end;
    }
    drop(edges);
    let mut changed = 0;
    for (i, face) in faces.iter_mut().enumerate() {
        if i % 32768 == 0 {
            task.check()?;
        }
        if parity.find(i as u32).1 {
            face.swap(1, 2);
            changed += 1;
        }
    }
    Ok((Mesh::new(mesh.vertices.clone(), faces)?, changed))
}
