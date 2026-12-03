use crate::{
    cloud::{KeepMask, PointCloud},
    cloud_io,
    mesh::{Face, Mesh},
    repair::triangulate_polygon,
    task::Task,
};
use ahash::AHashMap;
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Read, Seek, Write},
    path::Path,
};

const BLOCK: usize = 32_768;

/// Result of opening a path that may be a triangle mesh or a point cloud.
pub enum SceneLoad {
    Mesh(Mesh),
    Cloud(PointCloud),
}

pub fn load(path: &Path, task: &Task) -> Result<Mesh> {
    task.set("Reading mesh", 0.0)?;
    let file = File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
    let size = file.metadata()?.len();
    ensure!(size > 0, "The file is empty.");
    match extension(path).as_str() {
        "stl" => load_stl(file, size, task),
        "obj" => {
            let (vertices, faces) =
                parse_obj(BufReader::with_capacity(1024 * 1024, file), size, task)?;
            Mesh::new(vertices, faces)
        }
        "3mf" => {
            drop(file);
            load_3mf(path, task)
        }
        _ => bail!("Open an STL, OBJ or 3MF file."),
    }
}

/// Open STL/OBJ/3MF/LAS/LAZ. Vertex-only OBJ files (e.g. CloudCompare exports)
/// become a point cloud instead of failing as an empty mesh.
pub fn load_scene(path: &Path, task: &Task) -> Result<SceneLoad> {
    match extension(path).as_str() {
        "las" | "laz" => Ok(SceneLoad::Cloud(load_point_cloud(path, task)?)),
        "stl" | "3mf" => Ok(SceneLoad::Mesh(load(path, task)?)),
        "obj" => {
            task.set("Reading OBJ", 0.0)?;
            let file =
                File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
            let size = file.metadata()?.len();
            ensure!(size > 0, "The file is empty.");
            let (vertices, faces) =
                parse_obj(BufReader::with_capacity(1024 * 1024, file), size, task)?;
            if faces.is_empty() {
                Ok(SceneLoad::Cloud(cloud_io::cloud_from_positions(vertices)?))
            } else {
                Ok(SceneLoad::Mesh(Mesh::new(vertices, faces)?))
            }
        }
        _ => bail!("Open an STL, OBJ, 3MF, LAS or LAZ file."),
    }
}

pub fn load_point_cloud(path: &Path, task: &Task) -> Result<PointCloud> {
    cloud_io::ensure_cloud_path(path)?;
    let meta = std::fs::metadata(path)
        .with_context(|| format!("Cannot open {}", path.display()))?;
    ensure!(meta.len() > 0, "The file is empty.");
    match extension(path).as_str() {
        "las" | "laz" => cloud_io::read_las(path, task),
        "obj" => {
            task.set("Reading OBJ points", 0.0)?;
            let file =
                File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
            let size = file.metadata()?.len();
            let (vertices, faces) =
                parse_obj(BufReader::with_capacity(1024 * 1024, file), size, task)?;
            ensure!(
                faces.is_empty(),
                "This OBJ already has triangle faces. Use --convert for mesh format conversion."
            );
            cloud_io::cloud_from_positions(vertices)
        }
        _ => bail!("Use a .las, .laz, or vertex-only .obj filename."),
    }
}

pub fn save_point_cloud(
    path: &Path,
    cloud: &PointCloud,
    keep: &KeepMask,
    task: &Task,
) -> Result<()> {
    cloud_io::ensure_las_path(path)?;
    cloud_io::write_las(path, cloud, keep, task)
}

pub fn is_point_cloud_path(path: &Path) -> bool {
    cloud_io::extension_is_las(path)
}

fn extension(path: &Path) -> String {
    path.extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase()
}

#[derive(Default)]
struct Welder {
    ids: AHashMap<[u32; 3], u32>,
    vertices: Vec<[f32; 3]>,
}
impl Welder {
    fn add(&mut self, p: [f32; 3]) -> Result<u32> {
        ensure!(
            p.iter().all(|v| v.is_finite()),
            "The mesh contains an infinite or NaN coordinate."
        );
        let key = p.map(|x| if x == 0.0 { 0 } else { x.to_bits() });
        if let Some(&id) = self.ids.get(&key) {
            return Ok(id);
        }
        let id = u32::try_from(self.vertices.len()).context("Too many vertices")?;
        self.ids.insert(key, id);
        self.vertices.push(p);
        Ok(id)
    }
}

fn load_stl(mut file: File, size: u64, task: &Task) -> Result<Mesh> {
    let mut header = [0u8; 84];
    let binary = if size >= 84 {
        file.read_exact(&mut header)?;
        let count = u32::from_le_bytes(header[80..84].try_into().unwrap()) as u64;
        (84 + count * 50 == size).then_some(count as usize)
    } else {
        None
    };
    if let Some(count) = binary {
        ensure!(count > 0, "The STL contains no triangles.");
        let mut reader = BufReader::with_capacity(BLOCK * 50, file);
        let mut welder = Welder::default();
        let mut faces = Vec::new();
        faces
            .try_reserve_exact(count)
            .context("Not enough memory for the mesh faces")?;
        let mut bytes = vec![0u8; BLOCK * 50];
        for start in (0..count).step_by(BLOCK) {
            task.set(
                "Reading binary STL · welding identical vertices",
                start as f32 / count as f32,
            )?;
            let n = BLOCK.min(count - start);
            reader.read_exact(&mut bytes[..n * 50])?;
            let points: Vec<[[f32; 3]; 3]> = bytes[..n * 50]
                .par_chunks_exact(50)
                .map(|record| {
                    std::array::from_fn(|v| {
                        std::array::from_fn(|axis| {
                            let at = 12 + v * 12 + axis * 4;
                            f32::from_le_bytes(record[at..at + 4].try_into().unwrap())
                        })
                    })
                })
                .collect();
            for triangle in points {
                faces.push([
                    welder.add(triangle[0])?,
                    welder.add(triangle[1])?,
                    welder.add(triangle[2])?,
                ]);
            }
        }
        drop(welder.ids);
        Mesh::new(welder.vertices, faces)
    } else {
        file.rewind()?;
        load_ascii_stl(BufReader::new(file), size, task)
    }
}

fn parse_xyz<'a>(mut words: impl Iterator<Item = &'a str>) -> Result<[f32; 3]> {
    let mut p = [0.0f32; 3];
    for v in &mut p {
        *v = words
            .next()
            .context("Missing coordinate")?
            .parse()
            .context("Invalid coordinate")?;
    }
    ensure!(
        p.iter().all(|v| v.is_finite()),
        "Coordinates must be finite."
    );
    Ok(p)
}

fn load_ascii_stl(mut reader: impl BufRead, size: u64, task: &Task) -> Result<Mesh> {
    let mut welder = Welder::default();
    let mut faces = Vec::new();
    let mut line = String::new();
    let mut current = Vec::with_capacity(3);
    let mut read = 0u64;
    let mut in_facet = false;
    let mut line_no = 0;
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .context("Invalid STL: binary size/count mismatch or non-UTF8 ASCII")?;
        if n == 0 {
            break;
        }
        read += n as u64;
        line_no += 1;
        if line_no % 8192 == 0 {
            task.set("Reading ASCII STL", read as f32 / size as f32)?;
        }
        let mut words = line.split_whitespace();
        match words.next() {
            Some("facet") => {
                ensure!(!in_facet, "Nested facet at line {line_no}");
                in_facet = true;
                current.clear();
            }
            Some("vertex") => {
                ensure!(
                    in_facet && current.len() < 3,
                    "Invalid STL vertex at line {line_no}"
                );
                current.push(welder.add(parse_xyz(words)?)?);
            }
            Some("endfacet") => {
                ensure!(
                    in_facet && current.len() == 3,
                    "Incomplete facet at line {line_no}"
                );
                faces.push([current[0], current[1], current[2]]);
                in_facet = false;
            }
            Some("solid" | "endsolid" | "outer" | "endloop") | None => {}
            _ => bail!("Invalid STL record at line {line_no}. Check that the file is complete."),
        }
    }
    ensure!(!in_facet, "The STL ends inside a facet.");
    drop(welder.ids);
    Mesh::new(welder.vertices, faces)
}

fn parse_obj(
    mut reader: impl BufRead,
    size: u64,
    task: &Task,
) -> Result<(Vec<[f32; 3]>, Vec<Face>)> {
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    let mut line = String::new();
    let mut read = 0u64;
    let mut line_no = 0;
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        read += n as u64;
        line_no += 1;
        if line_no % 8192 == 0 {
            task.set("Reading OBJ geometry", read as f32 / size.max(1) as f32)?;
        }
        let clean = line.split('#').next().unwrap_or("");
        let mut words = clean.split_whitespace();
        match words.next() {
            Some("v") => {
                let mut p = parse_xyz(words.by_ref()).with_context(|| format!("Line {line_no}"))?;
                let rest: Vec<_> = words.collect();
                // OBJ's optional fourth coordinate is homogeneous w. Six/seven values
                // are the common vertex-color extension; colors are intentionally ignored.
                if rest.len() == 1 {
                    let w: f32 = rest[0].parse().context("Invalid homogeneous coordinate")?;
                    ensure!(
                        w.is_finite() && w != 0.0,
                        "Invalid homogeneous w at line {line_no}"
                    );
                    p = p.map(|x| x / w);
                }
                ensure!(
                    p.iter().all(|x| x.is_finite()),
                    "Invalid vertex at line {line_no}"
                );
                ensure!(vertices.len() < u32::MAX as usize, "Too many vertices");
                vertices.push(p);
            }
            Some("f") => {
                let mut polygon = Vec::new();
                for word in words {
                    let idx: i64 = word
                        .split('/')
                        .next()
                        .unwrap_or("")
                        .parse()
                        .with_context(|| format!("Invalid face index at line {line_no}"))?;
                    let resolved = if idx < 0 {
                        vertices.len() as i64 + idx
                    } else {
                        idx - 1
                    };
                    ensure!(
                        idx != 0 && resolved >= 0 && resolved < (vertices.len() as i64),
                        "Face index outside vertex list at line {line_no}"
                    );
                    polygon.push(resolved as u32);
                    ensure!(
                        polygon.len() <= 4096,
                        "Polygon at line {line_no} exceeds 4096 vertices; triangulate it before import."
                    );
                }
                ensure!(
                    polygon.len() >= 3,
                    "Face at line {line_no} has fewer than three vertices"
                );
                if polygon.len() == 3 {
                    faces.push([polygon[0], polygon[1], polygon[2]]);
                } else {
                    faces.extend(
                        triangulate_polygon(&vertices, &polygon, false).with_context(|| {
                            format!("Cannot triangulate OBJ polygon at line {line_no}")
                        })?,
                    );
                }
            }
            _ => {} // normals, UVs, groups and material references are not mesh geometry.
        }
    }
    task.check()?;
    Ok((vertices, faces))
}

fn load_3mf(path: &Path, task: &Task) -> Result<Mesh> {
    task.set("Reading 3MF package", 0.1)?;
    let file = File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
    let models = threemf::read(file).context("Failed to read the 3MF package")?;
    ensure!(!models.is_empty(), "The 3MF package contains no models.");
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    for model in &models {
        for object in &model.resources.object {
            let Some(mesh) = object.mesh.as_ref() else {
                continue;
            };
            let base = vertices.len() as u32;
            for v in &mesh.vertices.vertex {
                ensure!(
                    v.x.is_finite() && v.y.is_finite() && v.z.is_finite(),
                    "The 3MF mesh contains non-finite coordinates."
                );
                vertices.push([v.x as f32, v.y as f32, v.z as f32]);
            }
            for t in &mesh.triangles.triangle {
                let face = [base + t.v1 as u32, base + t.v2 as u32, base + t.v3 as u32];
                ensure!(
                    face.iter().all(|&i| (i as usize) < vertices.len()),
                    "A 3MF triangle references a missing vertex."
                );
                faces.push(face);
            }
        }
    }
    task.set("Reading 3MF package", 1.0)?;
    Mesh::new(vertices, faces)
}

/// Writes to a temporary file in the destination directory and publishes only a
/// complete result. Existing files are never silently overwritten.
pub fn save(path: &Path, mesh: &Mesh, added: &[Face], task: &Task) -> Result<()> {
    task.check()?;
    ensure!(
        !path.exists(),
        "That file already exists. Choose a new name to preserve it."
    );
    let ext = extension(path);
    ensure!(
        ext == "stl" || ext == "obj" || ext == "3mf",
        "Use a .stl, .obj or .3mf filename."
    );
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    {
        let total = mesh.faces.len() + added.len();
        if ext == "3mf" {
            task.set("Writing 3MF package", 0.1)?;
            let model = threemf_mesh(mesh, added);
            threemf::write(temp.as_file(), model).context("Failed to write the 3MF package")?;
            task.set("Writing 3MF package", 1.0)?;
        } else {
            let mut w = BufWriter::with_capacity(1024 * 1024, temp.as_file_mut());
            if ext == "stl" {
                let count = u32::try_from(total).context("Too many triangles for binary STL")?;
                let mut header = [0u8; 80];
                let signature = b"Smesher repaired geometry";
                header[..signature.len()].copy_from_slice(signature);
                w.write_all(&header)?;
                w.write_all(&count.to_le_bytes())?;
                for (i, &face) in mesh.faces.iter().chain(added).enumerate() {
                    if i % BLOCK == 0 {
                        task.set("Writing binary STL", i as f32 / total as f32)?;
                    }
                    let normal = mesh.normal(face).normalize_or_zero().as_vec3().to_array();
                    for value in normal
                        .into_iter()
                        .chain(face.into_iter().flat_map(|j| mesh.vertices[j as usize]))
                    {
                        w.write_all(&value.to_le_bytes())?;
                    }
                    w.write_all(&[0, 0])?;
                }
            } else {
                writeln!(w, "# Smesher geometry export; units unchanged")?;
                for (i, p) in mesh.vertices.iter().enumerate() {
                    if i % BLOCK == 0 {
                        task.set(
                            "Writing OBJ vertices",
                            0.4 * i as f32 / mesh.vertices.len() as f32,
                        )?;
                    }
                    writeln!(w, "v {} {} {}", p[0], p[1], p[2])?;
                }
                for (i, f) in mesh.faces.iter().chain(added).enumerate() {
                    if i % BLOCK == 0 {
                        task.set("Writing OBJ faces", 0.4 + 0.6 * i as f32 / total as f32)?;
                    }
                    writeln!(w, "f {} {} {}", f[0] + 1, f[1] + 1, f[2] + 1)?;
                }
            }
            w.flush()?;
        }
    }
    task.check()?;
    temp.as_file().sync_all()?;
    temp.persist_noclobber(path)
        .map_err(|e| e.error)
        .context("Could not publish the exported file")?;
    Ok(())
}

fn threemf_mesh(mesh: &Mesh, added: &[Face]) -> threemf::Mesh {
    threemf::Mesh {
        vertices: threemf::model::Vertices {
            vertex: mesh
                .vertices
                .iter()
                .map(|p| threemf::model::Vertex {
                    x: p[0] as f64,
                    y: p[1] as f64,
                    z: p[2] as f64,
                })
                .collect(),
        },
        triangles: threemf::model::Triangles {
            triangle: mesh
                .faces
                .iter()
                .chain(added)
                .map(|f| threemf::model::Triangle {
                    v1: f[0] as usize,
                    v2: f[1] as usize,
                    v3: f[2] as usize,
                })
                .collect(),
        },
    }
}
