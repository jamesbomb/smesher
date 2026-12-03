use crate::{
    cloud::{HeaderSnapshot, KeepMask, PointCloud},
    task::Task,
};
use anyhow::{Context, Result, bail, ensure};
use glam::DVec3;
use las::{Builder, Color, Point, Reader, Writer, point::Format};
use std::path::Path;

const BLOCK: usize = 65_536;

pub fn read_las(path: &Path, task: &Task) -> Result<PointCloud> {
    task.set("Reading LAS / LAZ", 0.0)?;
    let mut reader = Reader::from_path(path)
        .with_context(|| format!("Cannot open point cloud {}", path.display()))?;
    let header = reader.header().clone();
    let n = header.number_of_points() as usize;
    ensure!(n > 0, "The file contains no points.");
    ensure!(
        n <= u32::MAX as usize,
        "This point cloud exceeds the 32-bit point limit."
    );

    let mut absolutes = Vec::with_capacity(n);
    let mut colors = Vec::with_capacity(n);
    let mut intensity = Vec::with_capacity(n);
    let mut has_color = false;
    let mut has_intensity = false;
    let mut loaded = 0usize;

    loop {
        let pd = reader
            .read_points(BLOCK as u64)
            .context("Failed while reading LAS points")?;
        if pd.is_empty() {
            break;
        }
        task.set("Reading LAS / LAZ", loaded as f32 / n.max(1) as f32)?;
        for wrapped in pd.points() {
            let point = wrapped.context("Failed to decode a LAS point")?;
            ensure!(
                point.x.is_finite() && point.y.is_finite() && point.z.is_finite(),
                "The point cloud contains non-finite coordinates."
            );
            absolutes.push([point.x, point.y, point.z]);
            if let Some(c) = point.color {
                has_color = true;
                colors.push([
                    (c.red / 256).min(255) as u8,
                    (c.green / 256).min(255) as u8,
                    (c.blue / 256).min(255) as u8,
                ]);
            } else {
                colors.push([180, 190, 200]);
            }
            if point.intensity > 0 {
                has_intensity = true;
            }
            intensity.push(point.intensity);
            loaded += 1;
        }
    }
    ensure!(!absolutes.is_empty(), "The file contains no points.");

    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    for &[x, y, z] in &absolutes {
        let p = DVec3::new(x, y, z);
        min = min.min(p);
        max = max.max(p);
    }
    let origin = (min + max) * 0.5;
    let offsets: Vec<[f32; 3]> = absolutes
        .iter()
        .map(|&[x, y, z]| {
            [
                (x - origin.x) as f32,
                (y - origin.y) as f32,
                (z - origin.z) as f32,
            ]
        })
        .collect();

    let transforms = header.transforms();
    let snapshot = HeaderSnapshot {
        point_format_id: header.point_format().to_u8().unwrap_or(0),
        scale: [transforms.x.scale, transforms.y.scale, transforms.z.scale],
        offset: [
            transforms.x.offset,
            transforms.y.offset,
            transforms.z.offset,
        ],
    };

    task.set("Reading LAS / LAZ", 1.0)?;
    PointCloud::new(
        origin.to_array(),
        offsets,
        if has_color { Some(colors) } else { None },
        if has_intensity {
            Some(intensity)
        } else {
            None
        },
        snapshot,
    )
}

pub fn write_las(path: &Path, cloud: &PointCloud, keep: &KeepMask, task: &Task) -> Result<()> {
    ensure!(keep.len() == cloud.len(), "Keep mask length mismatch.");
    let kept = keep.count_ones();
    ensure!(kept > 0, "No points remain to export.");
    ensure!(
        !path.exists(),
        "That file already exists. Choose a new name to preserve it."
    );

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    let mut builder = Builder::default();
    builder.point_format = Format::new(if cloud.colors.is_some() { 2 } else { 0 })
        .unwrap_or_else(|_| Format::new(0).unwrap());
    builder.transforms.x.scale = cloud.header.scale[0].abs().max(1e-9);
    builder.transforms.y.scale = cloud.header.scale[1].abs().max(1e-9);
    builder.transforms.z.scale = cloud.header.scale[2].abs().max(1e-9);
    builder.transforms.x.offset = cloud.header.offset[0];
    builder.transforms.y.offset = cloud.header.offset[1];
    builder.transforms.z.offset = cloud.header.offset[2];
    let header = builder
        .into_header()
        .context("Cannot build LAS header for export")?;

    let tmp = tempfile::NamedTempFile::new_in(parent)
        .context("Cannot create a temporary export file")?;
    {
        let mut writer =
            Writer::from_path(tmp.path(), header).context("Cannot open LAS/LAZ writer")?;
        let total = kept.max(1);
        let mut written = 0usize;
        for i in 0..cloud.len() {
            if !keep.get(i) {
                continue;
            }
            if written.is_multiple_of(BLOCK) {
                task.set("Writing point cloud", written as f32 / total as f32)?;
            }
            let p = cloud.absolute(i);
            let mut point = Point {
                x: p.x,
                y: p.y,
                z: p.z,
                ..Point::default()
            };
            if let Some(intensity) = &cloud.intensity {
                point.intensity = intensity[i];
            }
            if let Some(colors) = &cloud.colors {
                let c = colors[i];
                point.color = Some(Color {
                    red: u16::from(c[0]) * 256,
                    green: u16::from(c[1]) * 256,
                    blue: u16::from(c[2]) * 256,
                });
            }
            writer
                .write_point(point)
                .context("Failed while writing a point")?;
            written += 1;
        }
        writer.close().context("Failed to finalize the LAS file")?;
        task.set("Writing point cloud", 1.0)?;
    }
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(path)
        .map_err(|e| e.error)
        .context("Could not publish the exported point cloud")?;
    Ok(())
}

pub fn extension_is_cloud(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| {
            e.eq_ignore_ascii_case("las")
                || e.eq_ignore_ascii_case("laz")
                || e.eq_ignore_ascii_case("obj")
        })
}

pub fn extension_is_las(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("las") || e.eq_ignore_ascii_case("laz"))
}

pub fn ensure_cloud_path(path: &Path) -> Result<()> {
    if extension_is_cloud(path) {
        Ok(())
    } else {
        bail!("Use a .las, .laz, or vertex-only .obj filename.")
    }
}

pub fn ensure_las_path(path: &Path) -> Result<()> {
    if extension_is_las(path) {
        Ok(())
    } else {
        bail!("Use a .las or .laz filename.")
    }
}

/// Build a point cloud from absolute XYZ samples (e.g. OBJ `v` lines with no faces).
pub fn cloud_from_positions(vertices: Vec<[f32; 3]>) -> Result<PointCloud> {
    ensure!(!vertices.is_empty(), "The file contains no points.");
    ensure!(
        vertices.len() <= u32::MAX as usize,
        "This point cloud exceeds the 32-bit point limit."
    );
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    for p in &vertices {
        ensure!(
            p.iter().all(|v| v.is_finite()),
            "The point cloud contains non-finite coordinates."
        );
        let v = DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
        min = min.min(v);
        max = max.max(v);
    }
    let origin = (min + max) * 0.5;
    let offsets: Vec<[f32; 3]> = vertices
        .iter()
        .map(|p| {
            [
                (f64::from(p[0]) - origin.x) as f32,
                (f64::from(p[1]) - origin.y) as f32,
                (f64::from(p[2]) - origin.z) as f32,
            ]
        })
        .collect();
    PointCloud::new(
        origin.to_array(),
        offsets,
        None,
        None,
        HeaderSnapshot::default(),
    )
}
