//! Generate a tessellated cube with one missing cell, without retaining its mesh.
//! cargo run --release --example generate_benchmark -- 300 /tmp/mesh-300.stl
use std::{
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::PathBuf,
};
fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mb: f64 = args
        .first()
        .ok_or_else(|| anyhow::anyhow!("Supply size in decimal MB and output path"))?
        .parse()?;
    anyhow::ensure!(
        (1.0..=2000.0).contains(&mb),
        "Size must be between 1 and 2000 MB"
    );
    let path = PathBuf::from(
        args.get(1)
            .ok_or_else(|| anyhow::anyhow!("Supply output path"))?,
    );
    let n = (mb * 1e6 / 600.0).sqrt().ceil() as u32;
    let count = 12 * n * n - 2;
    let mut w = BufWriter::with_capacity(
        1024 * 1024,
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)?,
    );
    w.write_all(&[0u8; 80])?;
    w.write_all(&count.to_le_bytes())?;
    // constant axis, value, first varying axis, second varying axis; cross(u,v) is outward.
    for (side, (fixed, value, u, v)) in [
        (2, -1., 1, 0),
        (2, 1., 0, 1),
        (1, -1., 0, 2),
        (1, 1., 2, 0),
        (0, -1., 2, 1),
        (0, 1., 1, 2),
    ]
    .into_iter()
    .enumerate()
    {
        for i in 0..n {
            for j in 0..n {
                if side == 1 && i == n / 2 && j == n / 2 {
                    continue;
                }
                let point = |a: u32, b: u32| {
                    let mut p = [0f32; 3];
                    p[fixed] = value;
                    p[u] = -1. + 2. * a as f32 / n as f32;
                    p[v] = -1. + 2. * b as f32 / n as f32;
                    p
                };
                let a = point(i, j);
                let b = point(i + 1, j);
                let c = point(i + 1, j + 1);
                let d = point(i, j + 1);
                for f in [[a, b, c], [a, c, d]] {
                    let mut bytes = [0u8; 50];
                    for (at, x) in f.into_iter().flatten().enumerate() {
                        bytes[12 + at * 4..16 + at * 4].copy_from_slice(&x.to_le_bytes());
                    }
                    w.write_all(&bytes)?;
                }
            }
        }
    }
    w.flush()?;
    println!(
        "{} triangles · {:.2} MB · {}",
        count,
        (84 + count as u64 * 50) as f64 / 1e6,
        path.display()
    );
    Ok(())
}
