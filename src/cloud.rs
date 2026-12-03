use crate::mesh::Bounds;
use anyhow::{Result, ensure};
use glam::DVec3;

#[derive(Clone, Debug, Default)]
pub struct HeaderSnapshot {
    pub point_format_id: u8,
    pub scale: [f64; 3],
    pub offset: [f64; 3],
}

#[derive(Debug, Clone)]
pub struct PointCloud {
    /// Survey / file origin (typically bbox center). Absolute = origin + offset.
    pub origin: [f64; 3],
    pub offsets: Vec<[f32; 3]>,
    pub colors: Option<Vec<[u8; 3]>>,
    pub intensity: Option<Vec<u16>>,
    pub bounds: Bounds,
    pub header: HeaderSnapshot,
}

impl PointCloud {
    pub fn new(
        origin: [f64; 3],
        offsets: Vec<[f32; 3]>,
        colors: Option<Vec<[u8; 3]>>,
        intensity: Option<Vec<u16>>,
        header: HeaderSnapshot,
    ) -> Result<Self> {
        ensure!(!offsets.is_empty(), "The file contains no points.");
        ensure!(
            offsets.len() <= u32::MAX as usize,
            "This point cloud exceeds the 32-bit point limit."
        );
        ensure!(
            offsets.iter().flatten().all(|v| v.is_finite()),
            "The point cloud contains non-finite coordinates."
        );
        if let Some(colors) = &colors {
            ensure!(
                colors.len() == offsets.len(),
                "RGB channel length does not match the point count."
            );
        }
        if let Some(intensity) = &intensity {
            ensure!(
                intensity.len() == offsets.len(),
                "Intensity channel length does not match the point count."
            );
        }
        let positions: Vec<[f32; 3]> = offsets
            .iter()
            .map(|&o| {
                [
                    (origin[0] + o[0] as f64) as f32,
                    (origin[1] + o[1] as f64) as f32,
                    (origin[2] + o[2] as f64) as f32,
                ]
            })
            .collect();
        let bounds = Bounds::from_vertices(&positions);
        Ok(Self {
            origin,
            offsets,
            colors,
            intensity,
            bounds,
            header,
        })
    }

    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    pub fn absolute(&self, i: usize) -> DVec3 {
        let o = self.offsets[i];
        DVec3::new(
            self.origin[0] + o[0] as f64,
            self.origin[1] + o[1] as f64,
            self.origin[2] + o[2] as f64,
        )
    }

    /// Display position in the same normalized space as mesh vertices.
    pub fn display(&self, i: usize) -> [f32; 3] {
        let p = self.absolute(i);
        ((p - self.bounds.center()) / self.bounds.radius())
            .as_vec3()
            .to_array()
    }

    pub fn bytes(&self) -> usize {
        let mut n = self.offsets.len() * 12 + 24;
        if let Some(c) = &self.colors {
            n += c.len() * 3;
        }
        if let Some(i) = &self.intensity {
            n += i.len() * 2;
        }
        n
    }
}

#[derive(Debug, Clone)]
pub struct KeepMask {
    bits: Vec<u64>,
    len: usize,
}

impl KeepMask {
    pub fn all(len: usize) -> Self {
        let words = len.div_ceil(64);
        let mut bits = vec![u64::MAX; words];
        if !len.is_multiple_of(64) {
            let valid = len % 64;
            bits[words - 1] = (1u64 << valid) - 1;
        }
        if len == 0 {
            bits.clear();
        }
        Self { bits, len }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, i: usize) -> bool {
        debug_assert!(i < self.len);
        (self.bits[i / 64] >> (i % 64)) & 1 == 1
    }

    pub fn set(&mut self, i: usize, keep: bool) {
        let word = i / 64;
        let bit = i % 64;
        if keep {
            self.bits[word] |= 1u64 << bit;
        } else {
            self.bits[word] &= !(1u64 << bit);
        }
    }

    pub fn count_ones(&self) -> usize {
        if self.len == 0 {
            return 0;
        }
        let full = self.len / 64;
        let mut n = self.bits[..full]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum();
        let rem = self.len % 64;
        if rem != 0 {
            let mask = (1u64 << rem) - 1;
            n += (self.bits[full] & mask).count_ones() as usize;
        }
        n
    }

    pub fn and_with(&self, other: &KeepMask) -> KeepMask {
        assert_eq!(self.len, other.len);
        let bits = self
            .bits
            .iter()
            .zip(&other.bits)
            .map(|(a, b)| a & b)
            .collect();
        KeepMask {
            bits,
            len: self.len,
        }
    }
}

/// Small synthetic cloud for UI / tests (no LAS required).
pub fn demo() -> PointCloud {
    let mut offsets = Vec::new();
    for z in 0..20 {
        for y in 0..40 {
            for x in 0..40 {
                offsets.push([
                    x as f32 * 0.05 - 1.0,
                    y as f32 * 0.05 - 1.0,
                    z as f32 * 0.04 - 0.4,
                ]);
            }
        }
    }
    PointCloud::new(
        [100_000.0, 200_000.0, 50.0],
        offsets,
        None,
        None,
        HeaderSnapshot {
            point_format_id: 0,
            scale: [0.001, 0.001, 0.001],
            offset: [100_000.0, 200_000.0, 50.0],
        },
    )
    .unwrap()
}
