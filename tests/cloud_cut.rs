use glam::DVec3;
use meshfixer::{
    cloud::{self, KeepMask},
    cut::{self, KeepSide, Plane},
    io,
    task::Task,
};
use std::path::PathBuf;

#[test]
fn classify_keeps_positive_half_including_plane() {
    let cloud = cloud::demo();
    let keep = KeepMask::all(cloud.len());
    let plane = Plane::through_point_normal(cloud.bounds.center(), DVec3::Z).unwrap();
    let task = Task::default();
    let (mask, stats) =
        cut::classify_mask(&cloud, &keep, &plane, KeepSide::Positive, 1e-9, &task).unwrap();
    assert!(stats.keep > 0);
    assert!(stats.remove > 0);
    assert_eq!(stats.keep + stats.remove, cloud.len());
    // Center-ish points near the plane should be kept on the positive side rule.
    let on_plane_kept = (0..cloud.len())
        .filter(|&i| {
            let d = plane.signed_distance(cloud.absolute(i)).abs();
            d <= 1e-6 && mask.get(i)
        })
        .count();
    assert_eq!(on_plane_kept, stats.on_plane);
}

#[test]
fn apply_mask_reduces_kept_count() {
    let cloud = cloud::demo();
    let keep = KeepMask::all(cloud.len());
    let plane = Plane::through_point_normal(cloud.bounds.center(), DVec3::Z).unwrap();
    let task = Task::default();
    let (classified, stats) =
        cut::classify_mask(&cloud, &keep, &plane, KeepSide::Negative, 1e-9, &task).unwrap();
    let next = cut::apply_mask(&keep, &classified);
    assert_eq!(next.count_ones(), stats.keep);
    assert!(next.count_ones() < cloud.len());
}

#[test]
fn las_round_trip_preserves_kept_subset() {
    let cloud = cloud::demo();
    let keep_all = KeepMask::all(cloud.len());
    let mut keep_half = KeepMask::all(cloud.len());
    for i in 0..cloud.len() {
        if i % 2 == 1 {
            keep_half.set(i, false);
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("roundtrip.las");
    let task = Task::default();
    io::save_point_cloud(&path, &cloud, &keep_half, &task).unwrap();
    let loaded = io::load_point_cloud(&path, &task).unwrap();
    assert_eq!(loaded.len(), keep_half.count_ones());
    assert!(path.exists());
    // Writing again to same path must refuse overwrite.
    let err = io::save_point_cloud(&path, &cloud, &keep_all, &task).unwrap_err();
    assert!(err.to_string().contains("already exists"));
    let _ = PathBuf::from(".");
}
