use meshfixer::{
    compute, io,
    mesh::{self, Mesh},
    repair,
    task::Task,
    topology,
};
use std::fs;

fn cube() -> Mesh {
    Mesh::new(
        vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [1., 1., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [1., 0., 1.],
            [1., 1., 1.],
            [0., 1., 1.],
        ],
        vec![
            [0, 2, 1],
            [0, 3, 2],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
    )
    .unwrap()
}

#[test]
fn capped_cube_is_consistent_closed_and_has_expected_volume() {
    let m = cube();
    let t = Task::default();
    let before = topology::analyze(&m, &[], &t).unwrap();
    assert_eq!(before.boundary_edges, 4);
    assert_eq!(before.loops.len(), 1);
    assert_eq!(before.components, 1);
    let cap = repair::cap(&m, &before.loops[0].vertices).unwrap();
    assert_eq!(cap.len(), 2);
    let after = topology::analyze(&m, &cap, &t).unwrap();
    assert_eq!(after.boundary_edges, 0);
    assert_eq!(after.inconsistent_edges, 0);
    assert_eq!(after.non_manifold_edges, 0);
    let metrics = compute::cpu(&m, &cap, &t).unwrap();
    assert!((metrics.surface_area - 6.).abs() < 1e-10);
    assert!((metrics.signed_volume - 1.).abs() < 1e-10);
}

#[test]
fn full_stl_and_obj_round_trip_preserves_repair() {
    let dir = tempfile::tempdir().unwrap();
    let m = cube();
    let t = Task::default();
    let a = topology::analyze(&m, &[], &t).unwrap();
    let cap = repair::cap(&m, &a.loops[0].vertices).unwrap();
    for ext in ["stl", "obj"] {
        let p = dir.path().join(format!("repaired.{ext}"));
        io::save(&p, &m, &cap, &t).unwrap();
        let read = io::load(&p, &t).unwrap();
        assert_eq!(read.faces.len(), 12);
        let a = topology::analyze(&read, &[], &t).unwrap();
        assert_eq!(a.boundary_edges, 0);
        assert_eq!(a.inconsistent_edges, 0);
    }
}

#[test]
fn export_3mf_writes_all_triangles_and_rejects_overwrite() {
    let dir = tempfile::tempdir().unwrap();
    let m = cube();
    let t = Task::default();
    let a = topology::analyze(&m, &[], &t).unwrap();
    let cap = repair::cap(&m, &a.loops[0].vertices).unwrap();
    let p = dir.path().join("repaired.3mf");
    io::save(&p, &m, &cap, &t).unwrap();
    assert!(p.exists());
    let file = std::fs::File::open(&p).unwrap();
    let models = threemf::read(file).expect("3MF should be readable");
    assert_eq!(models.len(), 1);
    let mesh = models[0]
        .resources
        .object
        .iter()
        .find_map(|o| o.mesh.as_ref())
        .expect("3MF object should contain a mesh");
    assert_eq!(mesh.vertices.vertex.len(), m.vertices.len());
    assert_eq!(mesh.triangles.triangle.len(), m.faces.len() + cap.len());
    assert_eq!(mesh.triangles.triangle.len(), 12);
    let err = io::save(&p, &m, &[], &t).unwrap_err();
    assert!(err.to_string().contains("already exists"));
}

#[test]
fn obj_and_3mf_open_after_export() {
    let dir = tempfile::tempdir().unwrap();
    let m = cube();
    let t = Task::default();
    let a = topology::analyze(&m, &[], &t).unwrap();
    let cap = repair::cap(&m, &a.loops[0].vertices).unwrap();
    for ext in ["obj", "3mf", "stl"] {
        let p = dir.path().join(format!("roundtrip.{ext}"));
        io::save(&p, &m, &cap, &t).unwrap();
        let read = io::load(&p, &t).unwrap();
        assert_eq!(read.faces.len(), 12, "failed for .{ext}");
        let analysis = topology::analyze(&read, &[], &t).unwrap();
        assert_eq!(analysis.boundary_edges, 0, "failed for .{ext}");
    }
}

#[test]
fn concave_cap_has_correct_area_and_rejects_crossed_and_nonplanar() {
    let v = vec![
        [0., 0., 0.],
        [2., 0., 0.],
        [2., 1., 0.],
        [1., 1., 0.],
        [1., 2., 0.],
        [0., 2., 0.],
    ];
    let faces = repair::triangulate_polygon(&v, &[0, 1, 2, 3, 4, 5], true).unwrap();
    assert_eq!(faces.len(), 4);
    let m = Mesh::new(v.clone(), faces).unwrap();
    assert!(
        (compute::cpu(&m, &[], &Task::default())
            .unwrap()
            .surface_area
            - 3.)
            .abs()
            < 1e-10
    );
    assert!(repair::triangulate_polygon(&v, &[0, 2, 1, 5], true).is_err());
    let v = vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.5], [0., 1., 0.]];
    assert!(repair::triangulate_polygon(&v, &[0, 1, 2, 3], true).is_err());
}

#[test]
fn obj_negative_indices_concave_ngons_and_comments() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("input.obj");
    fs::write(&p,"v 0 0 0\nv 2 0 0\nv 2 1 0\nv 1 1 0\nv 1 2 0\nv 0 2 0\nf -6/1/1 -5/2/1 -4/3/1 -3/4/1 -2/5/1 -1/6/1 # concave\n").unwrap();
    let m = io::load(&p, &Task::default()).unwrap();
    assert_eq!(m.faces.len(), 4);
    assert!(
        (compute::cpu(&m, &[], &Task::default())
            .unwrap()
            .surface_area
            - 3.)
            .abs()
            < 1e-10
    );
}

#[test]
fn invalid_obj_and_stl_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    for (name, data) in [
        ("bad.obj", "v 0 0 0\nf 0 2 3\n"),
        ("nan.obj", "v NaN 0 0\nf 1 1 1\n"),
        (
            "bad.stl",
            "solid x\nfacet normal 0 0 1\nvertex 0 0 0\nendfacet\nendsolid\n",
        ),
    ] {
        let p = dir.path().join(name);
        fs::write(&p, data).unwrap();
        assert!(io::load(&p, &Task::default()).is_err());
    }
}

#[test]
fn ascii_stl_welds_signed_zero_and_binary_solid_header_is_supported() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("ascii.stl");
    fs::write(&p,"solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nfacet normal 0 0 1\nouter loop\nvertex -0 0 0\nvertex 0 1 0\nvertex -1 0 0\nendloop\nendfacet\nendsolid x\n").unwrap();
    let m = io::load(&p, &Task::default()).unwrap();
    assert_eq!(m.vertices.len(), 4);
    let b = dir.path().join("binary.stl");
    io::save(&b, &m, &[], &Task::default()).unwrap();
    let mut bytes = fs::read(&b).unwrap();
    bytes[..5].copy_from_slice(b"solid");
    fs::write(&b, bytes).unwrap();
    assert_eq!(io::load(&b, &Task::default()).unwrap().faces.len(), 2);
}

#[test]
fn cancelling_export_leaves_no_file_and_existing_output_is_preserved() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("output.stl");
    let task = Task::default();
    task.cancel();
    assert!(io::save(&p, &cube(), &[], &task).is_err());
    assert!(!p.exists());
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    fs::write(&p, b"keep me").unwrap();
    assert!(io::save(&p, &cube(), &[], &Task::default()).is_err());
    assert_eq!(fs::read(&p).unwrap(), b"keep me");
}

#[test]
fn cleanup_removes_exact_duplicates_and_zero_area_faces() {
    let mut m = cube();
    m.vertices.push(m.vertices[0]);
    m.faces.push([8, 2, 1]);
    m.faces.push([0, 0, 1]);
    let (clean, stats) = repair::clean(&m, &[], &Task::default()).unwrap();
    assert_eq!(stats.welded, 1);
    assert_eq!(stats.duplicate, 1);
    assert_eq!(stats.degenerate, 1);
    assert_eq!(clean.faces.len(), 10);
}

#[test]
fn non_manifold_edges_and_winding_conflicts_are_detected() {
    let m = Mesh::new(
        vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [0., -1., 0.],
            [0., 0., 1.],
        ],
        vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]],
    )
    .unwrap();
    let a = topology::analyze(&m, &[], &Task::default()).unwrap();
    assert_eq!(a.non_manifold_edges, 1);
    assert!(a.ambiguous_boundary_edges > 0);
    let mut m = cube();
    m.faces[0].swap(1, 2);
    assert!(
        topology::analyze(&m, &[], &Task::default())
            .unwrap()
            .inconsistent_edges
            > 0
    );
}

#[test]
fn practice_part_caps_without_degenerate_faces() {
    let m = mesh::demo();
    let t = Task::default();
    let a = topology::analyze(&m, &[], &t).unwrap();
    assert_eq!(a.loops.len(), 1);
    let faces = repair::cap(&m, &a.loops[0].vertices).unwrap();
    let a = topology::analyze(&m, &faces, &t).unwrap();
    assert_eq!(a.boundary_edges, 0);
    assert_eq!(a.degenerate_faces, 0);
    assert_eq!(a.inconsistent_edges, 0);
}

#[test]
fn cancelled_load_and_analysis_stop() {
    let t = Task::default();
    t.cancel();
    assert!(topology::analyze(&cube(), &[], &t).is_err());
    assert!(compute::cpu(&cube(), &[], &t).is_err());
}

#[test]
fn separated_shells_are_counted() {
    let mut m = cube();
    let n = m.vertices.len() as u32;
    m.vertices.extend(
        m.vertices
            .clone()
            .into_iter()
            .map(|p| [p[0] + 5., p[1], p[2]]),
    );
    m.faces
        .extend(m.faces.clone().into_iter().map(|f| f.map(|i| i + n)));
    let a = topology::analyze(&m, &[], &Task::default()).unwrap();
    assert_eq!(a.components, 2);
    assert_eq!(a.loops.len(), 2);
}

#[test]
fn winding_repair_satisfies_all_adjacent_faces() {
    let mut m = cube();
    m.faces[2].swap(1, 2);
    m.faces[7].swap(1, 2);
    let task = Task::default();
    assert!(
        topology::analyze(&m, &[], &task)
            .unwrap()
            .inconsistent_edges
            > 0
    );
    let (fixed, count) = topology::orient(&m, &[], &task).unwrap();
    assert!(count > 0);
    let after = topology::analyze(&fixed, &[], &task).unwrap();
    assert_eq!(after.inconsistent_edges, 0);
    assert_eq!(after.loops.len(), 1);
    let cap = repair::cap(&fixed, &after.loops[0].vertices).unwrap();
    assert_eq!(
        topology::analyze(&fixed, &cap, &task)
            .unwrap()
            .boundary_edges,
        0
    );
}

#[test]
#[ignore = "Requires a real Metal / Vulkan / DX12 or CUDA device; run explicitly on target hardware"]
fn gpu_matches_cpu_for_multiple_batches() {
    let mut m = cube();
    let f = m.faces.clone();
    m.faces = (0..7000).flat_map(|_| f.iter().copied()).collect();
    let t = Task::default();
    let gpu = compute::Gpu::headless().unwrap();
    let cpu = compute::cpu(&m, &[], &t).unwrap();
    let gpu = compute::measure(&m, &[], Some(&gpu), &t).unwrap();
    assert!(!gpu.backend.starts_with("CPU"));
    assert!((gpu.surface_area - cpu.surface_area).abs() / cpu.surface_area < 1e-5);
    assert!((gpu.signed_volume - cpu.signed_volume).abs() / cpu.signed_volume.abs() < 1e-5);
}
