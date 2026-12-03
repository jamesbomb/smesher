use meshfixer::{
    cut::{self, KeepSide},
    mesh::Mesh,
    mesh_cut,
    task::Task,
    topology,
};

fn closed_cube() -> Mesh {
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
            // bottom z=0
            [0, 1, 2],
            [0, 2, 3],
            // top z=1
            [4, 6, 5],
            [4, 7, 6],
            // sides
            [0, 5, 1],
            [0, 4, 5],
            [1, 6, 2],
            [1, 5, 6],
            [2, 7, 3],
            [2, 6, 7],
            [3, 4, 0],
            [3, 7, 4],
        ],
    )
    .unwrap()
}

#[test]
fn plane_cut_closed_cube_stays_watertight() {
    let m = closed_cube();
    let t = Task::default();
    let before = topology::analyze(&m, &[], &t).unwrap();
    assert_eq!(before.boundary_edges, 0);

    let plane = cut::Plane::through_point_normal(
        glam::DVec3::new(0.5, 0.5, 0.5),
        glam::DVec3::Z,
    )
    .unwrap();
    let cut = mesh_cut::cut_mesh(&m, &plane, KeepSide::Positive, &t).unwrap();
    let after = topology::analyze(&cut, &[], &t).unwrap();
    assert_eq!(after.boundary_edges, 0, "cut mesh should be watertight");
    assert_eq!(after.non_manifold_edges, 0);
    assert!(cut.faces.len() >= 8);
    // Kept z >= 0.5 → height ~0.5
    let zs: Vec<f32> = cut.vertices.iter().map(|v| v[2]).collect();
    let zmin = zs.iter().cloned().fold(f32::INFINITY, f32::min);
    let zmax = zs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    assert!(zmin >= 0.5 - 1e-4, "zmin={zmin}");
    assert!((zmax - 1.0).abs() < 1e-4, "zmax={zmax}");
}

#[test]
fn plane_cut_rejects_empty_halfspace() {
    let m = closed_cube();
    let t = Task::default();
    let plane = cut::Plane::through_point_normal(
        glam::DVec3::new(0.5, 0.5, 2.0),
        glam::DVec3::Z,
    )
    .unwrap();
    let err = mesh_cut::cut_mesh(&m, &plane, KeepSide::Positive, &t).unwrap_err();
    assert!(
        err.to_string().contains("every triangle") || err.to_string().contains("does not intersect"),
        "{err:#}"
    );
}
