use meshfixer::{
    cloud::{self, KeepMask},
    io, meshing,
    task::Task,
};

#[test]
fn mesh_converts_between_stl_obj_and_3mf() {
    let dir = tempfile::tempdir().unwrap();
    let t = Task::default();
    let demo = meshfixer::mesh::demo();
    let src = dir.path().join("start.obj");
    io::save(&src, &demo, &[], &t).unwrap();

    let paths = [
        ("a.stl", "b.obj", "c.3mf"),
        ("d.obj", "e.3mf", "f.stl"),
        ("g.3mf", "h.stl", "i.obj"),
    ];
    for (first, second, third) in paths {
        let p1 = dir.path().join(first);
        let p2 = dir.path().join(second);
        let p3 = dir.path().join(third);
        let m0 = io::load(&src, &t).unwrap();
        io::save(&p1, &m0, &[], &t).unwrap();
        let m1 = io::load(&p1, &t).unwrap();
        io::save(&p2, &m1, &[], &t).unwrap();
        let m2 = io::load(&p2, &t).unwrap();
        io::save(&p3, &m2, &[], &t).unwrap();
        let m3 = io::load(&p3, &t).unwrap();
        assert_eq!(m3.faces.len(), demo.faces.len());
        assert!(!m3.vertices.is_empty());
    }
}

#[test]
fn cloud_meshes_to_stl_obj_and_3mf() {
    let dir = tempfile::tempdir().unwrap();
    let t = Task::default();
    let cloud = cloud::demo();
    let keep = KeepMask::all(cloud.len());
    let params = meshing::MeshParams {
        algo: meshing::MeshAlgo::Poisson,
        poisson_depth: 5,
        ..Default::default()
    };
    let mesh = meshing::cloud_to_mesh(&cloud, &keep, params, &t).unwrap();
    assert!(!mesh.faces.is_empty());
    assert!(mesh.vertices.len() >= 3);
    for ext in ["stl", "obj", "3mf"] {
        let p = dir.path().join(format!("from_cloud.{ext}"));
        io::save(&p, &mesh, &[], &t).unwrap();
        let read = io::load(&p, &t).unwrap();
        assert_eq!(read.faces.len(), mesh.faces.len(), "round-trip .{ext}");
    }
}

#[test]
fn vertex_only_obj_loads_as_cloud_and_meshes() {
    let dir = tempfile::tempdir().unwrap();
    let t = Task::default();
    let path = dir.path().join("points_only.obj");
    std::fs::write(
        &path,
        "v 0 0 0\nv 1 0 0.1\nv 0 1 0.2\nv 1 1 0.15\nv 0.5 0.5 0.3\n",
    )
    .unwrap();
    match io::load_scene(&path, &t).unwrap() {
        io::SceneLoad::Cloud(cloud) => {
            assert_eq!(cloud.len(), 5);
            let params = meshing::MeshParams {
                algo: meshing::MeshAlgo::Poisson,
                poisson_depth: 4,
                ..Default::default()
            };
            let mesh =
                meshing::cloud_to_mesh(&cloud, &KeepMask::all(cloud.len()), params, &t).unwrap();
            assert!(!mesh.faces.is_empty());
            let out = dir.path().join("from_obj.stl");
            io::save(&out, &mesh, &[], &t).unwrap();
            assert!(!io::load(&out, &t).unwrap().faces.is_empty());
        }
        io::SceneLoad::Mesh(_) => panic!("expected vertex-only OBJ as cloud"),
    }
    assert!(io::load(&path, &t).is_err());
}

#[test]
fn bpa_meshes_demo_cloud() {
    let t = Task::default();
    let cloud = cloud::demo();
    let params = meshing::MeshParams {
        algo: meshing::MeshAlgo::Bpa,
        bpa_radius: 0.12,
        ..Default::default()
    };
    let mesh = meshing::cloud_to_mesh(&cloud, &KeepMask::all(cloud.len()), params, &t).unwrap();
    assert!(!mesh.faces.is_empty());
}

#[test]
fn kazhdan_meshes_demo_cloud_when_enabled() {
    let t = Task::default();
    let cloud = cloud::demo();
    let params = meshing::MeshParams {
        algo: meshing::MeshAlgo::Kazhdan,
        poisson_depth: 5,
        cg_iters: 8,
        ..Default::default()
    };
    let mesh = meshing::cloud_to_mesh(&cloud, &KeepMask::all(cloud.len()), params, &t).unwrap();
    assert!(!mesh.faces.is_empty());
}

#[test]
fn estimate_mesh_job_orders_algos_reasonably() {
    let n = 1_000_000usize;
    let mut base = meshing::MeshParams {
        poisson_depth: 5,
        algo: meshing::MeshAlgo::Poisson,
        ..Default::default()
    };
    let poisson = meshing::estimate_mesh_job(n, &base);
    base.algo = meshing::MeshAlgo::Kazhdan;
    let kazhdan = meshing::estimate_mesh_job(n, &base);
    base.algo = meshing::MeshAlgo::Bpa;
    let bpa = meshing::estimate_mesh_job(n, &base);
    assert!(bpa.seconds_high < poisson.seconds_low);
    assert!(kazhdan.seconds_high <= poisson.seconds_high);
}
