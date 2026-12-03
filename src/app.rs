use crate::viewer::{self, Camera, PointScene, Scene};
use eframe::{
    egui::{self, Color32, RichText, Vec2},
    egui_wgpu,
};
use glam::DVec3;
use meshfixer::{
    cloud::{self, KeepMask, PointCloud},
    compute::{self, Gpu, Metrics},
    cut::{self, KeepSide, Plane},
    io,
    mesh::{self, Face, Mesh},
    mesh_cut, meshing, repair,
    task::Task,
    topology::{self, Analysis},
};
use std::{
    collections::BTreeSet,
    path::PathBuf,
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

const ACCENT: Color32 = Color32::from_rgb(103, 220, 186);
const MUTED: Color32 = Color32::from_rgb(148, 162, 177);
const AMBER: Color32 = Color32::from_rgb(247, 185, 99);

#[derive(Clone)]
struct MeshDoc {
    mesh: Arc<Mesh>,
    extra: Arc<Vec<Face>>,
    base: Arc<Scene>,
    patches: Arc<Scene>,
    analysis: Arc<Analysis>,
    metrics: Metrics,
    plane_yaw: f32,
    plane_pitch: f32,
    /// Offset along normal in model units (from bounds center).
    plane_offset: f32,
    /// Fine nudge (±2% of radius), added to `plane_offset`.
    plane_fine: f32,
    keep_side: KeepSide,
    preview_cut: bool,
    name: String,
    path: Option<PathBuf>,
    dirty: bool,
}

impl MeshDoc {
    fn plane(&self) -> Plane {
        cut::plane_from_gizmo(
            self.mesh.bounds.center(),
            self.plane_yaw,
            self.plane_pitch,
            f64::from(self.plane_offset + self.plane_fine),
        )
    }

    fn cut_radius(&self) -> f32 {
        self.mesh.bounds.radius() as f32
    }
}

#[derive(Clone)]
struct CloudDoc {
    cloud: Arc<PointCloud>,
    keep: Arc<KeepMask>,
    scene: Arc<PointScene>,
    plane_yaw: f32,
    plane_pitch: f32,
    /// Offset along normal in model units (from bounds center).
    plane_offset: f32,
    plane_fine: f32,
    keep_side: KeepSide,
    preview_cut: bool,
    mesh_params: meshing::MeshParams,
    name: String,
    path: Option<PathBuf>,
    dirty: bool,
}

impl CloudDoc {
    fn plane(&self) -> Plane {
        cut::plane_from_gizmo(
            self.cloud.bounds.center(),
            self.plane_yaw,
            self.plane_pitch,
            f64::from(self.plane_offset + self.plane_fine),
        )
    }

    fn cut_radius(&self) -> f32 {
        self.cloud.bounds.radius() as f32
    }
}

#[derive(Clone)]
enum Workspace {
    Mesh(MeshDoc),
    Cloud(CloudDoc),
}

impl Workspace {
    fn dirty(&self) -> bool {
        match self {
            Self::Mesh(d) => d.dirty,
            Self::Cloud(d) => d.dirty,
        }
    }
}

struct Preview {
    faces: Vec<Face>,
    scene: Arc<Scene>,
    count: usize,
    notes: Vec<String>,
}
enum Outcome {
    Opened(Workspace),
    Changed(Workspace, String),
    Preview(Preview),
    Exported(PathBuf),
}
struct Job {
    task: Task,
    rx: mpsc::Receiver<anyhow::Result<Outcome>>,
    started: Instant,
}
enum Pending {
    Open(Option<PathBuf>),
    Close,
}

pub struct App {
    gpu: Gpu,
    workspace: Option<Workspace>,
    preview: Option<Preview>,
    job: Option<Job>,
    undo: Vec<Workspace>,
    redo: Vec<Workspace>,
    selected: BTreeSet<usize>,
    camera: Camera,
    wire: bool,
    boundaries: bool,
    fast_navigation: bool,
    section_on: bool,
    section: f32,
    show_preview: bool,
    status: String,
    error: Option<String>,
    pending: Option<Pending>,
    allow_close: bool,
    help: bool,
    initial: Option<Option<PathBuf>>,
    smoke: bool,
    smoke_ready: Option<Instant>,
}

#[allow(clippy::too_many_arguments)]
fn cutting_plane_ui(
    ui: &mut egui::Ui,
    radius: f32,
    yaw: &mut f32,
    pitch: &mut f32,
    offset: &mut f32,
    fine: &mut f32,
    preview: &mut bool,
    side: &mut KeepSide,
) {
    let r = radius.max(1e-6);
    ui.add(egui::Slider::new(yaw, -std::f32::consts::PI..=std::f32::consts::PI).text("Yaw"));
    ui.add(egui::Slider::new(pitch, -1.54..=1.54).text("Pitch"));
    ui.horizontal(|ui| {
        ui.add(
            egui::Slider::new(offset, -r..=r)
                .text("Offset")
                .step_by((r / 5000.0).max(1e-6) as f64),
        );
        ui.add(
            egui::DragValue::new(offset)
                .speed((r / 2000.0).max(1e-5))
                .range(-r..=r)
                .prefix("exact "),
        );
    });
    let fine_span = (0.02 * r).max(1e-6);
    ui.horizontal(|ui| {
        ui.add(
            egui::Slider::new(fine, -fine_span..=fine_span)
                .text("Fine")
                .step_by((fine_span / 200.0).max(1e-8) as f64),
        );
        if ui
            .small_button("0")
            .on_hover_text("Reset fine nudge")
            .clicked()
        {
            *fine = 0.0;
        }
    });
    ui.label(
        RichText::new(format!(
            "Effective offset {:.6} model units (coarse+fine)",
            *offset + *fine
        ))
        .size(10.0)
        .color(MUTED),
    );
    ui.checkbox(preview, "Show cutting plane / keep preview");
    ui.horizontal(|ui| {
        if ui
            .selectable_label(matches!(*side, KeepSide::Positive), "Keep +normal")
            .clicked()
        {
            *side = KeepSide::Positive;
        }
        if ui
            .selectable_label(matches!(*side, KeepSide::Negative), "Keep −normal")
            .clicked()
        {
            *side = KeepSide::Negative;
        }
    });
    if ui.button("Invert keep side").clicked() {
        *side = match *side {
            KeepSide::Positive => KeepSide::Negative,
            KeepSide::Negative => KeepSide::Positive,
        };
    }
}

/// Draw a translucent cutting-plane quad in display (normalized) space.
fn paint_cut_plane(
    painter: &egui::Painter,
    camera: &Camera,
    rect: egui::Rect,
    bounds_center: DVec3,
    bounds_radius: f64,
    plane: &Plane,
) {
    let (n_disp, c_disp) = cut::plane_to_display_bounds(plane, bounds_center, bounds_radius);
    let n = glam::Vec3::from(n_disp).normalize_or_zero();
    if n.length_squared() < 1e-8 {
        return;
    }
    // Point on plane in display space: n·x = c_disp, take n * c_disp.
    let origin = n * c_disp;
    let helper = if n.z.abs() < 0.9 {
        glam::Vec3::Z
    } else {
        glam::Vec3::X
    };
    let u = n.cross(helper).normalize_or_zero() * 1.35;
    let v = n.cross(u).normalize_or_zero() * 1.35;
    let corners = [
        origin + u + v,
        origin - u + v,
        origin - u - v,
        origin + u - v,
    ];
    let mut screen = Vec::new();
    for c in corners {
        if let Some(p) = camera.project(c.to_array(), rect) {
            screen.push(p);
        }
    }
    if screen.len() == 4 {
        painter.add(egui::Shape::convex_polygon(
            screen.clone(),
            Color32::from_rgba_unmultiplied(103, 220, 186, 40),
            egui::Stroke::new(1.5_f32, Color32::from_rgb(103, 220, 186)),
        ));
    }
}

impl App {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        initial: Option<Option<PathBuf>>,
        smoke: bool,
    ) -> Self {
        theme(&cc.egui_ctx);
        let render = cc
            .wgpu_render_state
            .as_ref()
            .expect("GPU renderer is required");
        viewer::initialize(render);
        let info = render.adapter.get_info();
        let gpu = Gpu {
            device: render.device.clone(),
            queue: render.queue.clone(),
            name: format!("{:?} · {}", info.backend, info.name),
        };
        Self {
            gpu,
            workspace: None,
            preview: None,
            job: None,
            undo: Vec::new(),
            redo: Vec::new(),
            selected: BTreeSet::new(),
            camera: Default::default(),
            wire: false,
            boundaries: true,
            fast_navigation: true,
            section_on: false,
            section: 1.0,
            show_preview: true,
            status: "Ready to open a mesh or point cloud".into(),
            error: None,
            pending: None,
            allow_close: false,
            help: false,
            initial,
            smoke,
            smoke_ready: None,
        }
    }
    fn run(
        &mut self,
        ctx: &egui::Context,
        operation: impl FnOnce(Task) -> anyhow::Result<Outcome> + Send + 'static,
    ) {
        if self.job.is_some() {
            return;
        }
        let task = Task::default();
        let worker = task.clone();
        let context = ctx.clone();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                operation(worker)
            }))
            .unwrap_or_else(|_| {
                Err(anyhow::anyhow!(
                    "The operation failed unexpectedly. The current model has been preserved."
                ))
            });
            let _ = tx.send(result);
            context.request_repaint();
        });
        self.error = None;
        self.job = Some(Job {
            task,
            rx,
            started: Instant::now(),
        });
        ctx.request_repaint();
    }
    fn poll(&mut self) {
        let result = match self.job.as_ref().map(|j| j.rx.try_recv()) {
            Some(Ok(r)) => Some(r),
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                Some(Err(anyhow::anyhow!("The worker stopped. Please retry.")))
            }
            _ => None,
        };
        if let Some(result) = result {
            self.job = None;
            match result {
                Ok(Outcome::Opened(doc)) => {
                    let status = match &doc {
                        Workspace::Mesh(_) => {
                            "Mesh loaded · select an opening to inspect it".into()
                        }
                        Workspace::Cloud(c) => format!(
                            "Point cloud loaded · {} points · orient a cutting plane",
                            number(c.cloud.len())
                        ),
                    };
                    self.workspace = Some(doc);
                    self.preview = None;
                    self.undo.clear();
                    self.redo.clear();
                    self.selected.clear();
                    self.camera = Camera::default();
                    self.section_on = false;
                    self.status = status;
                }
                Ok(Outcome::Changed(doc, message)) => {
                    if let Some(previous) = self.workspace.replace(doc) {
                        self.undo.push(previous);
                        if self.undo.len() > 2 {
                            self.undo.remove(0);
                        }
                    }
                    self.redo.clear();
                    self.preview = None;
                    self.selected.clear();
                    self.status = message;
                }
                Ok(Outcome::Preview(preview)) => {
                    self.show_preview = true;
                    self.status = format!(
                        "Preview ready · {} opening(s) · {} new triangles",
                        preview.count,
                        preview.faces.len()
                    );
                    self.preview = Some(preview);
                }
                Ok(Outcome::Exported(path)) => {
                    self.status = format!("Exported {}", path.display());
                    match &mut self.workspace {
                        Some(Workspace::Mesh(d)) => d.dirty = false,
                        Some(Workspace::Cloud(d)) => d.dirty = false,
                        None => {}
                    }
                }
                Err(e) => {
                    if e.to_string() == "Cancelled" {
                        self.status = "Cancelled · current model preserved".into();
                    } else {
                        self.error = Some(format!("{e:#}"));
                    }
                }
            }
        }
    }
    fn request_open(&mut self, path: Option<PathBuf>, ctx: &egui::Context) {
        if self.workspace.as_ref().is_some_and(|d| d.dirty()) || self.preview.is_some() {
            self.pending = Some(Pending::Open(path));
        } else {
            self.open(path, ctx);
        }
    }
    fn choose_open(&mut self, ctx: &egui::Context) {
        // Put Wavefront OBJ in its own filter first. On macOS the system UTI for
        // ".obj" defaults to Objective-C source; a dedicated filter + app-declared
        // UTI (Info.plist) makes mesh OBJ files selectable again.
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Wavefront OBJ", &["obj"])
            .add_filter("STL mesh", &["stl"])
            .add_filter("3MF package", &["3mf"])
            .add_filter("LAS / LAZ point cloud", &["las", "laz"])
            .add_filter("All supported", &["obj", "stl", "3mf", "las", "laz"])
            .pick_file()
        {
            self.request_open(Some(path), ctx);
        }
    }
    fn open(&mut self, path: Option<PathBuf>, ctx: &egui::Context) {
        let gpu = self.gpu.clone();
        self.run(ctx, move |task| {
            if let Some(p) = &path {
                match io::load_scene(p, &task)? {
                    io::SceneLoad::Cloud(cloud) => {
                        let cloud = Arc::new(cloud);
                        let keep = Arc::new(KeepMask::all(cloud.len()));
                        let scene = Arc::new(PointScene::build(&cloud, &keep, &gpu.device, &task)?);
                        let name = p
                            .file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_else(|| "cloud.las".into());
                        return Ok(Outcome::Opened(Workspace::Cloud(CloudDoc {
                            cloud,
                            keep,
                            scene,
                            plane_yaw: 0.0,
                            plane_pitch: 1.54,
                            plane_offset: 0.0,
                            plane_fine: 0.0,
                            keep_side: KeepSide::Positive,
                            preview_cut: true,
                            mesh_params: meshing::MeshParams::default(),
                            name,
                            path: Some(p.clone()),
                            dirty: false,
                        })));
                    }
                    io::SceneLoad::Mesh(loaded) => {
                        let mesh = Arc::new(loaded);
                        let base = Arc::new(Scene::build(&mesh, &mesh.faces, &gpu.device, &task)?);
                        let metrics = compute::measure(&mesh, &[], Some(&gpu), &task)?;
                        let analysis = Arc::new(topology::analyze(&mesh, &[], &task)?);
                        let name = p
                            .file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_else(|| "mesh.stl".into());
                        return Ok(Outcome::Opened(Workspace::Mesh(MeshDoc {
                            mesh,
                            extra: Arc::new(Vec::new()),
                            base,
                            patches: Arc::default(),
                            analysis,
                            metrics,
                            plane_yaw: 0.0,
                            plane_pitch: 1.54,
                            plane_offset: 0.0,
                            plane_fine: 0.0,
                            keep_side: KeepSide::Positive,
                            preview_cut: true,
                            name,
                            path: Some(p.clone()),
                            dirty: false,
                        })));
                    }
                }
            }
            let mesh = Arc::new(mesh::demo());
            let base = Arc::new(Scene::build(&mesh, &mesh.faces, &gpu.device, &task)?);
            let metrics = compute::measure(&mesh, &[], Some(&gpu), &task)?;
            let analysis = Arc::new(topology::analyze(&mesh, &[], &task)?);
            Ok(Outcome::Opened(Workspace::Mesh(MeshDoc {
                mesh,
                extra: Arc::new(Vec::new()),
                base,
                patches: Arc::default(),
                analysis,
                metrics,
                plane_yaw: 0.0,
                plane_pitch: 1.54,
                plane_offset: 0.0,
                plane_fine: 0.0,
                keep_side: KeepSide::Positive,
                preview_cut: true,
                name: "Practice part.stl".into(),
                path: None,
                dirty: false,
            })))
        });
    }
    fn open_demo_cloud(&mut self, ctx: &egui::Context) {
        let gpu = self.gpu.clone();
        self.run(ctx, move |task| {
            let cloud = Arc::new(cloud::demo());
            let keep = Arc::new(KeepMask::all(cloud.len()));
            let scene = Arc::new(PointScene::build(&cloud, &keep, &gpu.device, &task)?);
            Ok(Outcome::Opened(Workspace::Cloud(CloudDoc {
                cloud,
                keep,
                scene,
                plane_yaw: 0.0,
                plane_pitch: 1.54,
                plane_offset: 0.0,
                plane_fine: 0.0,
                keep_side: KeepSide::Positive,
                preview_cut: true,
                mesh_params: meshing::MeshParams::default(),
                name: "Practice cloud.las".into(),
                path: None,
                dirty: false,
            })))
        });
    }
    fn preview_caps(&mut self, ctx: &egui::Context) {
        let Some(Workspace::Mesh(doc)) = self.workspace.clone() else {
            return;
        };
        let selected = self.selected.clone();
        let gpu = self.gpu.clone();
        self.run(ctx, move |task| {
            let mut faces = Vec::new();
            let mut notes = Vec::new();
            let mut count = 0;
            for (at, id) in selected.iter().enumerate() {
                task.set("Preparing flat caps", at as f32 / selected.len() as f32)?;
                if let Some(boundary) = doc.analysis.loops.get(*id) {
                    match repair::cap(&doc.mesh, &boundary.vertices) {
                        Ok(cap) => {
                            faces.extend(cap);
                            count += 1;
                        }
                        Err(e) => notes.push(format!("Opening {}: {e}", id + 1)),
                    }
                }
            }
            if faces.is_empty() {
                anyhow::bail!(
                    "{}",
                    if notes.is_empty() {
                        "Select an opening first.".into()
                    } else {
                        notes.join("\n")
                    }
                );
            }
            let all: Vec<_> = doc.extra.iter().chain(&faces).copied().collect();
            let scene = Arc::new(Scene::build(&doc.mesh, &all, &gpu.device, &task)?);
            Ok(Outcome::Preview(Preview {
                faces,
                scene,
                count,
                notes,
            }))
        });
    }
    fn apply(&mut self, ctx: &egui::Context) {
        let (Some(Workspace::Mesh(mut doc)), Some(preview)) =
            (self.workspace.clone(), self.preview.as_ref())
        else {
            return;
        };
        let faces = preview.faces.clone();
        let scene = preview.scene.clone();
        let count = preview.count;
        let gpu = self.gpu.clone();
        self.run(ctx, move |task| {
            let mut extra = (*doc.extra).clone();
            extra.extend(faces);
            doc.analysis = Arc::new(topology::analyze(&doc.mesh, &extra, &task)?);
            doc.metrics = compute::measure(&doc.mesh, &extra, Some(&gpu), &task)?;
            doc.extra = Arc::new(extra);
            doc.patches = scene;
            doc.dirty = true;
            Ok(Outcome::Changed(
                Workspace::Mesh(doc),
                format!("Applied {count} cap(s) · Undo is available"),
            ))
        });
    }
    fn apply_cloud_cut(&mut self, ctx: &egui::Context) {
        let Some(Workspace::Cloud(mut doc)) = self.workspace.clone() else {
            return;
        };
        let gpu = self.gpu.clone();
        let plane = doc.plane();
        let keep_side = doc.keep_side;
        self.run(ctx, move |task| {
            let (classified, stats) =
                cut::classify_mask(&doc.cloud, &doc.keep, &plane, keep_side, 1e-9, &task)?;
            anyhow::ensure!(
                stats.remove > 0,
                "The plane does not remove any kept points. No changes were made."
            );
            anyhow::ensure!(
                stats.keep > 0,
                "The plane would remove every kept point. Invert the keep side or move the plane."
            );
            let keep = Arc::new(cut::apply_mask(&doc.keep, &classified));
            let scene = Arc::new(PointScene::build(&doc.cloud, &keep, &gpu.device, &task)?);
            doc.keep = keep;
            doc.scene = scene;
            doc.dirty = true;
            Ok(Outcome::Changed(
                Workspace::Cloud(doc),
                format!(
                    "Kept {} points · removed {} · Undo available",
                    number(stats.keep),
                    number(stats.remove)
                ),
            ))
        });
    }

    fn apply_mesh_cut(&mut self, ctx: &egui::Context) {
        let Some(Workspace::Mesh(mut doc)) = self.workspace.clone() else {
            return;
        };
        if self.preview.is_some() {
            self.error = Some("Discard or apply the repair preview before cutting.".into());
            return;
        }
        let gpu = self.gpu.clone();
        let plane = doc.plane();
        let keep_side = doc.keep_side;
        let was_closed = doc.analysis.boundary_edges == 0
            && doc.analysis.non_manifold_edges == 0
            && doc.analysis.degenerate_faces == 0;
        self.run(ctx, move |task| {
            // Bake pending extra faces into the base mesh before cutting.
            let source = if doc.extra.is_empty() {
                (*doc.mesh).clone()
            } else {
                let mut faces = doc.mesh.faces.clone();
                faces.extend(doc.extra.iter().copied());
                Mesh::new(doc.mesh.vertices.clone(), faces)?
            };
            let cut = mesh_cut::cut_mesh(&source, &plane, keep_side, &task)?;
            let mesh = Arc::new(cut);
            let analysis = Arc::new(topology::analyze(&mesh, &[], &task)?);
            let metrics = compute::measure(&mesh, &[], Some(&gpu), &task)?;
            let base = Arc::new(Scene::build(&mesh, &mesh.faces, &gpu.device, &task)?);
            let closed_now = analysis.boundary_edges == 0
                && analysis.non_manifold_edges == 0
                && analysis.degenerate_faces == 0;
            doc.mesh = mesh;
            doc.extra = Arc::new(Vec::new());
            doc.patches = Arc::default();
            doc.analysis = analysis;
            doc.metrics = metrics;
            doc.base = base;
            doc.dirty = true;
            let note = if was_closed && closed_now {
                "watertight"
            } else if closed_now {
                "closed edges"
            } else {
                "openings remain - cut caps applied only on new loops"
            };
            Ok(Outcome::Changed(
                Workspace::Mesh(doc),
                format!("Plane cut applied · {note} · Undo available"),
            ))
        });
    }
    fn clean(&mut self, ctx: &egui::Context) {
        let Some(Workspace::Mesh(mut doc)) = self.workspace.clone() else {
            return;
        };
        let gpu = self.gpu.clone();
        self.run(ctx,move |task| {
            let (mesh,stats)=repair::clean(&doc.mesh,&doc.extra,&task)?;
            if stats.welded+stats.duplicate+stats.degenerate==0 {anyhow::bail!("No exact seams, zero-area faces or duplicate faces were found. No changes were made.");}
            let mesh=Arc::new(mesh);
            doc.analysis=Arc::new(topology::analyze(&mesh,&[],&task)?);
            doc.metrics=compute::measure(&mesh,&[],Some(&gpu),&task)?;
            doc.base=Arc::new(Scene::build(&mesh,&mesh.faces,&gpu.device,&task)?);
            doc.mesh=mesh;doc.extra=Arc::new(Vec::new());doc.patches=Arc::default();doc.dirty=true;
            Ok(Outcome::Changed(Workspace::Mesh(doc),format!("Welded {} vertices · removed {} zero-area and {} duplicate faces",stats.welded,stats.degenerate,stats.duplicate)))
        });
    }
    fn export(&mut self, ctx: &egui::Context) {
        match self.workspace.clone() {
            Some(Workspace::Mesh(doc)) => {
                let stem = std::path::Path::new(&doc.name)
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy();
                let dialog = rfd::FileDialog::new()
                    .set_title("Export / convert mesh")
                    .set_file_name(format!("{stem}_export.stl"))
                    .add_filter("Binary STL", &["stl"])
                    .add_filter("OBJ geometry", &["obj"])
                    .add_filter("3MF package", &["3mf"]);
                if let Some(path) = dialog.save_file() {
                    self.run(ctx, move |task| {
                        io::save(&path, &doc.mesh, &doc.extra, &task)?;
                        Ok(Outcome::Exported(path))
                    });
                }
            }
            Some(Workspace::Cloud(doc)) => {
                let stem = std::path::Path::new(&doc.name)
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy();
                let dialog = rfd::FileDialog::new()
                    .set_title("Export cloud or convert to mesh")
                    .set_file_name(format!("{stem}_export.stl"))
                    .add_filter("Binary STL mesh (Poisson)", &["stl"])
                    .add_filter("OBJ mesh (Poisson)", &["obj"])
                    .add_filter("3MF mesh (Poisson)", &["3mf"])
                    .add_filter("LAS point cloud", &["las"])
                    .add_filter("LAZ point cloud", &["laz"]);
                if let Some(path) = dialog.save_file() {
                    self.run(ctx, move |task| {
                        let ext = path
                            .extension()
                            .and_then(|e| e.to_str())
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        if ext == "stl" || ext == "obj" || ext == "3mf" {
                            let mesh = meshing::cloud_to_mesh(
                                &doc.cloud,
                                &doc.keep,
                                doc.mesh_params.clone(),
                                &task,
                            )?;
                            io::save(&path, &mesh, &[], &task)?;
                        } else {
                            io::save_point_cloud(&path, &doc.cloud, &doc.keep, &task)?;
                        }
                        Ok(Outcome::Exported(path))
                    });
                }
            }
            None => {}
        }
    }
    fn fix_winding(&mut self, ctx: &egui::Context) {
        let Some(Workspace::Mesh(mut doc)) = self.workspace.clone() else {
            return;
        };
        let gpu = self.gpu.clone();
        self.run(ctx, move |task| {
            let (mesh, count) = topology::orient(&doc.mesh, &doc.extra, &task)?;
            anyhow::ensure!(
                count > 0,
                "Face winding is already consistent. No changes were made."
            );
            let mesh = Arc::new(mesh);
            doc.analysis = Arc::new(topology::analyze(&mesh, &[], &task)?);
            doc.metrics = compute::measure(&mesh, &[], Some(&gpu), &task)?;
            doc.base = Arc::new(Scene::build(&mesh, &mesh.faces, &gpu.device, &task)?);
            doc.mesh = mesh;
            doc.extra = Arc::new(Vec::new());
            doc.patches = Arc::default();
            doc.dirty = true;
            Ok(Outcome::Changed(
                Workspace::Mesh(doc),
                format!("Made winding consistent · flipped {count} triangles · Undo available"),
            ))
        });
    }
    fn undo(&mut self) {
        if self.preview.take().is_some() {
            self.status = "Preview discarded".into();
            return;
        }
        if let Some(doc) = self.undo.pop() {
            if let Some(current) = self.workspace.replace(doc) {
                self.redo.push(current);
            }
            self.selected.clear();
            self.status = "Undid last change".into();
        }
    }
    fn redo(&mut self) {
        if let Some(doc) = self.redo.pop() {
            if let Some(current) = self.workspace.replace(doc) {
                self.undo.push(current);
            }
            self.selected.clear();
            self.status = "Redid change".into();
        }
    }
    fn focus(&mut self, id: usize) {
        if let Some(Workspace::Mesh(doc)) = &self.workspace
            && let Some(l) = doc.analysis.loops.get(id)
        {
            self.camera.target = glam::Vec3::from(doc.mesh.bounds.normalized(l.center));
            self.camera.distance =
                (l.radius as f64 / doc.mesh.bounds.radius() * 3.5).clamp(0.03, 4.0) as f32;
        }
    }

    fn toolbar(&mut self, ctx: &egui::Context) {
        let busy = self.job.is_some();
        egui::TopBottomPanel::top("toolbar")
            .exact_height(68.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(22, 28, 35))
                    .inner_margin(egui::Margin::symmetric(20, 12)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(RichText::new("M").color(ACCENT).size(27.0).strong());
                    ui.add_space(4.0);
                    ui.vertical(|ui| {
                        ui.label(RichText::new("Smesher").size(18.0).strong());
                        ui.label(
                            RichText::new("INSPECT  /  REPAIR  /  EXPORT")
                                .size(9.0)
                                .color(MUTED),
                        );
                    });
                    ui.add_space(28.0);
                    if ui
                        .add_enabled(
                            !busy,
                            egui::Button::new("Open…").min_size(Vec2::new(108.0, 32.0)),
                        )
                        .on_hover_text("Open STL, OBJ, 3MF, LAS or LAZ · Ctrl/Cmd+O")
                        .clicked()
                    {
                        self.choose_open(ctx);
                    }
                    if ui
                        .add_enabled(
                            !busy && (!self.undo.is_empty() || self.preview.is_some()),
                            egui::Button::new("Undo"),
                        )
                        .clicked()
                    {
                        self.undo();
                    }
                    if ui
                        .add_enabled(
                            !busy && !self.redo.is_empty() && self.preview.is_none(),
                            egui::Button::new("Redo"),
                        )
                        .clicked()
                    {
                        self.redo();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(
                                !busy && self.workspace.is_some() && self.preview.is_none(),
                                primary("Export copy…"),
                            )
                            .on_hover_text(
                                "Convert mesh STL/OBJ/3MF, or export cloud as LAS/LAZ or Poisson mesh · Ctrl/Cmd+Shift+S",
                            )
                            .clicked()
                        {
                            self.export(ctx);
                        }
                        if ui
                            .button("?")
                            .on_hover_text("Controls and shortcuts")
                            .clicked()
                        {
                            self.help = !self.help;
                        }
                        if let Some(doc) = &self.workspace {
                            ui.label(
                                RichText::new(if doc.dirty() {
                                    "Unsaved changes"
                                } else {
                                    "Source preserved"
                                })
                                .size(11.0)
                                .color(if doc.dirty() { AMBER } else { MUTED }),
                            );
                        }
                    });
                });
            });
    }
    fn statusbar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("status")
            .exact_height(if self.job.is_some() { 58.0 } else { 32.0 })
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(22, 28, 35))
                    .inner_margin(egui::Margin::symmetric(18, 6)),
            )
            .show(ctx, |ui| {
                if let Some(job) = &self.job {
                    let progress = job.task.progress.lock().unwrap().clone();
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(format!(
                            "{}  ·  {:.0}s",
                            if progress.stage.is_empty() {
                                "Starting…"
                            } else {
                                &progress.stage
                            },
                            job.started.elapsed().as_secs_f32()
                        ));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("Cancel").clicked() {
                                job.task.cancel();
                            }
                        });
                    });
                    ui.add(
                        egui::ProgressBar::new(progress.fraction)
                            .desired_width(ui.available_width())
                            .desired_height(8.0)
                            .show_percentage()
                            .animate(true),
                    );
                } else {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("●").color(ACCENT));
                        ui.label(RichText::new(&self.status).size(11.0));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(RichText::new(&self.gpu.name).size(10.0).color(MUTED));
                        });
                    });
                }
            });
    }
    fn inspector(&mut self, ctx: &egui::Context) {
        match self.workspace.clone() {
            Some(Workspace::Mesh(doc)) => self.inspector_mesh(ctx, doc),
            Some(Workspace::Cloud(doc)) => self.inspector_cloud(ctx, doc),
            None => {}
        }
    }

    fn inspector_cloud(&mut self, ctx: &egui::Context, doc: CloudDoc) {
        let busy = self.job.is_some();
        let kept = doc.keep.count_ones();
        egui::SidePanel::right("inspector").resizable(true).default_width(310.0).min_width(270.0).max_width(420.0).frame(egui::Frame::new().fill(Color32::from_rgb(22,28,35)).inner_margin(18)).show(ctx,|ui| {
            egui::ScrollArea::vertical().show(ui,|ui| {
                eyebrow(ui,"POINT CLOUD");ui.label(RichText::new(&doc.name).size(18.0).strong());ui.add_space(5.0);
                ui.label(RichText::new(format!("{} kept  ·  {} loaded",number(kept),number(doc.cloud.len()))).size(11.0).color(MUTED));
                if let Some(path)=&doc.path {ui.label(RichText::new(path.display().to_string()).size(10.0).color(MUTED));}
                ui.add_space(14.0);
                egui::Frame::new().fill(Color32::from_rgb(26,54,47)).corner_radius(8).inner_margin(12).show(ui,|ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(RichText::new("Plane cut").color(ACCENT).strong());
                    ui.label(RichText::new("Teal = keep · amber = remove. Points on the plane are kept.").size(11.0));
                });
                ui.add_space(12.0);eyebrow(ui,"CUTTING PLANE");
                let mut yaw = doc.plane_yaw;
                let mut pitch = doc.plane_pitch;
                let mut offset = doc.plane_offset;
                let mut fine = doc.plane_fine;
                let mut preview = doc.preview_cut;
                let mut side = doc.keep_side;
                let mut mesh_params = doc.mesh_params.clone();
                let radius = doc.cut_radius();
                ui.add_enabled_ui(!busy, |ui| {
                    cutting_plane_ui(
                        ui,
                        radius,
                        &mut yaw,
                        &mut pitch,
                        &mut offset,
                        &mut fine,
                        &mut preview,
                        &mut side,
                    );
                    ui.add_space(8.0);
                    if ui.add(primary("Apply cut").min_size(Vec2::new(ui.available_width(), 36.0))).clicked() {
                        self.apply_cloud_cut(ctx);
                    }
                });
                ui.add_space(12.0);
                eyebrow(ui, "SURFACE MESH");
                ui.add_enabled_ui(!busy, |ui| {
                    ui.horizontal(|ui| {
                        for (label, algo) in [
                            ("Kazhdan", meshing::MeshAlgo::Kazhdan),
                            ("Poisson", meshing::MeshAlgo::Poisson),
                            ("BPA", meshing::MeshAlgo::Bpa),
                        ] {
                            if ui
                                .selectable_label(mesh_params.algo == algo, label)
                                .clicked()
                            {
                                mesh_params.algo = algo;
                            }
                        }
                    });
                    match mesh_params.algo {
                        meshing::MeshAlgo::Bpa => {
                            let mut auto = mesh_params.bpa_radius <= 0.0;
                            ui.checkbox(&mut auto, "Auto BPA radius");
                            if auto {
                                mesh_params.bpa_radius = 0.0;
                            } else {
                                if mesh_params.bpa_radius <= 0.0 {
                                    mesh_params.bpa_radius = 0.05;
                                }
                                ui.add(
                                    egui::Slider::new(&mut mesh_params.bpa_radius, 0.001..=5.0)
                                        .logarithmic(true)
                                        .text("Radius"),
                                );
                            }
                        }
                        _ => {
                            let mut depth = mesh_params.poisson_depth as u32;
                            ui.add(
                                egui::Slider::new(
                                    &mut depth,
                                    meshing::MIN_POISSON_DEPTH as u32
                                        ..=meshing::MAX_POISSON_DEPTH as u32,
                                )
                                .text("Depth")
                                .integer(),
                            );
                            mesh_params.poisson_depth = depth as usize;
                        }
                    }
                    let mut threads = mesh_params.threads as u32;
                    let thread_max = (meshing::default_threads() * 2).clamp(8, 256) as u32;
                    ui.add(
                        egui::Slider::new(&mut threads, 1..=thread_max)
                            .text("Threads")
                            .integer(),
                    );
                    mesh_params.threads = threads as usize;
                    let mut voxel_on = mesh_params.voxel_size > 0.0;
                    ui.checkbox(&mut voxel_on, "Voxel merge");
                    if voxel_on {
                        if mesh_params.voxel_size <= 0.0 {
                            mesh_params.voxel_size = 0.05;
                        }
                        ui.add(
                            egui::Slider::new(&mut mesh_params.voxel_size, 0.001..=2.0)
                                .logarithmic(true)
                                .text("Voxel size"),
                        );
                    } else {
                        mesh_params.voxel_size = 0.0;
                    }
                    #[cfg(all(target_os = "windows", feature = "cuda"))]
                    {
                        ui.checkbox(&mut mesh_params.use_cuda, "CUDA preprocess (Windows)");
                    }
                    #[cfg(not(all(target_os = "windows", feature = "cuda")))]
                    {
                        mesh_params.use_cuda = false;
                    }
                    egui::CollapsingHeader::new("Advanced").show(ui, |ui| {
                        if !matches!(mesh_params.algo, meshing::MeshAlgo::Bpa) {
                            ui.add(
                                egui::Slider::new(&mut mesh_params.screening, 0.0..=8.0)
                                    .text("Screening / point weight"),
                            );
                            let mut cg = mesh_params.cg_iters as u32;
                            ui.add(
                                egui::Slider::new(&mut cg, 1..=32)
                                    .text("CG / GS iters")
                                    .integer(),
                            );
                            mesh_params.cg_iters = cg as usize;
                        }
                    });
                    mesh_params = meshing::normalize_params(mesh_params.clone());
                    let est = meshing::estimate_mesh_job(kept, &mesh_params);
                    ui.label(
                        RichText::new(format!(
                            "Est. {} · {}",
                            est.format_time_range(),
                            est.format_triangle_range()
                        ))
                        .size(11.0)
                        .color(ACCENT),
                    );
                    ui.label(
                        RichText::new(
                            "Export STL/OBJ/3MF. Kazhdan=quality · BPA=speed · CUDA=preprocess only.",
                        )
                        .size(10.0)
                        .color(MUTED),
                    );
                });
                if let Some(Workspace::Cloud(live)) = &mut self.workspace {
                    live.plane_yaw = yaw;
                    live.plane_pitch = pitch;
                    live.plane_offset = offset;
                    live.plane_fine = fine;
                    live.preview_cut = preview;
                    live.keep_side = side;
                    live.mesh_params = mesh_params;
                }
                ui.add_space(12.0);
                egui::CollapsingHeader::new("Geometry").show(ui,|ui| {
                    let d = doc.cloud.bounds.dimensions();
                    ui.label(format!("Size   {:.3} × {:.3} × {:.3}", d.x, d.y, d.z));
                    ui.label(format!("Cloud RAM   {:.0} MB", doc.cloud.bytes() as f64 / 1e6));
                    ui.label(format!("Viewport buffers   {:.0} MB", doc.scene.bytes as f64 / 1e6));
                    ui.label(RichText::new("Export reconstructs absolute positions from a local origin + f32 offsets. Display is normalized.").size(10.0).color(MUTED));
                    ui.label(RichText::new("Export as STL/OBJ/3MF runs Screened Poisson on the kept points (estimated normals).").size(10.0).color(MUTED));
                });
            });
        });
    }

    fn inspector_mesh(&mut self, ctx: &egui::Context, doc: MeshDoc) {
        let a = &doc.analysis;
        let busy = self.job.is_some();
        egui::SidePanel::right("inspector").resizable(true).default_width(310.0).min_width(270.0).max_width(420.0).frame(egui::Frame::new().fill(Color32::from_rgb(22,28,35)).inner_margin(18)).show(ctx,|ui| {
            egui::ScrollArea::vertical().show(ui,|ui| {
                eyebrow(ui,"MODEL");ui.label(RichText::new(&doc.name).size(18.0).strong());ui.add_space(5.0);
                ui.label(RichText::new(format!("{} triangles  ·  {} vertices",number(a.triangles),number(doc.mesh.vertices.len()))).size(11.0).color(MUTED));
                if let Some(path)=&doc.path {ui.label(RichText::new(path.display().to_string()).size(10.0).color(MUTED));}
                ui.add_space(14.0);
                egui::Frame::new().fill(Color32::from_rgb(26,54,47)).corner_radius(8).inner_margin(12).show(ui,|ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(RichText::new("Plane cut").color(ACCENT).strong());
                    ui.label(RichText::new("Clips the mesh and caps the cut. Watertight if the input was already closed.").size(11.0));
                });
                ui.add_space(12.0);eyebrow(ui,"CUTTING PLANE");
                let mut yaw = doc.plane_yaw;
                let mut pitch = doc.plane_pitch;
                let mut offset = doc.plane_offset;
                let mut fine = doc.plane_fine;
                let mut preview = doc.preview_cut;
                let mut side = doc.keep_side;
                let radius = doc.cut_radius();
                ui.add_enabled_ui(!busy && self.preview.is_none(), |ui| {
                    cutting_plane_ui(
                        ui,
                        radius,
                        &mut yaw,
                        &mut pitch,
                        &mut offset,
                        &mut fine,
                        &mut preview,
                        &mut side,
                    );
                    ui.add_space(8.0);
                    if ui
                        .add(primary("Apply cut").min_size(Vec2::new(ui.available_width(), 36.0)))
                        .clicked()
                    {
                        self.apply_mesh_cut(ctx);
                    }
                });
                if let Some(Workspace::Mesh(live)) = &mut self.workspace {
                    live.plane_yaw = yaw;
                    live.plane_pitch = pitch;
                    live.plane_offset = offset;
                    live.plane_fine = fine;
                    live.preview_cut = preview;
                    live.keep_side = side;
                }
                ui.add_space(16.0);ui.separator();ui.add_space(10.0);
                let closed=a.boundary_edges==0 && a.non_manifold_edges==0 && a.degenerate_faces==0 && a.inconsistent_edges==0;
                let title=if closed{"Edges closed"}else{"Needs inspection"};
                egui::Frame::new().fill(if closed{Color32::from_rgb(26,54,47)}else{Color32::from_rgb(54,44,31)}).corner_radius(8).inner_margin(12).show(ui,|ui| {
                    ui.set_min_width(ui.available_width());ui.label(RichText::new(title).color(if closed{ACCENT}else{AMBER}).strong());
                    ui.label(RichText::new(if closed{"No open or non-manifold edges detected."}else{"Review highlighted boundaries before repair."}).size(11.0));
                });
                ui.add_space(12.0);
                metric(ui,"Open boundaries",a.loops.len());metric(ui,"Boundary edges",a.boundary_edges);metric(ui,"Non-manifold edges",a.non_manifold_edges);metric(ui,"Winding conflicts",a.inconsistent_edges);metric(ui,"Zero-area faces",a.degenerate_faces);metric(ui,"Connected parts",a.components);
                if a.ambiguous_boundary_edges>0 {ui.label(RichText::new(format!("{} boundary edges form branched or inconsistent paths and cannot be capped automatically.",number(a.ambiguous_boundary_edges))).color(AMBER).size(11.0));}
                ui.add_space(8.0);ui.label(RichText::new("Self-intersections and non-manifold vertices are not checked. Closed edges alone do not prove a printable solid.").size(10.0).color(MUTED));
                ui.add_space(16.0);ui.separator();ui.add_space(12.0);eyebrow(ui,"OPENINGS");
                ui.add_enabled_ui(!busy && self.preview.is_none(),|ui| {
                    ui.horizontal(|ui|{if ui.small_button("Select all").clicked(){self.selected=(0..a.loops.len()).collect();}
if ui.small_button("Clear").clicked(){self.selected.clear();}ui.label(RichText::new(format!("{} selected",self.selected.len())).size(10.0).color(MUTED));});
                    if a.loops.is_empty(){ui.label(RichText::new("No simple open loops found.").color(MUTED).size(12.0));}
                    egui::ScrollArea::vertical().id_salt("openings").max_height(240.0).show_rows(ui,42.0,a.loops.len(),|ui,range| {
                        for i in range {let boundary=&a.loops[i];let mut selected=self.selected.contains(&i);
                            ui.horizontal(|ui| {
                                if ui.checkbox(&mut selected,"").changed(){if selected{self.selected.insert(i);}else{self.selected.remove(&i);}}
                                let response=ui.selectable_label(selected,format!("Opening {:02}   ·   {} edges",i+1,number(boundary.vertices.len())));
                                if response.clicked(){self.selected.insert(i);self.focus(i);}
                                response.on_hover_text(format!("Perimeter {:.3} model units. Click to focus.",boundary.perimeter));
                            });
                        }
                    });
                    ui.add_space(8.0);
                    if ui.add_enabled(!self.selected.is_empty(),primary("Preview selected caps").min_size(Vec2::new(ui.available_width(),36.0))).clicked(){self.preview_caps(ctx);}
                });
                ui.label(RichText::new("Flat caps · concave loops supported · up to 4,096 edges per opening").color(MUTED).size(10.0));
                if let Some(preview)=&self.preview {
                    ui.add_space(12.0);let count=preview.count;let triangles=preview.faces.len();let notes=preview.notes.clone();
                    egui::Frame::new().stroke(egui::Stroke::new(1.0_f32,Color32::from_rgb(76,179,219))).corner_radius(8).inner_margin(12).show(ui,|ui| {
                        ui.label(RichText::new("REPAIR PREVIEW").size(10.0).color(Color32::LIGHT_BLUE));ui.label(format!("{count} caps · {triangles} new triangles"));
                        ui.checkbox(&mut self.show_preview,"Show proposed surface");ui.label(RichText::new("Check the cap from both sides. Caps are not tested for intersections with other surfaces.").size(10.0).color(MUTED));
                        for note in notes {ui.label(RichText::new(note).size(11.0).color(AMBER));}
                        ui.add_enabled_ui(!busy,|ui|{ui.horizontal(|ui|{if ui.add(primary("Apply repair")).clicked(){self.apply(ctx);}
if ui.button("Discard").clicked(){self.preview=None;self.status="Preview discarded".into();}});});
                    });
                }
                ui.add_space(16.0);ui.separator();ui.add_space(10.0);
                egui::CollapsingHeader::new("Additional repairs").show(ui,|ui| {
                    ui.label(RichText::new("Weld exactly coincident vertices and remove duplicate or zero-area faces. May join touching shells. Undo is available.").size(11.0).color(MUTED));
                    if ui.add_enabled(!busy && self.preview.is_none(),egui::Button::new("Clean exact seams & faces")).clicked(){self.clean(ctx);}
                    ui.add_space(8.0);
                    ui.label(RichText::new("Make neighboring faces agree on orientation. Each part keeps a seed orientation; outward direction is not inferred.").size(11.0).color(MUTED));
                    if ui.add_enabled(!busy && self.preview.is_none() && a.inconsistent_edges > 0 && a.non_manifold_edges == 0 && a.degenerate_faces == 0,egui::Button::new("Make winding consistent")).clicked(){self.fix_winding(ctx);}
                });
                egui::CollapsingHeader::new("Geometry & performance").show(ui,|ui| {
                    let d=doc.mesh.bounds.dimensions();ui.label(format!("Size   {:.3} × {:.3} × {:.3}",d.x,d.y,d.z));ui.label(format!("Area   {:.4} units²",doc.metrics.surface_area));
                    if closed {ui.label(format!("Signed volume   {:.4} units³",doc.metrics.signed_volume));}else{ui.label("Volume unavailable for open / invalid edges");}
                    ui.label(format!("Mesh RAM   {:.0} MB",doc.mesh.bytes() as f64/1e6));ui.label(format!("Viewport buffers   {:.0} MB",(doc.base.bytes+doc.patches.bytes) as f64/1e6));
                    ui.label(RichText::new(format!("Compute: {}",doc.metrics.backend)).size(11.0).color(ACCENT));
                    if !doc.metrics.note.is_empty(){ui.label(RichText::new(&doc.metrics.note).size(10.0).color(AMBER));}
                    ui.label(RichText::new("Topology: parallel Rust CPU. Source units are unchanged. Materials and textures are not imported.").size(10.0).color(MUTED));
                });
            });
        });
    }

    fn viewport(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(16, 21, 28))
                    .inner_margin(0),
            )
            .show(ctx, |ui| match self.workspace.clone() {
                None => self.empty(ui, ctx),
                Some(Workspace::Cloud(doc)) => self.viewport_cloud(ui, doc),
                Some(Workspace::Mesh(doc)) => self.viewport_mesh(ui, doc),
            });
    }

    fn viewport_cloud(&mut self, ui: &mut egui::Ui, doc: CloudDoc) {
        let (rect, response) =
            ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
        self.camera.interact(ui, &response);
        if response.double_clicked() {
            self.camera = Camera::default();
        }
        let navigating = self.fast_navigation
            && (response.dragged()
                || (response.hovered() && ui.input(|i| i.smooth_scroll_delta.y.abs() > 0.1)));
        let painter = ui.painter_at(rect);
        draw_grid(&painter, &self.camera, rect);
        painter.add(egui_wgpu::Callback::new_paint_callback(
            rect,
            viewer::PointDraw {
                scene: doc.scene.clone(),
                matrix: self.camera.matrix(rect.aspect_ratio()),
                plane: doc.plane(),
                cloud: doc.cloud.clone(),
                preview_cut: doc.preview_cut,
                keep_side: doc.keep_side,
                navigation: navigating,
                point_size: 2.0,
            },
        ));
        if doc.preview_cut {
            paint_cut_plane(
                &painter,
                &self.camera,
                rect,
                doc.cloud.bounds.center(),
                doc.cloud.bounds.radius(),
                &doc.plane(),
            );
        }
        let top = rect.min + egui::vec2(20.0, 18.0);
        ui.scope_builder(
            egui::UiBuilder::new().max_rect(egui::Rect::from_min_size(
                top,
                Vec2::new(rect.width() - 40.0, 40.0),
            )),
            |ui| {
                egui::Frame::new()
                    .fill(Color32::from_rgb(27, 35, 44))
                    .corner_radius(8)
                    .inner_margin(8)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Points").strong());
                            ui.separator();
                            if ui.button("Fit  F").clicked() {
                                self.camera = Camera::default();
                            }
                            if ui.button("Top").clicked() {
                                self.camera.pitch = 1.54;
                                self.camera.yaw = 0.0;
                            }
                            if ui.button("Front").clicked() {
                                self.camera.pitch = 0.0;
                                self.camera.yaw = 0.0;
                            }
                        });
                    });
            },
        );
        let bottom = rect.left_bottom() + egui::vec2(22.0, -72.0);
        ui.scope_builder(
            egui::UiBuilder::new().max_rect(egui::Rect::from_min_size(
                bottom,
                Vec2::new(rect.width() - 44.0, 60.0),
            )),
            |ui| {
                ui.checkbox(&mut self.fast_navigation, "Fast navigation")
                    .on_hover_text(
                        "Samples points while moving; restores full density when still.",
                    );
                ui.label(
                    RichText::new(if navigating && doc.scene.points > 500_000 {
                        "Navigation preview · full detail when still"
                    } else {
                        "Point cloud · teal keep / amber remove when highlight is on"
                    })
                    .size(11.0)
                    .color(ACCENT),
                );
                ui.label(
                    RichText::new("Drag to orbit   ·   Right-drag to pan   ·   Scroll to zoom")
                        .size(10.0)
                        .color(MUTED),
                );
            },
        );
    }

    fn viewport_mesh(&mut self, ui: &mut egui::Ui, doc: MeshDoc) {
        let (rect, response) =
            ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
        self.camera.interact(ui, &response);
        if response.double_clicked() {
            self.camera = Camera::default();
        }
        let navigating = self.fast_navigation
            && (response.dragged()
                || (response.hovered() && ui.input(|i| i.smooth_scroll_delta.y.abs() > 0.1)));
        let patch = if self.show_preview {
            self.preview
                .as_ref()
                .map(|p| p.scene.clone())
                .unwrap_or(doc.patches.clone())
        } else {
            doc.patches.clone()
        };
        let painter = ui.painter_at(rect);
        draw_grid(&painter, &self.camera, rect);
        painter.add(egui_wgpu::Callback::new_paint_callback(
            rect,
            viewer::Draw {
                scene: doc.base.clone(),
                patches: patch,
                matrix: self.camera.matrix(rect.aspect_ratio()),
                wire: self.wire,
                navigation: navigating,
                preview: self.preview.is_some() && self.show_preview,
                section: if self.section_on { self.section } else { 2.0 },
            },
        ));
        if doc.preview_cut {
            paint_cut_plane(
                &painter,
                &self.camera,
                rect,
                doc.mesh.bounds.center(),
                doc.mesh.bounds.radius(),
                &doc.plane(),
            );
        }
        if self.boundaries {
            // Bounded overlay work keeps pathological boundary-heavy meshes navigable.
            let mut left = 60_000usize;
            let mut pick: Option<(f32, usize)> = None;
            let pointer = response
                .interact_pointer_pos()
                .filter(|_| response.clicked());
            for (id, boundary) in doc.analysis.loops.iter().enumerate() {
                if left == 0 {
                    break;
                }
                let selected = self.selected.contains(&id);
                let color = if selected {
                    Color32::from_rgb(255, 215, 135)
                } else {
                    AMBER
                };
                for (&a, &b) in boundary
                    .vertices
                    .iter()
                    .zip(boundary.vertices.iter().cycle().skip(1))
                    .take(boundary.vertices.len())
                {
                    if left == 0 {
                        break;
                    }
                    left -= 1;
                    let pa = doc.mesh.bounds.normalized(doc.mesh.vertices[a as usize]);
                    let pb = doc.mesh.bounds.normalized(doc.mesh.vertices[b as usize]);
                    if self.section_on && (pa[2] > self.section || pb[2] > self.section) {
                        continue;
                    }
                    if let (Some(a), Some(b)) =
                        (self.camera.project(pa, rect), self.camera.project(pb, rect))
                    {
                        painter.line_segment(
                            [a, b],
                            egui::Stroke::new(if selected { 3.0_f32 } else { 1.7_f32 }, color),
                        );
                        if let Some(p) = pointer {
                            let delta = b - a;
                            let t =
                                ((p - a).dot(delta) / delta.length_sq().max(0.001)).clamp(0.0, 1.0);
                            let distance = p.distance(a + delta * t);
                            if distance < 10.0 && pick.is_none_or(|(d, _)| distance < d) {
                                pick = Some((distance, id));
                            }
                        }
                    }
                }
                if let Some(center) = self
                    .camera
                    .project(doc.mesh.bounds.normalized(boundary.center), rect)
                    && rect.shrink(60.0).contains(center)
                {
                    painter.text(
                        center,
                        egui::Align2::CENTER_CENTER,
                        format!("{:02}", id + 1),
                        egui::FontId::proportional(11.0),
                        color,
                    );
                }
            }
            if self.job.is_none()
                && self.preview.is_none()
                && let Some((_, id)) = pick
            {
                if !ui.input(|i| i.modifiers.shift) {
                    self.selected.clear();
                }
                self.selected.insert(id);
            }
        }
        let top = rect.min + egui::vec2(20.0, 18.0);
        ui.scope_builder(
            egui::UiBuilder::new().max_rect(egui::Rect::from_min_size(
                top,
                Vec2::new(rect.width() - 40.0, 40.0),
            )),
            |ui| {
                egui::Frame::new()
                    .fill(Color32::from_rgb(27, 35, 44))
                    .corner_radius(8)
                    .inner_margin(8)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if ui.selectable_label(!self.wire, "Solid").clicked() {
                                self.wire = false;
                            }
                            if ui.selectable_label(self.wire, "Wireframe").clicked() {
                                self.wire = true;
                            }
                            ui.separator();
                            ui.checkbox(&mut self.boundaries, "Openings");
                            ui.separator();
                            if ui.button("Fit  F").clicked() {
                                self.camera = Camera::default();
                            }
                            if ui.button("Top").clicked() {
                                self.camera.pitch = 1.54;
                                self.camera.yaw = 0.0;
                            }
                            if ui.button("Front").clicked() {
                                self.camera.pitch = 0.0;
                                self.camera.yaw = 0.0;
                            }
                        });
                    });
            },
        );
        let bottom = rect.left_bottom() + egui::vec2(22.0, -96.0);
        ui.scope_builder(egui::UiBuilder::new().max_rect(egui::Rect::from_min_size(bottom,Vec2::new(rect.width()-44.0,82.0))),|ui|{
                ui.horizontal(|ui|{ui.checkbox(&mut self.section_on,"Section view");if self.section_on {ui.add(egui::Slider::new(&mut self.section,-1.0..=1.0).show_value(false).text("Z"));}ui.checkbox(&mut self.fast_navigation,"Fast navigation").on_hover_text("Samples triangles while moving; restores every triangle when still.");});
                ui.label(RichText::new(if navigating && doc.base.triangles>500_000{"Navigation preview · full detail when still"}else{"Full mesh detail · original coordinates preserved"}).size(11.0).color(ACCENT));
                ui.label(RichText::new("Drag to orbit   ·   Right-drag to pan   ·   Scroll to zoom   ·   Click an amber edge to select").size(10.0).color(MUTED));
                if self.boundaries {ui.label(RichText::new("Openings shown through surfaces · overlay limited to 60,000 edges").size(10.0).color(MUTED));}
            });
    }
    fn empty(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let rect = ui.max_rect();
        let painter = ui.painter();
        for i in 0..28 {
            let x = rect.left() + i as f32 * 55.0;
            painter.line_segment(
                [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
                egui::Stroke::new(0.4_f32, Color32::from_rgb(30, 38, 47)),
            );
        }
        for i in 0..20 {
            let y = rect.top() + i as f32 * 55.0;
            painter.line_segment(
                [egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
                egui::Stroke::new(0.4_f32, Color32::from_rgb(30, 38, 47)),
            );
        }
        let content = egui::Rect::from_center_size(rect.center(), Vec2::new(540.0, 370.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(content),|ui|{ui.vertical_centered(|ui|{
            ui.label(RichText::new("MESHES AND POINT CLOUDS").color(ACCENT).size(11.0));ui.add_space(18.0);
            ui.label(RichText::new("Find the gaps.\nCut what you keep.").size(40.0).strong());ui.add_space(18.0);
            ui.label(RichText::new("Inspect STL/OBJ repairs or LAS/LAZ clouds with an oriented\ncutting plane - preview keep vs remove before you export.").size(14.0).color(MUTED));ui.add_space(26.0);
            ui.add_enabled_ui(self.job.is_none(),|ui|{if ui.add(primary("Open a file…").min_size(Vec2::new(180.0,44.0))).clicked(){self.choose_open(ctx);}ui.add_space(10.0);if ui.button("Explore a practice mesh").clicked(){self.open(None,ctx);}ui.add_space(6.0);if ui.button("Explore a practice cloud").clicked(){self.open_demo_cloud(ctx);}});
            ui.add_space(24.0);ui.label(RichText::new("Or drop STL / OBJ / 3MF / LAS / LAZ anywhere in this window").size(12.0).color(MUTED));ui.add_space(8.0);ui.label(RichText::new("LOCAL FILES   ·   NATIVE RUST   ·   GPU ACCELERATED").size(9.0).color(MUTED));
        });});
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll();
        if let Some(initial) = self.initial.take() {
            self.open(initial, ctx);
        }
        if ctx.input(|i| i.viewport().close_requested())
            && !self.allow_close
            && (self.workspace.as_ref().is_some_and(|d| d.dirty())
                || self.preview.is_some()
                || self.job.is_some())
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.pending = Some(Pending::Close);
        }
        if self.job.is_none() && self.pending.is_none() {
            if let Some(path) =
                ctx.input(|i| i.raw.dropped_files.first().and_then(|f| f.path.clone()))
            {
                self.request_open(Some(path), ctx);
            }
            if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::O)) {
                self.choose_open(ctx);
            }
            if ctx.input_mut(|i| {
                i.consume_key(
                    egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
                    egui::Key::S,
                )
            }) && self.preview.is_none()
            {
                self.export(ctx);
            }
            if ctx.input_mut(|i| {
                i.consume_key(
                    egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
                    egui::Key::Z,
                )
            }) {
                self.redo();
            } else if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Z)) {
                self.undo();
            }
            if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::F)) {
                self.camera = Camera::default();
            }
            if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::W)) {
                self.wire = !self.wire;
            }
            if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
                self.preview = None;
                self.selected.clear();
            }
        }
        self.toolbar(ctx);
        self.statusbar(ctx);
        self.inspector(ctx);
        self.viewport(ctx);
        if let Some(message) = self.error.clone() {
            egui::Window::new("Operation could not complete")
                .collapsible(false)
                .resizable(false)
                .default_width(440.0)
                .show(ctx, |ui| {
                    ui.label(message);
                    ui.add_space(10.0);
                    if ui.button("Dismiss").clicked() {
                        self.error = None;
                    }
                });
        }
        if self.pending.is_some() {
            egui::Modal::new(egui::Id::new("discard_changes")).show(ctx,|ui| {
            ui.set_max_width(380.0);ui.heading("Leave this document?");ui.label("Unexported changes and any running operation will be discarded. Your source file is preserved.");ui.add_space(12.0);
            ui.horizontal(|ui|{if ui.button("Keep working").clicked(){self.pending=None;}
if ui.button("Discard and continue").clicked(){if let Some(job)=&self.job{job.task.cancel();}match self.pending.take(){Some(Pending::Open(path))=>self.open(path,ctx),Some(Pending::Close)=>{self.allow_close=true;ctx.send_viewport_cmd(egui::ViewportCommand::Close);},None=>{}}}});
        });
        }
        egui::Window::new("Controls & shortcuts").open(&mut self.help).show(ctx,|ui|{
            for (key,action) in [("Left drag","Orbit"),("Right drag / Shift drag","Pan"),("Scroll","Zoom"),("F / double click","Fit model"),("W","Wireframe (mesh)"),("Click amber boundary","Select opening"),("Shift-click boundary","Add to selection"),("Ctrl/Cmd + O","Open mesh or cloud"),("Ctrl/Cmd + Z","Undo / discard preview"),("Ctrl/Cmd + Shift + Z","Redo"),("Ctrl/Cmd + Shift + S","Export a copy"),("Escape","Discard preview / clear selection")] {ui.horizontal(|ui|{ui.label(RichText::new(key).strong());ui.label(action);});}
            ui.separator();ui.label("Two change steps are kept in undo history. Point-cloud undo stores keep-masks only. Export a copy before opening another file.");
        });
        if self.job.is_some() {
            ctx.request_repaint_after(Duration::from_millis(80));
        }
        if self.smoke && self.workspace.is_some() && self.job.is_none() {
            let ready = self.smoke_ready.get_or_insert_with(Instant::now);
            if ready.elapsed() > Duration::from_secs(2) {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            } else {
                ctx.request_repaint();
            }
        }
    }
}

fn primary(text: &str) -> egui::Button<'_> {
    egui::Button::new(
        RichText::new(text)
            .color(Color32::from_rgb(12, 33, 28))
            .strong(),
    )
    .fill(ACCENT)
    .corner_radius(6)
    .min_size(Vec2::new(0.0, 30.0))
}
fn eyebrow(ui: &mut egui::Ui, text: &str) {
    ui.label(RichText::new(text).size(10.0).color(MUTED).strong());
    ui.add_space(6.0);
}
fn metric(ui: &mut egui::Ui, label: &str, value: usize) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(12.0).color(MUTED));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(number(value)).size(13.0).strong().color(
                if value > 0 && label != "Connected parts" {
                    AMBER
                } else {
                    Color32::from_rgb(221, 230, 237)
                },
            ));
        });
    });
}
fn number(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}
fn theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = Color32::from_rgb(22, 28, 35);
    visuals.window_fill = Color32::from_rgb(29, 37, 46);
    visuals.override_text_color = Some(Color32::from_rgb(221, 230, 237));
    visuals.selection.bg_fill = Color32::from_rgb(42, 83, 74);
    visuals.selection.stroke = egui::Stroke::new(1.0_f32, ACCENT);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(36, 46, 57);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(53, 68, 80);
    visuals.widgets.active.bg_fill = Color32::from_rgb(48, 85, 76);
    ctx.set_visuals(visuals);
    ctx.style_mut(|s| {
        s.spacing.item_spacing = Vec2::new(8.0, 8.0);
        s.spacing.button_padding = Vec2::new(10.0, 7.0);
        s.animation_time = 0.12;
    });
}
fn draw_grid(painter: &egui::Painter, camera: &Camera, rect: egui::Rect) {
    for i in -10..=10 {
        let t = i as f32 * 0.25;
        for (a, b) in [
            ([t, -2.5, -0.85], [t, 2.5, -0.85]),
            ([-2.5, t, -0.85], [2.5, t, -0.85]),
        ] {
            if let (Some(a), Some(b)) = (camera.project(a, rect), camera.project(b, rect)) {
                painter.line_segment(
                    [a, b],
                    egui::Stroke::new(0.5_f32, Color32::from_rgb(32, 43, 53)),
                );
            }
        }
    }
}
