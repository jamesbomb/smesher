#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

mod app;
mod viewer;

use anyhow::{Context, Result, bail};
use meshfixer::{
    cloud::KeepMask,
    compute::{self, Gpu},
    io, mesh, meshing, repair,
    task::Task,
    topology,
};
use std::{
    ffi::OsString,
    io::{Write, stderr},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

/// Live stderr progress bar while a background Task is updating.
fn with_cli_progress<T>(task: &Task, work: impl FnOnce() -> Result<T>) -> Result<T> {
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);
    let watch = task.clone();
    let started = Instant::now();
    let reporter = thread::spawn(move || {
        let width = 28usize;
        while !stop_flag.load(Ordering::Relaxed) {
            let progress = watch.progress.lock().unwrap().clone();
            let filled = ((progress.fraction * width as f32).round() as usize).min(width);
            let bar: String = std::iter::repeat_n('█', filled)
                .chain(std::iter::repeat_n('░', width - filled))
                .collect();
            let stage = if progress.stage.is_empty() {
                "Working…"
            } else {
                progress.stage.as_str()
            };
            // Truncate long stage labels so the line stays on one terminal row.
            let stage: String = if stage.chars().count() > 52 {
                format!("{}…", stage.chars().take(51).collect::<String>())
            } else {
                stage.to_string()
            };
            let _ = write!(
                stderr(),
                "\r\x1b[2K[{bar}] {:>3.0}%  {stage}  ({:.0}s total)",
                progress.fraction * 100.0,
                started.elapsed().as_secs_f32()
            );
            let _ = stderr().flush();
            thread::sleep(Duration::from_millis(80));
        }
        let _ = writeln!(stderr());
    });
    let result = work();
    stop.store(true, Ordering::Relaxed);
    let _ = reporter.join();
    result
}

fn parse_mesh_params(rest: &[OsString]) -> Result<meshing::MeshParams> {
    let mut p = meshing::MeshParams::default();
    let mut i = 0;
    while i < rest.len() {
        let flag = rest[i].to_string_lossy();
        let (key, inline) = if let Some((k, v)) = flag.split_once('=') {
            (k.to_string(), Some(v.to_string()))
        } else {
            (flag.to_string(), None)
        };
        let need = |name: &str| -> Result<String> {
            if let Some(v) = &inline {
                return Ok(v.clone());
            }
            let v = rest
                .get(i + 1)
                .with_context(|| format!("{name} needs a value"))?
                .to_string_lossy()
                .to_string();
            Ok(v)
        };
        match key.as_str() {
            "--algo" => {
                p.algo = need("--algo")?.parse()?;
                i += if inline.is_some() { 1 } else { 2 };
            }
            "--depth" => {
                p.poisson_depth = need("--depth")?.parse().context("Invalid --depth")?;
                anyhow::ensure!(
                    (meshing::MIN_POISSON_DEPTH..=meshing::MAX_POISSON_DEPTH)
                        .contains(&p.poisson_depth),
                    "depth must be {}–{}",
                    meshing::MIN_POISSON_DEPTH,
                    meshing::MAX_POISSON_DEPTH
                );
                i += if inline.is_some() { 1 } else { 2 };
            }
            "--radius" => {
                p.bpa_radius = need("--radius")?.parse().context("Invalid --radius")?;
                i += if inline.is_some() { 1 } else { 2 };
            }
            "--threads" => {
                p.threads = need("--threads")?.parse().context("Invalid --threads")?;
                i += if inline.is_some() { 1 } else { 2 };
            }
            "--voxel" => {
                p.voxel_size = need("--voxel")?.parse().context("Invalid --voxel")?;
                i += if inline.is_some() { 1 } else { 2 };
            }
            "--screening" => {
                p.screening = need("--screening")?
                    .parse()
                    .context("Invalid --screening")?;
                i += if inline.is_some() { 1 } else { 2 };
            }
            "--cg-iters" => {
                p.cg_iters = need("--cg-iters")?.parse().context("Invalid --cg-iters")?;
                i += if inline.is_some() { 1 } else { 2 };
            }
            "--cuda" => {
                #[cfg(all(target_os = "windows", feature = "cuda"))]
                {
                    p.use_cuda = true;
                    i += 1;
                }
                #[cfg(not(all(target_os = "windows", feature = "cuda")))]
                {
                    bail!(
                        "--cuda requires a Windows build with the `cuda` feature \
                         (accelerates voxel preprocess only — not the Poisson solve)"
                    );
                }
            }
            other => bail!("Unknown argument: {other}"),
        }
    }
    Ok(meshing::normalize_params(p))
}

/// Release Windows builds use the GUI subsystem, so a bare PowerShell launch has no
/// console. Attach (or allocate) one for CLI modes so progress and errors are visible.
#[cfg(all(target_os = "windows", not(debug_assertions)))]
fn ensure_windows_cli_console(first_arg: &str) {
    const CLI: &[&str] = &[
        "--help",
        "-h",
        "--inspect",
        "--repair",
        "--convert",
        "--mesh-cloud",
        "--generate-demo",
        "--gpu-self-test",
        "--smoke",
    ];
    if !CLI.contains(&first_arg) {
        return;
    }

    type BOOL = i32;
    type HANDLE = *mut core::ffi::c_void;
    const ATTACH_PARENT_PROCESS: u32 = 0xFFFF_FFFF;
    const STD_INPUT_HANDLE: u32 = 0xFFFF_FFF6; // -10
    const STD_OUTPUT_HANDLE: u32 = 0xFFFF_FFF5; // -11
    const STD_ERROR_HANDLE: u32 = 0xFFFF_FFF4; // -12

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AttachConsole(dw_process_id: u32) -> BOOL;
        fn AllocConsole() -> BOOL;
        fn SetStdHandle(n_std_handle: u32, h_handle: HANDLE) -> BOOL;
    }

    unsafe {
        if AttachConsole(ATTACH_PARENT_PROCESS) == 0 {
            let _ = AllocConsole();
        }
    }

    // GUI-subsystem processes start with null stdio; point CRT/Rust at the console.
    // into_raw_handle() consumes the File without closing, so SetStdHandle keeps it.
    use std::os::windows::io::IntoRawHandle;
    if let Ok(out) = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("CONOUT$")
    {
        let handle = out.into_raw_handle();
        unsafe {
            let _ = SetStdHandle(STD_OUTPUT_HANDLE, handle);
        }
    }
    if let Ok(err) = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("CONOUT$")
    {
        let handle = err.into_raw_handle();
        unsafe {
            let _ = SetStdHandle(STD_ERROR_HANDLE, handle);
        }
    }
    if let Ok(inp) = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("CONIN$")
    {
        use std::os::windows::io::IntoRawHandle;
        let handle = inp.into_raw_handle();
        unsafe {
            let _ = SetStdHandle(STD_INPUT_HANDLE, handle);
        }
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("Smesher: {error:#}");
        #[cfg(target_os = "windows")]
        {
            let args: Vec<_> = std::env::args().collect();
            let cli = args.get(1).is_some_and(|a| {
                matches!(
                    a.as_str(),
                    "--help"
                        | "-h"
                        | "--inspect"
                        | "--repair"
                        | "--convert"
                        | "--mesh-cloud"
                        | "--generate-demo"
                        | "--gpu-self-test"
                        | "--smoke"
                )
            });
            // Double-click / GUI launch: surface the failure in a dialog.
            // CLI: prefer the console (or a dialog if there still is none).
            if args.len() <= 1 || !cli {
                rfd::MessageDialog::new()
                    .set_title("Smesher could not start")
                    .set_description(format!("{error:#}"))
                    .set_level(rfd::MessageLevel::Error)
                    .show();
            }
        }
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let first = args
        .first()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    #[cfg(all(target_os = "windows", not(debug_assertions)))]
    ensure_windows_cli_console(&first);
    match first.as_str() {
        "--help" | "-h" => {
            println!(
                "Smesher\n\n  smesher [file.stl|obj|3mf|las|laz] Open the native workspace\n  smesher --demo                Open a practice mesh\n  smesher --inspect FILE [--cpu] Analyze and print a JSON report\n  smesher --repair IN OUT --all Cap every supported loop and export\n  smesher --convert IN OUT [mesh flags]  Mesh convert; vertex-only OBJ → surface mesh\n  smesher --mesh-cloud IN OUT [mesh flags]  LAS/LAZ/vertex-OBJ → STL/OBJ/3MF\n    flags: --algo kazhdan|poisson|bpa  --depth N  --radius R  --threads N\n           --voxel S  --screening F  --cg-iters N  --cuda (Windows preprocess)\n  smesher --generate-demo FILE  Write the practice STL / OBJ\n  smesher --gpu-self-test       Compare actual GPU metrics against CPU\n  smesher --smoke               Load, render and close a practice mesh"
            );
            return Ok(());
        }
        "--convert" => {
            let input = PathBuf::from(args.get(1).context("Supply an input mesh path")?);
            let output = PathBuf::from(args.get(2).context("Supply an output mesh path")?);
            let params = parse_mesh_params(&args[3..])?;
            let task = Task::default();
            match io::load_scene(&input, &task)? {
                io::SceneLoad::Mesh(mesh) => {
                    io::save(&output, &mesh, &[], &task)?;
                    println!(
                        "Converted {} → {} ({} triangles)",
                        input.display(),
                        output.display(),
                        mesh.faces.len()
                    );
                }
                io::SceneLoad::Cloud(cloud) => {
                    let n = cloud.len();
                    let keep = KeepMask::all(n);
                    eprintln!(
                        "Estimate: {}",
                        meshing::estimate_mesh_job(n, &params).summary_line()
                    );
                    let mesh = with_cli_progress(&task, || {
                        meshing::cloud_to_mesh(&cloud, &keep, params.clone(), &task)
                    })?;
                    io::save(&output, &mesh, &[], &task)?;
                    println!(
                        "Meshed vertex-only cloud {} → {} ({} tris from {} pts, algo {})\n\
                         Local frame (m) relative to origin [{:.3}, {:.3}, {:.3}]",
                        input.display(),
                        output.display(),
                        mesh.faces.len(),
                        n,
                        params.algo,
                        cloud.origin[0],
                        cloud.origin[1],
                        cloud.origin[2]
                    );
                }
            }
            return Ok(());
        }
        "--mesh-cloud" => {
            let input =
                PathBuf::from(args.get(1).context("Supply an input LAS/LAZ/OBJ path")?);
            let output = PathBuf::from(args.get(2).context("Supply an output STL/OBJ/3MF path")?);
            let params = parse_mesh_params(&args[3..])?;
            let task = Task::default();
            let (n, origin, mesh) = with_cli_progress(&task, || {
                let cloud = io::load_point_cloud(&input, &task)?;
                let n = cloud.len();
                let origin = cloud.origin;
                let est = meshing::estimate_mesh_job(n, &params);
                eprintln!("Estimate: {}", est.summary_line());
                let keep = KeepMask::all(n);
                let mesh = meshing::cloud_to_mesh(&cloud, &keep, params.clone(), &task)?;
                Ok((n, origin, mesh))
            })?;
            io::save(&output, &mesh, &[], &task)?;
            println!(
                "Meshed {} → {} ({} tris from {} pts, algo {}, depth {})\n\
                 Local frame (m) relative to origin [{:.3}, {:.3}, {:.3}]",
                input.display(),
                output.display(),
                mesh.faces.len(),
                n,
                params.algo,
                params.poisson_depth,
                origin[0],
                origin[1],
                origin[2]
            );
            return Ok(());
        }
        "--inspect" | "--repair" => {
            let path = PathBuf::from(args.get(1).context("Supply an input mesh path")?);
            let task = Task::default();
            let start = Instant::now();
            let mesh = io::load(&path, &task)?;
            let loaded = start.elapsed();
            let analysis = topology::analyze(&mesh, &[], &task)?;
            let analyzed = start.elapsed();
            let gpu = if args.iter().any(|a| a == "--cpu") {
                None
            } else {
                Gpu::headless().ok()
            };
            let metrics = if args.iter().any(|a| a == "--cpu") {
                compute::cpu(&mesh, &[], &task)?
            } else {
                compute::measure(&mesh, &[], gpu.as_ref(), &task)?
            };
            let mut report = serde_json::json!({"file":path,"vertices":mesh.vertices.len(),"mesh_bytes":mesh.bytes(),"bounds":mesh.bounds,"analysis":analysis,"metrics":metrics,"seconds":{"load":loaded.as_secs_f64(),"topology":(analyzed-loaded).as_secs_f64(),"total":start.elapsed().as_secs_f64()}});
            if first == "--repair" {
                anyhow::ensure!(
                    args.iter().any(|a| a == "--all"),
                    "Use --all to explicitly cap all supported openings."
                );
                let output = PathBuf::from(args.get(2).context("Supply a new output path")?);
                let mut added = Vec::new();
                let mut skipped = Vec::new();
                for (i, boundary) in analysis.loops.iter().enumerate() {
                    match repair::cap(&mesh, &boundary.vertices) {
                        Ok(cap) => added.extend(cap),
                        Err(e) => skipped.push(format!("Opening {}: {e}", i + 1)),
                    }
                }
                anyhow::ensure!(
                    !added.is_empty(),
                    "No supported openings were found; no file was written."
                );
                let after = topology::analyze(&mesh, &added, &task)?;
                io::save(&output, &mesh, &added, &task)?;
                report["repair"] = serde_json::json!({"output":output,"triangles_added":added.len(),"skipped":skipped,"after":after});
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
            return Ok(());
        }
        "--generate-demo" => {
            io::save(
                &PathBuf::from(args.get(1).context("Supply an output path")?),
                &mesh::demo(),
                &[],
                &Task::default(),
            )?;
            return Ok(());
        }
        "--gpu-self-test" => {
            let mesh = mesh::demo();
            let task = Task::default();
            let gpu = Gpu::headless()?;
            let cpu = compute::cpu(&mesh, &[], &task)?;
            let actual = compute::measure(&mesh, &[], Some(&gpu), &task)?;
            anyhow::ensure!(
                !actual.backend.starts_with("CPU"),
                "GPU was not used: {}",
                actual.note
            );
            let area_error = (actual.surface_area - cpu.surface_area).abs() / cpu.surface_area;
            let volume_error =
                (actual.signed_volume - cpu.signed_volume).abs() / cpu.signed_volume.abs();
            anyhow::ensure!(
                area_error < 1e-5 && volume_error < 1e-5,
                "GPU/CPU metric mismatch"
            );
            println!(
                "{}",
                serde_json::to_string_pretty(
                    &serde_json::json!({"backend":actual.backend,"area_relative_error":area_error,"volume_relative_error":volume_error,"passed":true})
                )?
            );
            return Ok(());
        }
        _ => {}
    }
    let smoke = first == "--smoke";
    let initial = if first == "--demo" || smoke {
        Some(None)
    } else if first.is_empty() {
        None
    } else if first.starts_with('-') {
        bail!("Unknown option. Run --help.");
    } else {
        Some(Some(PathBuf::from(&args[0])))
    };
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Smesher")
            .with_inner_size([1440.0, 920.0])
            .with_min_inner_size([1000.0, 640.0])
            .with_app_id("smesher")
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        depth_buffer: 32,
        multisampling: 0,
        ..Default::default()
    };
    eframe::run_native(
        "Smesher",
        options,
        Box::new(move |cc| Ok(Box::new(app::App::new(cc, initial, smoke)))),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}
