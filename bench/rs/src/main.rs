//! The usls (MIT) cells: usls-bench <usls|usls+par> <mode> <model> <threads> <source>.
use anyhow::{Context, Result};
use serde_json::json;
use std::{io::Write, path::PathBuf, sync::Mutex, time::Instant};
use usls::{inputs, models::DFINE, Config, DataLoader, Image, Model, Module, ResizeModeType, X};

const CONF: f32 = 0.25;
const WARMUP: usize = 10;

fn mark(name: &str) -> Result<()> {
    println!("@{name}");
    Ok(std::io::stdout().flush()?)
}

fn config(model: &str, threads: usize, conf: f32) -> Result<Config> {
    Config::d_fine_n_coco()
        .with_model_file(model)
        .with_resize_mode_type(ResizeModeType::FitExact)
        .with_class_confs(&[conf])
        .with_num_dry_run_all(0)
        .with_graph_opt_level_all(3)
        .with_num_intra_threads_all(threads)
        .commit()
}

fn files(folder: &str) -> Result<Vec<PathBuf>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(folder)?
        .map(|e| Ok(e?.path()))
        .collect::<Result<_>>()?;
    paths.sort();
    Ok(paths)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2] + v[(v.len() - 1) / 2]) / 2.0
}

fn steady(model: &str, threads: usize, source: &str) -> Result<()> {
    let (mut net, mut engines) = DFINE::build(config(model, threads, CONF)?)?;
    let mut rows: [Vec<f64>; 5] = Default::default();
    for path in files(source)? {
        let mut at = vec![Instant::now()];
        let image = [Image::try_read(&path)?];
        at.push(Instant::now());
        net.run(&mut engines, &image)?;
        at.push(Instant::now());
        // The library times its three stages together, so prepare and model are run once more alone.
        let x = net.processor.process(&image)?;
        at.push(Instant::now());
        let size = X::from(vec![640f32, 640.]).insert_axis(0)?;
        engines.run(&Module::Model, inputs![&x, size]?)?;
        at.push(Instant::now());
        let ms: Vec<f64> = at.windows(2).map(|w| (w[1] - w[0]).as_secs_f64() * 1e3).collect();
        for (row, v) in rows.iter_mut().zip([
            ms[0],
            ms[2],
            ms[3],
            (ms[1] - ms[2] - ms[3]).max(0.),
            ms[0] + ms[1],
        ]) {
            row.push(v);
        }
    }
    let [d, p, m, a, t] = rows.map(|r| median(r[WARMUP..].to_vec()));
    println!("{}", json!({"decode_ms": d, "prepare_ms": p, "model_ms": m, "after_ms": a, "total_ms": t}));
    Ok(())
}

fn count(ys: &[usls::Y]) -> usize {
    ys.iter().map(|y| y.hbbs.len()).sum()
}

/// One single-threaded session per core, images handed out from a shared list.
fn parallel(model: &str, source: &str) -> Result<(usize, usize)> {
    let paths = files(source)?;
    let next = Mutex::new(paths.iter());
    let cores = std::thread::available_parallelism()?.get();
    let found: Vec<usize> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..cores)
            .map(|_| {
                s.spawn(|| -> Result<usize> {
                    let mut net = DFINE::new(config(model, 1, CONF)?)?;
                    let mut boxes = 0;
                    loop {
                        let Some(path) = next.lock().unwrap().next() else {
                            return Ok(boxes);
                        };
                        boxes += count(&net.forward(&[Image::try_read(path)?])?);
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().expect("worker"))
            .collect::<Result<_>>()
    })?;
    Ok((paths.len(), found.iter().sum()))
}

/// Detections as COCO-style rows, for the accuracy job.
fn dump(model: &str, threads: usize, source: &str) -> Result<()> {
    let mut net = DFINE::new(config(model, threads, 0.001)?)?;
    let mut rows = Vec::new();
    for path in files(source)? {
        let id: u64 = path.file_stem().and_then(|s| s.to_str()).context("name")?.parse()?;
        for y in net.forward(&[Image::try_read(&path)?])? {
            for b in y.hbbs {
                let (x1, y1, x2, y2) = b.xyxy();
                rows.push(json!([id, b.id(), b.confidence(), x1, y1, x2, y2]));
            }
        }
    }
    println!("{}", json!(rows));
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let [_, engine, mode, model, threads, source] = &args[..] else {
        anyhow::bail!("usage: usls-bench <engine> <mode> <model> <threads> <source>");
    };
    let threads: usize = threads.parse()?;
    match mode.as_str() {
        "steady" => return steady(model, threads, source),
        "json" => return dump(model, threads, source),
        _ => {}
    }
    let start = Instant::now();
    if engine == "usls+par" {
        let (items, boxes) = parallel(model, source)?;
        println!("{}", json!({"loop_s": start.elapsed().as_secs_f64(), "items": items, "boxes": boxes, "conf": CONF}));
        return Ok(());
    }
    let mut net = DFINE::new(config(model, threads, CONF)?)?;
    mark("loaded")?;
    if mode == "cold" {
        let boxes = count(&net.forward(&[Image::try_read(source)?])?);
        mark("first")?;
        println!("{}", json!({ "boxes": boxes }));
        return Ok(());
    }
    let (start, mut items, mut boxes) = (Instant::now(), 0, 0);
    let loader = DataLoader::new(source.as_str())?.with_batch(1).with_progress_bar(false).stream()?;
    for images in &loader {
        items += images.len();
        boxes += count(&net.forward(&images)?);
    }
    println!("{}", json!({"loop_s": start.elapsed().as_secs_f64(), "items": items, "boxes": boxes, "conf": CONF}));
    Ok(())
}
