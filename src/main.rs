mod dataset;
mod error;
mod gpu;
mod gui;
mod lod;
mod query;
mod render;
mod scene;
#[cfg(test)]
mod tests;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use dataset::{Dataset, MaskInput};
use error::fault;
use scene::{Scale, Scene};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Parser)]
#[command(
    name = "hmv",
    version,
    about = "Height_Map_Viewer — local 3D terrain debugger"
)]
struct Cli {
    #[arg(
        long,
        global = true,
        help = "Emit a single versioned JSON result or error"
    )]
    json: bool,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Validate PNGs and build or reuse an indexed terrain cache.
    Prepare(Prepare),
    /// Report terrain, layers, physical scale, and valid pixel coordinates.
    Info(Cache),
    /// Inspect exact source samples and physical slope at one pixel.
    Probe {
        #[command(flatten)]
        cache: Cache,
        #[arg(long, value_parser = pixel)]
        pixel: [u32; 2],
    },
    /// Scan a half-open source rectangle for metrics and exact mask matches.
    Region {
        #[command(flatten)]
        cache: Cache,
        #[arg(long,value_parser = rect)]
        rect: [u32; 4],
        #[arg(long)]
        mask: Option<String>,
        #[arg(long)]
        match_value: Option<u8>,
    },
    /// Open an interactive window for a cache, a scene, or raw PNGs.
    View(View),
    /// Render a settled camera offscreen to a PNG.
    Render(Render),
}

#[derive(Args, Clone)]
struct Inputs {
    #[arg(long, value_name = "PNG")]
    height: PathBuf,
    #[arg(long="mask", value_name="NAME=PNG", value_parser=parse_mask)]
    masks: Vec<MaskInput>,
    #[arg(long="match", value_name="NAME=BYTE", value_parser=parse_match)]
    matches: Vec<(String, u8)>,
    /// Include values at or above the specified byte.
    #[arg(long, value_name="NAME=BYTE", value_parser=parse_match)]
    min_match: Vec<(String, u8)>,
}

impl Inputs {
    fn masks(&self) -> Result<Vec<MaskInput>> {
        let mut masks = self.masks.clone();
        let mut seen = std::collections::HashSet::new();
        let rules = self
            .matches
            .iter()
            .map(|(name, value)| (name, value, false))
            .chain(
                self.min_match
                    .iter()
                    .map(|(name, value)| (name, value, true)),
            );
        for (name, value, at_least) in rules {
            let Some(mask) = masks.iter_mut().find(|l| &l.name == name) else {
                return Err(fault(
                    "UNKNOWN_LAYER",
                    format!("Match rule refers to unknown layer {name:?}."),
                ));
            };
            if !seen.insert(name) {
                return Err(fault(
                    "INVALID_LAYER",
                    format!("Repeated match rule for {name:?}."),
                ));
            }
            mask.match_value = *value;
            mask.match_at_least = at_least;
        }
        Ok(masks)
    }
}

#[derive(Args)]
struct Prepare {
    #[command(flatten)]
    inputs: Inputs,
    #[arg(long)]
    out: PathBuf,
    /// Use the 100 km × 100 km editor example instead of the 200 km × 200 km default.
    #[arg(long, value_parser = ["editor-example"])]
    preset: Option<String>,
    #[arg(long)]
    width_m: Option<f64>,
    #[arg(long)]
    depth_m: Option<f64>,
    #[arg(long)]
    elevation_range_m: Option<f64>,
    #[arg(long, allow_hyphen_values = true)]
    elevation_offset_m: Option<f64>,
    #[arg(long)]
    strict: bool,
}

#[derive(Args)]
struct Cache {
    dataset: PathBuf,
    /// Verify source content hashes (ordinary opens only need the cache).
    #[arg(long)]
    strict: bool,
}

#[derive(Args, Default)]
struct Location {
    dataset: Option<PathBuf>,
    #[arg(long)]
    scene: Option<PathBuf>,
    #[arg(long, value_parser=pixel)]
    at: Option<[u32; 2]>,
    #[arg(long)]
    distance_m: Option<f32>,
    #[arg(long, allow_hyphen_values = true)]
    yaw_deg: Option<f32>,
    #[arg(long, allow_hyphen_values = true)]
    pitch_deg: Option<f32>,
    /// Show sea level at this physical elevation in meters (default for new scenes: 1280).
    #[arg(long, allow_negative_numbers = true, conflicts_with = "no_sea_level")]
    sea_level_m: Option<f64>,
    /// Hide the water plane and render terrain only.
    #[arg(long)]
    no_sea_level: bool,
    #[arg(long)]
    strict: bool,
}

#[derive(Args)]
struct BudgetArgs {
    #[arg(long,default_value_t=512,value_parser=clap::value_parser!(u64).range(1..=65536))]
    cpu_budget_mib: u64,
    #[arg(long,default_value_t=256,value_parser=clap::value_parser!(u64).range(1..=65536))]
    gpu_budget_mib: u64,
}

impl Default for BudgetArgs {
    fn default() -> Self {
        Self {
            cpu_budget_mib: 512,
            gpu_budget_mib: 256,
        }
    }
}

impl From<BudgetArgs> for gpu::Budgets {
    fn from(args: BudgetArgs) -> Self {
        Self {
            cpu_mib: args.cpu_budget_mib,
            gpu_mib: args.gpu_budget_mib,
        }
    }
}

#[derive(Args, Default)]
struct View {
    #[command(flatten)]
    location: Location,
    #[arg(long,conflicts_with_all=["dataset","scene"])]
    height: Option<PathBuf>,
    #[arg(long="mask",value_name="NAME=PNG",value_parser=parse_mask,requires="height")]
    masks: Vec<MaskInput>,
    #[arg(long="match",value_name="NAME=BYTE",value_parser=parse_match,requires="height")]
    matches: Vec<(String, u8)>,
    #[arg(long,value_name="NAME=BYTE",value_parser=parse_match,requires="height")]
    min_match: Vec<(String, u8)>,
    #[command(flatten)]
    budgets: BudgetArgs,
    #[arg(long, hide = true)]
    benchmark_json: Option<PathBuf>,
}

#[derive(Args)]
struct Render {
    #[command(flatten)]
    location: Location,
    #[command(flatten)]
    budgets: BudgetArgs,
    #[arg(long,default_value="1280x720",value_parser=image_size)]
    size: [u32; 2],
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    save_scene: Option<PathBuf>,
    #[arg(long,default_value_t=60,value_parser=clap::value_parser!(u64).range(1..=86400))]
    timeout_s: u64,
    #[arg(long)]
    thin_features: bool,
}

fn numbers<const N: usize>(text: &str, delimiter: char) -> std::result::Result<[u32; N], String> {
    let values = text
        .split(delimiter)
        .map(str::parse::<u32>)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| format!("expected {N} unsigned integers separated by {delimiter}"))?;
    values
        .try_into()
        .map_err(|_| format!("expected {N} unsigned integers separated by {delimiter}"))
}
fn pixel(s: &str) -> std::result::Result<[u32; 2], String> {
    numbers(s, ',')
}
fn rect(s: &str) -> std::result::Result<[u32; 4], String> {
    numbers(s, ',')
}
fn image_size(s: &str) -> std::result::Result<[u32; 2], String> {
    numbers(s, 'x')
}

fn parse_mask(s: &str) -> std::result::Result<MaskInput, String> {
    let (name, path) = s
        .split_once('=')
        .filter(|(name, path)| !name.trim().is_empty() && !path.is_empty())
        .ok_or("expected NAME=PNG")?;
    Ok(MaskInput {
        name: name.into(),
        path: path.into(),
        match_value: 255,
        match_at_least: false,
    })
}

fn parse_match(s: &str) -> std::result::Result<(String, u8), String> {
    let (name, value) = s
        .split_once('=')
        .filter(|(name, _)| !name.trim().is_empty())
        .ok_or("expected NAME=BYTE")?;
    Ok((
        name.into(),
        value
            .parse()
            .map_err(|_| "match must be an integer from 0 to 255")?,
    ))
}

fn apply_location(dataset: &Dataset, scene: &mut Scene, location: &Location) -> Result<()> {
    if let Some(pixel) = location.at {
        scene.camera.go_to(dataset, &scene.scale, pixel)?;
    }
    if let Some(value) = location.distance_m {
        scene.camera.distance_m = value;
    }
    if let Some(value) = location.yaw_deg {
        scene.camera.yaw_deg = value;
    }
    if let Some(value) = location.pitch_deg {
        scene.camera.pitch_deg = value;
    }
    if let Some(elevation_m) = location.sea_level_m {
        scene.style.sea_level.elevation_m = elevation_m;
        scene.style.sea_level.enabled = true;
    }
    if location.no_sea_level {
        scene.style.sea_level.enabled = false;
    }
    scene.validate(dataset)
}

fn open_scene(location: &Location) -> Result<(Dataset, Scene)> {
    let saved = location.scene.as_deref().map(Scene::read).transpose()?;
    let path = location
        .dataset
        .as_deref()
        .or_else(|| saved.as_ref().map(|s| s.dataset.as_path()))
        .ok_or_else(|| {
            fault(
                "MISSING_DATASET",
                "Provide a cache directory or --scene FILE.",
            )
        })?;
    let dataset = Dataset::open(path, location.strict)?;
    let mut scene = match saved {
        Some(scene) => scene,
        None => Scene::new(&dataset)?,
    };
    scene.dataset = dataset.root.clone();
    apply_location(&dataset, &mut scene, location)?;
    Ok((dataset, scene))
}

fn auto_prepare(
    inputs: &Inputs,
    strict: bool,
    cancelled: &impl Fn() -> bool,
    progress: &impl Fn(&str),
) -> Result<Dataset> {
    let masks = inputs.masks()?;
    let mut hash = blake3::Hasher::new();
    let canonical = |p: &Path| {
        p.canonicalize()
            .with_context(|| format!("Opening {}", p.display()))
    };
    let height = canonical(&inputs.height)?;
    hash.update(&serde_json::to_vec(&height)?);
    for mask in &masks {
        hash.update(&serde_json::to_vec(&(&mask.name, canonical(&mask.path)?))?);
    }
    let key = hash.finalize().to_hex().to_string();
    let out = Path::new(".hmv-cache").join(&key);
    dataset::prepare(
        &height,
        &masks,
        Scale::default(),
        &out,
        strict,
        cancelled,
        progress,
    )
}

fn info(dataset: &Dataset) -> Result<Value> {
    let m = &dataset.manifest;
    let (scale, style) = dataset.defaults()?;
    Ok(json!({
        "dataset":dataset.root,"dataset_id":m.id,"width":m.width,"height":m.height,"height_bits":m.height_bits,
        "raw_height_max":dataset.max_raw(),"height_source":m.height_source,"cache_version":m.cache_version,
        "scale":scale,"sample_spacing_m":dataset.spacing(&scale),
        "layers":m.masks.iter().zip(style.overlays).map(|(layer,style)| json!({
            "name":layer.name,"source":layer.source,"match_value":style.match_value,
            "match_at_least":style.match_at_least,"has_alpha":layer.has_alpha
        })).collect::<Vec<_>>(),
        "pixel_min":[0,0],"pixel_max_inclusive":[m.width-1,m.height-1],"lod_levels":dataset.levels.len()
    }))
}

fn run(command: Command) -> Result<Value> {
    match command {
        Command::Prepare(p) => {
            let mut scale = if p.preset.is_some() {
                Scale::editor_example()
            } else {
                Scale::default()
            };
            if let Some(v) = p.width_m {
                scale.width_m = v;
            }
            if let Some(v) = p.depth_m {
                scale.depth_m = v;
            }
            if let Some(v) = p.elevation_range_m {
                scale.elevation_range_m = v;
            }
            if let Some(v) = p.elevation_offset_m {
                scale.elevation_offset_m = v;
            }
            if [
                p.width_m,
                p.depth_m,
                p.elevation_range_m,
                p.elevation_offset_m,
            ]
            .iter()
            .any(Option::is_some)
            {
                scale.preset.push_str(" (edited)");
            }
            let dataset = dataset::prepare(
                &p.inputs.height,
                &p.inputs.masks()?,
                scale,
                &p.out,
                p.strict,
                &|| false,
                &|p| eprintln!("{p}"),
            )?;
            info(&dataset)
        }
        Command::Info(c) => info(&Dataset::open(&c.dataset, c.strict)?),
        Command::Probe { cache, pixel } => {
            let d = Dataset::open(&cache.dataset, cache.strict)?;
            let (scale, style) = d.defaults()?;
            let mut result = serde_json::to_value(query::probe(&d, &scale, &style, pixel)?)?;
            result["scale"] = serde_json::to_value(scale)?;
            Ok(result)
        }
        Command::Region {
            cache,
            rect,
            mask,
            match_value,
        } => {
            let d = Dataset::open(&cache.dataset, cache.strict)?;
            let (scale, style) = d.defaults()?;
            let mut result = serde_json::to_value(query::region(
                &d,
                &scale,
                &style,
                rect,
                mask.as_deref(),
                match_value,
            )?)?;
            result["scale"] = serde_json::to_value(scale)?;
            Ok(result)
        }
        Command::Render(r) => {
            if let Some(path) = &r.save_scene {
                if r.out == *path
                    || fs::canonicalize(&r.out)
                        .ok()
                        .zip(fs::canonicalize(path).ok())
                        .is_some_and(|(a, b)| a == b)
                {
                    return Err(fault(
                        "OUTPUT_CONFLICT",
                        "The image and scene must use different output paths.",
                    ));
                }
            }
            let (dataset, mut scene) = open_scene(&r.location)?;
            scene.style.thin_features |= r.thin_features;
            let capture = render::capture(
                dataset,
                scene.clone(),
                r.size,
                &r.out,
                r.budgets.into(),
                Duration::from_secs(r.timeout_s),
                false,
            )?;
            if let Some(path) = &r.save_scene {
                scene.save(path)?;
            }
            Ok(serde_json::to_value(capture)?)
        }
        Command::View(v) => {
            gui::run(v)?;
            Ok(json!({ "closed": true }))
        }
    }
}

fn main() -> std::process::ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(e) if e.use_stderr() && std::env::args_os().any(|arg| arg == "--json") => {
            println!(
                "{}",
                json!({"version":1,"ok":false,"error":{"code":"INVALID_ARGUMENT","message":e.to_string()}})
            );
            return std::process::ExitCode::from(2);
        }
        Err(e) => e.exit(),
    };
    let command = cli
        .command
        .unwrap_or_else(|| Command::View(View::default()));
    match run(command) {
        Ok(result) => {
            if cli.json {
                println!("{}", json!({"version":1,"ok":true,"result":result}));
            } else if result.get("closed").is_none() {
                println!("{}", serde_json::to_string_pretty(&result).unwrap());
            }
            std::process::ExitCode::SUCCESS
        }
        Err(e) => {
            let message = format!("{e:#}");
            let code = error::code(&e);
            if cli.json {
                println!(
                    "{}",
                    json!({"version":1,"ok":false,"error":{"code":code,"message":message}})
                );
            } else {
                eprintln!("{code}: {message}");
            }
            std::process::ExitCode::FAILURE
        }
    }
}
