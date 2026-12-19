use super::Loaded;
use crate::{
    dataset,
    error::fault,
    gpu::{Budgets, Gpu, LodReport},
    scene::Camera,
};
use anyhow::Result;
use serde_json::json;
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

pub(super) struct Benchmark {
    path: PathBuf,
    started: Instant,
    pub target: Option<Camera>,
    first_ms: Option<f64>,
    jump_started: Option<Instant>,
    jump_ms: Option<f64>,
    flight_start: Option<Instant>,
    frames: Vec<f64>,
    steady: Vec<f64>,
    peak_tiles: u64,
    peak_cpu_tiles: u64,
    peak_grids: u64,
    target_was_exact: bool,
}

impl Benchmark {
    pub fn new(path: PathBuf, started: Instant) -> Self {
        Self {
            path,
            started,
            target: None,
            first_ms: None,
            jump_started: None,
            jump_ms: None,
            flight_start: None,
            frames: Vec::new(),
            steady: Vec::new(),
            peak_tiles: 0,
            peak_cpu_tiles: 0,
            peak_grids: 0,
            target_was_exact: false,
        }
    }

    pub fn frame(
        &mut self,
        loaded: &mut Loaded,
        lod: &LodReport,
        size: [u32; 2],
        budgets: Budgets,
        gpu: &Gpu,
        dt: Duration,
    ) -> Result<bool> {
        self.peak_tiles = self.peak_tiles.max(lod.resident_tile_bytes_estimated);
        self.peak_cpu_tiles = self.peak_cpu_tiles.max(lod.resident_cpu_cache_bytes);
        self.peak_grids = self.peak_grids.max(lod.resident_grid_bytes);
        if self.first_ms.is_none() && !lod.tiles_by_level.is_empty() {
            self.first_ms = Some(self.started.elapsed().as_secs_f64() * 1000.);
            loaded.scene.camera = self.target.clone().unwrap();
            self.jump_started = Some(Instant::now());
        } else if self.jump_started.is_some() && self.jump_ms.is_none() && lod.settled {
            self.jump_ms = self.jump_started.map(|t| t.elapsed().as_secs_f64() * 1000.);
            self.target_was_exact = lod.detail_factor == 1. && lod.tiles_by_level.contains_key(&0);
            self.flight_start = Some(Instant::now());
        } else if let Some(start) = self.flight_start {
            let t = start.elapsed().as_secs_f32();
            self.frames.push(dt.as_secs_f64() * 1000.);
            if lod.settled && !lod.tiles_by_level.is_empty() {
                self.steady.push(dt.as_secs_f64() * 1000.);
            }
            let camera = self.target.as_ref().unwrap();
            let phase = (t / 4.).fract() * std::f32::consts::TAU;
            let scene = &mut loaded.scene;
            let d = &loaded.terrain.dataset;
            let spacing = d.spacing(&scene.scale);
            let center = camera.target(spacing, scene.style.exaggeration);
            let extent = scene.scale.width_m.min(scene.scale.depth_m) as f32 * 0.18;
            let position =
                center + glam::Vec3::new(extent * (1. - phase.cos()), 0., extent * phase.sin());
            scene.camera.set_target(
                position,
                spacing,
                scene.style.exaggeration,
                [d.manifest.width, d.manifest.height],
            );
            scene.camera.yaw_deg = camera.yaw_deg + phase.sin() * 70.;
            scene.camera.distance_m = camera.distance_m * (1. + 0.5 * (1. - phase.cos()));
            if t >= 8. {
                let summary = |samples: &mut Vec<f64>| {
                    samples.sort_by(f64::total_cmp);
                    let quantile = |q: f64| {
                        samples
                            .get(((samples.len().saturating_sub(1)) as f64 * q).ceil() as usize)
                            .copied()
                    };
                    json!({"samples":samples.len(),"median_ms":quantile(0.5),"p95_ms":quantile(0.95)})
                };
                let adapter = gpu.adapter.get_info();
                std::fs::create_dir_all(dataset::parent_dir(&self.path))?;
                dataset::write_json(
                    &self.path,
                    &json!({
                        "version":1,"adapter":adapter.name,"backend":format!("{:?}",adapter.backend),"driver":adapter.driver_info,
                        "resolution":size,"cpu_budget_mib":budgets.cpu_mib,"gpu_budget_mib":budgets.gpu_mib,
                        "warm_first_terrain_ms":self.first_ms,"jump_settled_ms":self.jump_ms,"jump_reached_full_detail":self.target_was_exact,
                        "peak_resident_tile_bytes_estimated":self.peak_tiles,"peak_resident_grid_bytes":self.peak_grids,
                        "peak_resident_cpu_cache_bytes":self.peak_cpu_tiles,
                        "flight":summary(&mut self.frames),"settled_flight":summary(&mut self.steady),
                    }),
                )?;
                return Ok(true);
            }
        }
        if self.started.elapsed() > Duration::from_secs(90) {
            return Err(fault(
                "BENCHMARK_TIMEOUT",
                "Benchmark did not complete within 90 seconds.",
            ));
        }
        Ok(false)
    }
}
