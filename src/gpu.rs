use crate::{
    dataset::{Dataset, Key, Layout, CELLS},
    error::fault,
    lod::{self, Selection, Selector},
    scene::{MaskRule, Scene, Style},
};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Serialize;
use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc, Arc, Condvar, Mutex,
    },
    thread,
};
use wgpu::{util::DeviceExt, *};

pub const DEPTH: TextureFormat = TextureFormat::Depth32Float;
pub const BACKGROUND: Color = Color {
    r: 0.042,
    g: 0.058,
    b: 0.082,
    a: 1.,
};
const MIB: u64 = 1 << 20;
const UPLOAD_BYTES: u64 = 8 * MIB;
const GRID_SIDE: u32 = CELLS + 1;
const GRID_BYTES: u64 = 24 * MIB;

#[derive(Clone, Copy)]
pub struct Budgets {
    pub cpu_mib: u64,
    pub gpu_mib: u64,
}

pub struct Gpu {
    pub adapter: Adapter,
    pub device: Device,
    pub queue: Queue,
}

pub fn instance() -> Instance {
    let backends = if cfg!(windows) {
        Backends::DX12 | Backends::VULKAN
    } else if cfg!(target_os = "macos") {
        Backends::METAL
    } else {
        Backends::VULKAN
    };
    Instance::new(&InstanceDescriptor {
        backends,
        ..Default::default()
    })
}

impl Gpu {
    pub async fn new(instance: &Instance, surface: Option<&Surface<'_>>) -> Result<Self> {
        let options = RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: surface,
            force_fallback_adapter: false,
        };
        let adapter = match instance.request_adapter(&options).await {
            Some(adapter) => adapter,
            None => instance
                .request_adapter(&RequestAdapterOptions {
                    force_fallback_adapter: true,
                    ..options
                })
                .await
                .ok_or_else(|| {
                    fault(
                        "NO_GPU",
                        "No compatible DX12, Vulkan, or Metal adapter is available.",
                    )
                })?,
        };
        let actual = adapter.limits();
        let mut limits = Limits::default().using_resolution(actual.clone());
        limits.max_texture_array_layers = actual.max_texture_array_layers;
        let (device, queue) = adapter
            .request_device(
                &DeviceDescriptor {
                    label: Some("Height Map Viewer"),
                    required_features: Features::empty(),
                    required_limits: limits,
                    memory_hints: MemoryHints::MemoryUsage,
                },
                None,
            )
            .await
            .map_err(|e| {
                fault(
                    "NO_GPU",
                    format!("Could not open {}: {e}", adapter.get_info().name),
                )
            })?;
        Ok(Self {
            adapter,
            device,
            queue,
        })
    }

    pub fn depth(&self, size: [u32; 2]) -> TextureView {
        self.texture(
            "Terrain depth",
            size,
            1,
            DEPTH,
            TextureUsages::RENDER_ATTACHMENT,
        )
        .create_view(&TextureViewDescriptor::default())
    }

    pub fn texture(
        &self,
        label: &str,
        size: [u32; 2],
        layers: u32,
        format: TextureFormat,
        usage: TextureUsages,
    ) -> Texture {
        self.device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobalUniform {
    view_projection: [[f32; 4]; 4],
    units: [f32; 4],
    slope: [f32; 4],
    colors: [[f32; 4]; 3],
    constants: [u32; 4],
    sea_level_y: f32,
    _padding: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TileUniform {
    origins: [u32; 4],
    shape: [u32; 4],
    skirt: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaskUniform {
    rgba: [f32; 4],
    options: [u32; 4],
}

struct Grid {
    buffer: Buffer,
    indices: u32,
    used: u64,
}

fn grid(gpu: &Gpu, [width, height]: [u32; 2], frame: u64) -> Grid {
    let mut indices = Vec::with_capacity((width * height * 6 + 12 * (width + height)) as usize);
    for y in 0..height {
        for x in 0..width {
            let a = y * GRID_SIDE + x;
            let b = a + 1;
            let c = a + GRID_SIDE;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    let side = GRID_SIDE * GRID_SIDE;
    for (edge, length, start, stride) in [
        (0, height, 0, GRID_SIDE),
        (1, height, width, GRID_SIDE),
        (2, width, 0, 1),
        (3, width, height * GRID_SIDE, 1),
    ] {
        for i in 0..length {
            let a = start + i * stride;
            let b = a + stride;
            let c = side + edge * GRID_SIDE + i;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    let buffer = gpu.device.create_buffer_init(&util::BufferInitDescriptor {
        label: Some("Reusable terrain grid"),
        contents: bytemuck::cast_slice(&indices),
        usage: BufferUsages::INDEX,
    });
    Grid {
        buffer,
        indices: indices.len() as u32,
        used: frame,
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct Presence(Vec<Option<MaskRule>>);

impl Presence {
    pub fn from_style(style: &Style) -> Self {
        Self(
            style
                .overlays
                .iter()
                .map(|layer| (style.thin_features && layer.visible).then_some(layer.rule()))
                .collect(),
        )
    }

    pub fn ensure(
        &self,
        dataset: &Dataset,
        cancelled: &impl Fn() -> bool,
        progress: &impl Fn(&str),
    ) -> Result<()> {
        for (i, &value) in self.0.iter().enumerate() {
            if let Some(value) = value {
                dataset.ensure_summary(i, value, cancelled, progress)?;
            }
        }
        Ok(())
    }
}

struct Payload {
    layout: Layout,
    heights: Vec<u8>,
    masks: Vec<Vec<u8>>,
    mask_bpp: u32,
}

impl Payload {
    fn load(dataset: &Dataset, key: Key, presence: &Presence) -> Result<Self> {
        let tile = dataset.tile(key, 0)?;
        let count = tile.bytes.len() / 2;
        let mask_bpp = mask_bpp(dataset);
        let mut masks = Vec::with_capacity(presence.0.len().max(1));
        for (i, &value) in presence.0.iter().enumerate() {
            let raw = dataset.tile(key, i + 1)?;
            let summary = value
                .filter(|_| key.level > 0)
                .map(|v| dataset.summary_tile(key, i, v))
                .transpose()?;
            let has_alpha = dataset.manifest.masks[i].has_alpha;
            let mut plane = Vec::with_capacity(count * mask_bpp as usize);
            for (p, (value, alpha)) in raw.mask_samples().enumerate() {
                plane.push(value);
                let coverage = summary.as_ref().map_or(0, |s| s.bytes[p]);
                plane.push(if has_alpha {
                    coverage
                } else {
                    u8::from(coverage != 0) * 255
                });
                if mask_bpp == 4 {
                    plane.extend_from_slice(&[alpha, 0]);
                }
            }
            masks.push(plane);
        }
        if masks.is_empty() {
            masks.push(vec![0; count * mask_bpp as usize]);
        }
        Ok(Self {
            layout: tile.layout,
            heights: tile.bytes,
            masks,
            mask_bpp,
        })
    }

    fn bytes(&self) -> u64 {
        (self.heights.len() + self.masks.iter().map(Vec::len).sum::<usize>()) as u64
    }
}

type Job = (u64, Key);
type Loaded = (Job, Result<Arc<Payload>>);

#[derive(Default)]
struct Requests {
    closed: bool,
    todo: VecDeque<(Job, Arc<Presence>)>,
    outstanding: HashSet<Job>,
}

struct Worker {
    request: Arc<(Mutex<Requests>, Condvar)>,
    results: mpsc::Receiver<Loaded>,
    cached_bytes: Arc<AtomicU64>,
}

impl Worker {
    fn new(dataset: Dataset, cache_budget: u64) -> Result<Self> {
        let request = Arc::new((Mutex::new(Requests::default()), Condvar::new()));
        let (send, results) = mpsc::sync_channel(2);
        let shared = request.clone();
        let cached_bytes = Arc::new(AtomicU64::new(0));
        let resident = cached_bytes.clone();
        thread::Builder::new()
            .name("hmv-tile-loader".into())
            .spawn(move || {
                let mut stamp = 0u64;
                let mut bytes = 0u64;
                let mut cache: HashMap<Job, (Arc<Payload>, u64)> = HashMap::new();
                loop {
                    let (job, presence) = {
                        let (lock, wake) = &*shared;
                        let mut state = lock.lock().unwrap();
                        loop {
                            if state.closed {
                                return;
                            }
                            if let Some((job, presence)) = state.todo.pop_front() {
                                if state.outstanding.insert(job) {
                                    break (job, presence);
                                }
                                continue;
                            }
                            state = wake.wait(state).unwrap();
                        }
                    };
                    stamp += 1;
                    let loaded = if let Some((data, last)) = cache.get_mut(&job) {
                        *last = stamp;
                        Ok(data.clone())
                    } else {
                        Payload::load(&dataset, job.1, &presence).map(|data| {
                            let data = Arc::new(data);
                            if data.bytes() <= cache_budget {
                                while bytes + data.bytes() > cache_budget {
                                    let key = *cache
                                        .iter()
                                        .min_by_key(|(_, (_, stamp))| *stamp)
                                        .unwrap()
                                        .0;
                                    bytes -= cache.remove(&key).unwrap().0.bytes();
                                }
                                bytes += data.bytes();
                                cache.insert(job, (data.clone(), stamp));
                                resident.store(bytes, Ordering::Relaxed);
                            }
                            data
                        })
                    };
                    if send.send((job, loaded)).is_err() {
                        return;
                    }
                }
            })?;
        Ok(Self {
            request,
            results,
            cached_bytes,
        })
    }

    fn schedule(&self, version: u64, list: impl Iterator<Item = Key>, presence: &Arc<Presence>) {
        let (lock, wake) = &*self.request;
        let mut state = lock.lock().unwrap();
        state.todo = list.map(|key| ((version, key), presence.clone())).collect();
        wake.notify_one();
    }

    fn consumed(&self, job: Job) {
        self.request.0.lock().unwrap().outstanding.remove(&job);
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let (lock, wake) = &*self.request;
        lock.lock().unwrap().closed = true;
        wake.notify_one();
    }
}

struct GpuTile {
    group: BindGroup,
    uniform: Buffer,
    layout: Layout,
    bytes: u64,
    used: u64,
}

#[derive(Clone, Default, Serialize)]
pub struct LodReport {
    pub tiles_by_level: BTreeMap<usize, usize>,
    pub target_tiles: usize,
    pub settled: bool,
    pub detail_factor: f32,
    pub resident_tile_bytes_estimated: u64,
    pub resident_cpu_cache_bytes: u64,
    pub resident_grid_bytes: u64,
}

pub struct Terrain {
    pipeline: RenderPipeline,
    sea_level_pipeline: RenderPipeline,
    show_sea_level: bool,
    tile_layout: BindGroupLayout,
    global: Buffer,
    styles: Buffer,
    global_group: BindGroup,
    pub dataset: Dataset,
    worker: Worker,
    presence: Arc<Presence>,
    version: u64,
    staging: Option<Loaded>,
    tiles: HashMap<Key, GpuTile>,
    grids: HashMap<[u32; 2], Grid>,
    gpu_limit: u64,
    max_tile: u64,
    bytes: u64,
    frame: u64,
    draw: Vec<Key>,
    last_view: Option<([f32; 16], f32, f32, u32, bool)>,
    selection: Option<Selection>,
}

impl Terrain {
    pub fn new(
        gpu: &Gpu,
        dataset: Dataset,
        format: TextureFormat,
        budgets: Budgets,
        presence: Presence,
    ) -> Result<Self> {
        let layers = dataset.manifest.masks.len().max(1);
        let limits = gpu.device.limits();
        if layers as u64 > u64::from(limits.max_texture_array_layers)
            || CELLS + 3 > limits.max_texture_dimension_2d
        {
            return Err(fault("GPU_CAPACITY", format!("Adapter supports {} texture layers and {} texels per axis; dataset requires {layers} layers and up to {} texels per tile.",
                limits.max_texture_array_layers, limits.max_texture_dimension_2d, CELLS+3)));
        }
        let max_tile = tile_bytes([CELLS + 3; 2], layers, mask_bpp(&dataset));
        let cpu_limit = budgets.cpu_mib.saturating_mul(MIB);
        let gpu_limit = budgets.gpu_mib.saturating_mul(MIB);
        if cpu_limit < 6 * max_tile || gpu_limit < max_tile {
            return Err(fault(
                "TILE_BUDGET",
                "Tile budgets are too small for this many mask layers.",
            ));
        }
        let device = &gpu.device;
        let buffer_entry = |binding, visibility, ty| BindGroupLayoutEntry {
            binding,
            visibility,
            ty: BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let texture_entry = |binding, visibility, view_dimension| BindGroupLayoutEntry {
            binding,
            visibility,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Uint,
                view_dimension,
                multisampled: false,
            },
            count: None,
        };
        let global_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Terrain frame"),
            entries: &[
                buffer_entry(0, ShaderStages::VERTEX_FRAGMENT, BufferBindingType::Uniform),
                buffer_entry(
                    1,
                    ShaderStages::FRAGMENT,
                    BufferBindingType::Storage { read_only: true },
                ),
            ],
        });
        let tile_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Terrain tile"),
            entries: &[
                buffer_entry(0, ShaderStages::VERTEX_FRAGMENT, BufferBindingType::Uniform),
                texture_entry(1, ShaderStages::VERTEX_FRAGMENT, TextureViewDimension::D2),
                texture_entry(2, ShaderStages::FRAGMENT, TextureViewDimension::D2Array),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Terrain pipeline layout"),
            bind_group_layouts: &[&global_layout, &tile_layout],
            push_constant_ranges: &[],
        });
        let sea_level_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Sea level pipeline layout"),
            bind_group_layouts: &[&global_layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Lossless terrain"),
            source: ShaderSource::Wgsl(include_str!("terrain.wgsl").into()),
        });
        let terrain_pipeline = RenderPipelineDescriptor {
            label: Some("Terrain pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: PrimitiveState::default(),
            multisample: MultisampleState::default(),
            depth_stencil: Some(DepthStencilState {
                format: DEPTH,
                depth_write_enabled: true,
                depth_compare: CompareFunction::GreaterEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        };
        let pipeline = device.create_render_pipeline(&terrain_pipeline);
        let sea_level_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Sea level pipeline"),
            layout: Some(&sea_level_layout),
            vertex: VertexState {
                entry_point: Some("vs_sea_level"),
                ..terrain_pipeline.vertex
            },
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleStrip,
                cull_mode: Some(Face::Back),
                ..Default::default()
            },
            depth_stencil: terrain_pipeline
                .depth_stencil
                .map(|depth| DepthStencilState {
                    depth_write_enabled: false,
                    ..depth
                }),
            fragment: terrain_pipeline.fragment.map(|fragment| FragmentState {
                entry_point: Some("fs_sea_level"),
                ..fragment
            }),
            ..terrain_pipeline
        });
        let global = buffer(
            device,
            "Terrain camera and legend",
            std::mem::size_of::<GlobalUniform>(),
            BufferUsages::UNIFORM,
        );
        let styles = buffer(
            device,
            "Ordered overlays",
            std::mem::size_of::<MaskUniform>() * layers,
            BufferUsages::STORAGE,
        );
        let global_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Terrain frame bindings"),
            layout: &global_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: global.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: styles.as_entire_binding(),
                },
            ],
        });
        let worker = Worker::new(dataset.clone(), cpu_limit - 6 * max_tile)?;
        Ok(Self {
            pipeline,
            sea_level_pipeline,
            show_sea_level: false,
            tile_layout,
            global,
            styles,
            global_group,
            dataset,
            worker,
            presence: Arc::new(presence),
            version: 0,
            staging: None,
            tiles: HashMap::new(),
            grids: HashMap::new(),
            gpu_limit,
            max_tile,
            bytes: 0,
            frame: 0,
            draw: Vec::new(),
            last_view: None,
            selection: None,
        })
    }

    pub fn change_presence(&mut self, presence: Presence) {
        if *self.presence == presence {
            return;
        }
        self.presence = Arc::new(presence);
        self.version += 1;
        // Full-detail tiles contain raw bytes only and can remain resident.
        self.tiles.retain(|key, _| key.level == 0);
        self.bytes = self.tiles.values().map(|tile| tile.bytes).sum();
    }

    pub fn update(
        &mut self,
        gpu: &Gpu,
        scene: &Scene,
        size: [u32; 2],
        interactive: bool,
    ) -> Result<LodReport> {
        self.frame += 1;
        let projection = scene.camera.projection(
            &self.dataset,
            &scene.scale,
            &scene.style,
            size[0] as f32 / size[1] as f32,
        );
        let view = (
            projection.0.to_cols_array(),
            scene.scale.elevation_range_m as f32,
            scene.style.exaggeration,
            size[1],
            interactive,
        );
        if self.last_view != Some(view) {
            let selector = Selector::new(
                &self.dataset,
                scene,
                projection,
                size[1],
                (self.gpu_limit / self.max_tile) as usize,
            );
            self.selection = Some(selector.select(interactive)?);
            self.last_view = Some(view);
        }
        let selection = self.selection.take().unwrap();
        let result = self.stream(gpu, scene, &selection);
        self.selection = Some(selection);
        result
    }

    fn stream(&mut self, gpu: &Gpu, scene: &Scene, selection: &Selection) -> Result<LodReport> {
        let projection = self.last_view.unwrap().0;
        let [dx, dz] = self.dataset.spacing(&scene.scale).map(|v| v as f32);
        let style = &scene.style;
        let unit = scene.scale.elevation_range_m as f32 / f32::from(self.dataset.max_raw());
        self.show_sea_level = style.sea_level.enabled;
        let global = GlobalUniform {
            view_projection: [
                projection[0..4].try_into().unwrap(),
                projection[4..8].try_into().unwrap(),
                projection[8..12].try_into().unwrap(),
                projection[12..16].try_into().unwrap(),
            ],
            units: [dx, dz, unit, style.exaggeration],
            slope: [style.slope_min_deg, style.slope_max_deg, 0., 0.],
            colors: style.slope_colors.map(|[r, g, b]| [r, g, b, 1.]),
            constants: [
                self.dataset.manifest.width - 1,
                self.dataset.manifest.height - 1,
                style.overlays.len() as u32,
                0,
            ],
            // Terrain and camera coordinates are relative to the physical elevation offset.
            sea_level_y: ((style.sea_level.elevation_m - scene.scale.elevation_offset_m)
                * f64::from(style.exaggeration)) as f32,
            _padding: [0.; 3],
        };
        let mask_styles: Vec<_> = style
            .overlays
            .iter()
            .enumerate()
            .map(|(i, l)| MaskUniform {
                rgba: [l.color[0], l.color[1], l.color[2], l.opacity],
                options: [
                    u32::from(l.match_value),
                    u32::from(l.visible),
                    u32::from(self.presence.0[i] == Some(l.rule()) && style.thin_features),
                    u32::from(self.dataset.manifest.masks[i].has_alpha)
                        | (u32::from(l.match_at_least) << 1),
                ],
            })
            .collect();
        gpu.queue
            .write_buffer(&self.global, 0, bytemuck::bytes_of(&global));
        if !mask_styles.is_empty() {
            gpu.queue
                .write_buffer(&self.styles, 0, bytemuck::cast_slice(&mask_styles));
        }
        let mut uploaded = 0;
        while let Some(loaded) = self
            .staging
            .take()
            .or_else(|| self.worker.results.try_recv().ok())
        {
            let (job, data) = loaded;
            let (version, key) = job;
            if version != self.version
                || !selection.required.contains(&key)
                || self.tiles.contains_key(&key)
            {
                self.worker.consumed(job);
                continue;
            }
            let data = data?;
            if uploaded > 0 && uploaded + data.bytes() > UPLOAD_BYTES {
                self.staging = Some((job, Ok(data)));
                break;
            }
            let bytes = tile_bytes(data.layout.stored, data.masks.len(), data.mask_bpp);
            while self.bytes + bytes > self.gpu_limit {
                let old = self
                    .tiles
                    .iter()
                    .filter(|(k, _)| !selection.required.contains(k))
                    .min_by_key(|(_, t)| t.used)
                    .map(|(k, _)| *k)
                    .ok_or_else(|| {
                        fault(
                            "TILE_BUDGET",
                            "The requested tiles cannot fit in GPU memory.",
                        )
                    })?;
                self.bytes -= self.tiles.remove(&old).unwrap().bytes;
            }
            self.tiles.insert(
                key,
                upload(gpu, &self.tile_layout, &data, self.frame, bytes),
            );
            self.bytes += bytes;
            uploaded += data.bytes();
            self.worker.consumed(job);
        }
        self.worker.schedule(
            self.version,
            selection
                .requests
                .iter()
                .copied()
                .filter(|k| !self.tiles.contains_key(k)),
            &self.presence,
        );
        let mut draw = Vec::new();
        let root = self.dataset.root_key();
        if selection.required.contains(&root) && self.tiles.contains_key(&root) {
            self.cover(root, selection, &mut draw);
        }
        let mut report = LodReport {
            target_tiles: selection.leaves.len(),
            detail_factor: selection.detail_factor,
            settled: selection
                .requests
                .iter()
                .all(|k| self.tiles.contains_key(k)),
            resident_tile_bytes_estimated: self.bytes,
            resident_cpu_cache_bytes: self.worker.cached_bytes.load(Ordering::Relaxed),
            ..Default::default()
        };
        if !report.settled {
            lod::balance_fallback(&self.dataset, &mut draw);
        }
        let members = draw.iter().map(|&k| (k, ())).collect();
        let shapes: HashSet<_> = draw.iter().map(|k| self.tiles[k].layout.cells).collect();
        for &shape in &shapes {
            self.grids
                .entry(shape)
                .or_insert_with(|| grid(gpu, shape, self.frame))
                .used = self.frame;
        }
        let mut grid_bytes: u64 = self.grids.values().map(|g| u64::from(g.indices) * 4).sum();
        while grid_bytes > GRID_BYTES {
            let old = self
                .grids
                .iter()
                .filter(|(shape, _)| !shapes.contains(*shape))
                .min_by_key(|(_, g)| g.used)
                .map(|(k, _)| *k);
            let Some(old) = old else {
                return Err(fault(
                    "GPU_CAPACITY",
                    "Visible patch grids exceed the reusable index buffer budget.",
                ));
            };
            grid_bytes -= u64::from(self.grids.remove(&old).unwrap().indices) * 4;
        }
        report.resident_grid_bytes = grid_bytes;
        for &key in &draw {
            *report.tiles_by_level.entry(key.level).or_default() += 1;
            let tile = self.tiles.get_mut(&key).unwrap();
            tile.used = self.frame;
            let l = tile.layout;
            let step = self.dataset.levels[key.level].step;
            let parent = Key {
                level: key.level + 1,
                x: key.x / 2,
                y: key.y / 2,
            };
            let bounds = self
                .dataset
                .tile_bounds(if key == root { root } else { parent });
            let depth = bounds.error * unit * style.exaggeration + dx.max(dz) * step as f32 * 0.02;
            let uniform = TileUniform {
                origins: [
                    l.origin[0],
                    l.origin[1],
                    l.stored_origin[0],
                    l.stored_origin[1],
                ],
                shape: [
                    l.cells[0],
                    l.cells[1],
                    step,
                    lod::skirts(&self.dataset, &members, key),
                ],
                skirt: [depth, 0., 0., 0.],
            };
            gpu.queue
                .write_buffer(&tile.uniform, 0, bytemuck::bytes_of(&uniform));
        }
        self.draw = draw;
        Ok(report)
    }

    fn cover(&self, key: Key, selection: &Selection, out: &mut Vec<Key>) {
        let children: Vec<_> = self
            .dataset
            .children(key)
            .filter(|k| selection.required.contains(k))
            .collect();
        if children.is_empty() || children.iter().any(|k| !self.tiles.contains_key(k)) {
            out.push(key);
        } else {
            for child in children {
                self.cover(child, selection, out);
            }
        }
    }

    pub fn draw(
        &self,
        encoder: &mut CommandEncoder,
        target: &TextureView,
        depth: &TextureView,
        viewport: Option<[f32; 4]>,
    ) {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Terrain"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(BACKGROUND),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(0.),
                    store: StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        if let Some([x, y, w, h]) = viewport {
            pass.set_viewport(x, y, w, h, 0., 1.);
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.global_group, &[]);
        for key in &self.draw {
            let tile = &self.tiles[key];
            let grid = &self.grids[&tile.layout.cells];
            pass.set_bind_group(1, &tile.group, &[]);
            pass.set_index_buffer(grid.buffer.slice(..), IndexFormat::Uint32);
            pass.draw_indexed(0..grid.indices, 0, 0..1);
        }
        if self.show_sea_level {
            pass.set_pipeline(&self.sea_level_pipeline);
            pass.draw(0..4, 0..1);
        }
    }
}

fn mask_bpp(dataset: &Dataset) -> u32 {
    if dataset.manifest.masks.iter().any(|mask| mask.has_alpha) {
        4
    } else {
        2
    }
}

fn tile_bytes(size: [u32; 2], masks: usize, mask_bpp: u32) -> u64 {
    let rows = |bpp: u32| u64::from((size[0] * bpp).div_ceil(256) * 256);
    (rows(2) + rows(mask_bpp) * masks as u64) * u64::from(size[1]) + 256
}

fn buffer(device: &Device, name: &str, size: usize, usage: BufferUsages) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(name),
        size: size as u64,
        usage: usage | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn upload(gpu: &Gpu, layout: &BindGroupLayout, data: &Payload, used: u64, bytes: u64) -> GpuTile {
    let size = data.layout.stored;
    let usage = TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING;
    let heights = gpu.texture("Height samples", size, 1, TextureFormat::R16Uint, usage);
    let masks = gpu.texture(
        "Layer samples and presence",
        size,
        data.masks.len() as u32,
        if data.mask_bpp == 4 {
            TextureFormat::Rgba8Uint
        } else {
            TextureFormat::Rg8Uint
        },
        usage,
    );
    let write = |texture: &Texture, layer, bpp, bytes: &[u8]| {
        gpu.queue.write_texture(
            TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: TextureAspect::All,
            },
            bytes,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size[0] * bpp),
                rows_per_image: Some(size[1]),
            },
            Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
        );
    };
    write(&heights, 0, 2, &data.heights);
    for (i, plane) in data.masks.iter().enumerate() {
        write(&masks, i as u32, data.mask_bpp, plane);
    }
    let heights = heights.create_view(&TextureViewDescriptor::default());
    let masks = masks.create_view(&TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..Default::default()
    });
    let uniform = buffer(
        &gpu.device,
        "Tile layout",
        std::mem::size_of::<TileUniform>(),
        BufferUsages::UNIFORM,
    );
    let group = gpu.device.create_bind_group(&BindGroupDescriptor {
        label: Some("Tile bindings"),
        layout,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::TextureView(&heights),
            },
            BindGroupEntry {
                binding: 2,
                resource: BindingResource::TextureView(&masks),
            },
        ],
    });
    GpuTile {
        group,
        uniform,
        layout: data.layout,
        bytes,
        used,
    }
}
