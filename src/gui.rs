mod controls;
mod flight;

use crate::{
    apply_location, auto_prepare,
    dataset::{Dataset, MaskInput},
    error::fault,
    gpu::{self, Budgets, Gpu, LodReport, Presence, Terrain},
    open_scene,
    scene::{Camera, MaskRule, Orbit, Scene},
    Inputs, Location, View,
};
use anyhow::{Context, Result};
use egui::{Color32, Context as Egui, Rect, Vec2};
use flight::Benchmark;
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
    time::Instant,
};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop, EventLoopProxy},
    window::{Window, WindowId},
};

pub fn run(args: View) -> Result<()> {
    let started = Instant::now();
    let initial = if args.location.dataset.is_some() || args.location.scene.is_some() {
        Some(open_scene(&args.location)?)
    } else {
        None
    };
    let raw = args.height.map(|height| Inputs {
        height,
        masks: args.masks,
        matches: args.matches,
        min_match: args.min_match,
    });
    if args.benchmark_json.is_some() && initial.is_none() {
        return Err(fault(
            "MISSING_DATASET",
            "A benchmark needs a prepared cache.",
        ));
    }
    let event_loop = EventLoop::<()>::with_user_event().build().map_err(|e| {
        fault(
            "NO_WINDOW",
            format!("Unable to initialize the desktop event loop: {e}"),
        )
    })?;
    let mut app = App {
        proxy: event_loop.create_proxy(),
        desktop: None,
        initial,
        raw,
        location: Some(args.location),
        budgets: args.budgets.into(),
        benchmark: args
            .benchmark_json
            .map(|path| Benchmark::new(path, started)),
        error: None,
    };
    event_loop
        .run_app(&mut app)
        .context("Desktop event loop failed")?;
    if let Some(error) = app.error {
        Err(error)
    } else {
        Ok(())
    }
}

struct App {
    proxy: EventLoopProxy<()>,
    desktop: Option<Desktop>,
    initial: Option<(Dataset, Scene)>,
    raw: Option<Inputs>,
    location: Option<Location>,
    budgets: Budgets,
    benchmark: Option<Benchmark>,
    error: Option<anyhow::Error>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.desktop.is_some() {
            return;
        }
        let open = || -> Result<Desktop> {
            let size = if self.benchmark.is_some() {
                [1920, 1080]
            } else {
                [1360, 820]
            };
            let window = event_loop.create_window(
                Window::default_attributes()
                    .with_title("Height Map Viewer")
                    .with_inner_size(PhysicalSize::new(size[0], size[1])),
            )?;
            Desktop::new(Arc::new(window), self.proxy.clone(), self.budgets)
        };
        match open() {
            Ok(mut desktop) => {
                desktop.benchmark = self.benchmark.take();
                if let Some((dataset, scene)) = self.initial.take() {
                    if let Err(e) = desktop.install(dataset, scene) {
                        self.error = Some(e);
                        event_loop.exit();
                        return;
                    }
                }
                if let Some(inputs) = self.raw.take() {
                    desktop.start_import(inputs, self.location.take().unwrap());
                }
                desktop.window.request_redraw();
                self.desktop = Some(desktop);
            }
            Err(error) => {
                self.error = Some(error);
                event_loop.exit();
            }
        }
    }

    fn user_event(&mut self, _: &ActiveEventLoop, _: ()) {
        if let Some(desktop) = &self.desktop {
            desktop.window.request_redraw();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let Some(desktop) = &mut self.desktop else {
            return;
        };
        if id != desktop.window.id() {
            return;
        }
        if desktop
            .egui_input
            .on_window_event(&desktop.window, &event)
            .repaint
        {
            desktop.window.request_redraw();
        }
        match event {
            WindowEvent::CloseRequested => {
                if desktop.benchmark.is_some() {
                    self.error = Some(fault(
                        "BENCHMARK_CANCELLED",
                        "Benchmark window closed before completion.",
                    ));
                }
                event_loop.exit();
            }
            WindowEvent::Resized(size) => desktop.resize(size),
            WindowEvent::RedrawRequested => match desktop.redraw() {
                Ok(true) => event_loop.exit(),
                Ok(false) => {}
                Err(error) => {
                    self.error = Some(error);
                    event_loop.exit();
                }
            },
            _ => {}
        }
    }
}

struct Loaded {
    orbit: Option<Orbit>,
    scene: Scene,
    terrain: Terrain,
    presence: Presence,
}

enum ImportMessage {
    Progress(String),
    Done(Box<Result<(Dataset, Scene)>>),
}

struct Task<T> {
    result: mpsc::Receiver<T>,
    cancelled: Arc<AtomicBool>,
}

impl<T> Drop for Task<T> {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

impl<T: Send + 'static> Task<T> {
    fn start(
        name: &str,
        action: impl FnOnce(mpsc::Sender<T>, Arc<AtomicBool>) + Send + 'static,
    ) -> Result<Self> {
        let (sender, result) = mpsc::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = cancelled.clone();
        thread::Builder::new()
            .name(name.into())
            .spawn(move || action(sender, flag))?;
        Ok(Self { result, cancelled })
    }
}

struct Desktop {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Gpu,
    depth: wgpu::TextureView,
    egui: Egui,
    egui_input: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    budgets: Budgets,
    loaded: Option<Loaded>,
    import: Option<Task<ImportMessage>>,
    overview: Option<(Presence, Task<Result<()>>)>,
    overview_failed: Option<Presence>,
    status: String,
    error: bool,
    import_dialog: bool,
    import_draft: ImportDraft,
    go_to: String,
    go_distance: f32,
    region: String,
    inspect: Option<[u32; 2]>,
    inspect_signature: Option<([u32; 2], [f64; 4], Vec<MaskRule>)>,
    inspect_text: String,
    lod: LodReport,
    last_frame: Instant,
    benchmark: Option<Benchmark>,
}

#[derive(Default)]
struct ImportDraft {
    height: Option<PathBuf>,
    masks: Vec<MaskInput>,
}

impl ImportDraft {
    fn drop_file(&mut self, path: PathBuf) -> Result<()> {
        let is_png = path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("png"));
        if !is_png || !path.is_file() {
            return Err(fault(
                "INVALID_PNG",
                format!("Not a PNG file: {}", path.display()),
            ));
        }
        if self.height.is_none() {
            self.height = Some(path);
        } else {
            self.add_mask(path);
        }
        Ok(())
    }

    fn add_mask(&mut self, path: PathBuf) {
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let base = if stem.trim().is_empty() {
            "mask"
        } else {
            stem.as_ref()
        };
        let mut name = base.to_owned();
        let mut suffix = 2;
        while self.masks.iter().any(|mask| mask.name == name) {
            name = format!("{base} ({suffix})");
            suffix += 1;
        }
        self.masks.push(MaskInput {
            name,
            path,
            match_value: 254,
            match_at_least: true,
        });
    }

    fn inputs(&self) -> Option<Inputs> {
        Some(Inputs {
            height: self.height.clone()?,
            masks: self.masks.clone(),
            matches: Vec::new(),
            min_match: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, path::Path};

    fn write_png(path: &Path, samples: &[u8; 4]) -> Result<()> {
        let mut encoder = png::Encoder::new(fs::File::create(path)?, 2, 2);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.write_header()?.write_image_data(samples)?;
        Ok(())
    }

    #[test]
    fn first_png_is_height_and_later_drops_open_as_ordered_masks() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let height = tmp.path().join("height with spaces.PNG");
        let river = tmp.path().join("river.png");
        let nested = tmp.path().join("other");
        fs::create_dir(&nested)?;
        let second_river = nested.join("river.png");
        let ignored = tmp.path().join("notes.txt");
        write_png(&height, &[10, 20, 30, 40])?;
        write_png(&river, &[255, 0, 0, 0])?;
        write_png(&second_river, &[0, 255, 0, 0])?;
        fs::write(&ignored, "not a PNG")?;

        let mut draft = ImportDraft::default();
        assert!(draft.inputs().is_none());
        assert!(draft.drop_file(ignored).is_err());
        draft.drop_file(height.clone())?;
        assert!(draft.inputs().unwrap().masks.is_empty());
        draft.drop_file(river.clone())?;
        draft.drop_file(second_river.clone())?;

        let inputs = draft.inputs().unwrap();
        assert_eq!(inputs.height, height);
        let masks = inputs.masks()?;
        assert_eq!(masks[0].path, river);
        assert_eq!(masks[1].path, second_river);
        let scale = crate::scene::Scale::default();
        let dataset = crate::dataset::prepare(
            &inputs.height,
            &masks,
            scale.clone(),
            &tmp.path().join("cache"),
            false,
            &|| false,
            &|_| {},
        )?;
        let (_, style) = dataset.defaults()?;
        let probe = crate::query::probe(&dataset, &scale, &style, [0, 0])?;
        assert_eq!(probe.raw_height, 10);
        assert_eq!(probe.masks[0].name, "river");
        assert!(probe.masks[0].matches);
        assert_eq!(probe.masks[1].name, "river (2)");
        assert!(!probe.masks[1].matches);
        Ok(())
    }
}

impl Desktop {
    fn new(window: Arc<Window>, proxy: EventLoopProxy<()>, budgets: Budgets) -> Result<Self> {
        let instance = gpu::instance();
        let surface = instance
            .create_surface(window.clone())
            .context("Creating desktop GPU surface")?;
        let gpu = pollster::block_on(Gpu::new(&instance, Some(&surface)))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&gpu.adapter, size.width.max(1), size.height.max(1))
            .ok_or_else(|| fault("NO_GPU", "No compatible desktop surface configuration."))?;
        let caps = surface.get_capabilities(&gpu.adapter);
        if let Some(format) = caps.formats.into_iter().find(wgpu::TextureFormat::is_srgb) {
            config.format = format;
        }
        surface.configure(&gpu.device, &config);
        let depth = gpu.depth([config.width, config.height]);
        let egui = Egui::default();
        egui.style_mut(|style| {
            style.spacing.item_spacing = Vec2::new(8., 7.);
            style.visuals = egui::Visuals::dark();
            style.visuals.panel_fill = Color32::from_rgb(25, 31, 42);
            style.visuals.selection.bg_fill = Color32::from_rgb(27, 86, 116);
        });
        egui.set_request_repaint_callback(move |_| {
            let _ = proxy.send_event(());
        });
        let egui_input = egui_winit::State::new(
            egui.clone(),
            egui::ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(gpu.device.limits().max_texture_dimension_2d as usize),
        );
        let egui_renderer = egui_wgpu::Renderer::new(&gpu.device, config.format, None, 1, false);
        Ok(Self {
            window,
            surface,
            config,
            gpu,
            depth,
            egui,
            egui_input,
            egui_renderer,
            budgets,
            loaded: None,
            import: None,
            overview: None,
            overview_failed: None,
            status: String::new(),
            error: false,
            import_dialog: false,
            import_draft: ImportDraft::default(),
            go_to: String::new(),
            go_distance: 1_500.,
            region: String::new(),
            inspect: None,
            inspect_signature: None,
            inspect_text: String::new(),
            lod: LodReport::default(),
            last_frame: Instant::now(),
            benchmark: None,
        })
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.gpu.device, &self.config);
        self.depth = self.gpu.depth([size.width, size.height]);
        self.window.request_redraw();
    }

    fn install(&mut self, dataset: Dataset, mut scene: Scene) -> Result<()> {
        let mut raw = scene.style.clone();
        raw.thin_features = false;
        let presence = Presence::from_style(&raw);
        let terrain = Terrain::new(
            &self.gpu,
            dataset,
            self.config.format,
            self.budgets,
            presence.clone(),
        )?;
        if let Some(benchmark) = &mut self.benchmark {
            benchmark.target = Some(scene.camera.clone());
            scene.camera = Camera::fit(&terrain.dataset, &scene.scale)?;
        }
        let [x, y] = scene.camera.target_pixel;
        self.go_to = format!("{x},{y}");
        self.region = format!(
            "0,0,{},{}",
            terrain.dataset.manifest.width, terrain.dataset.manifest.height
        );
        self.loaded = Some(Loaded {
            orbit: None,
            scene,
            terrain,
            presence,
        });
        self.import = None;
        self.overview = None;
        self.overview_failed = None;
        self.inspect = None;
        self.inspect_signature = None;
        self.inspect_text.clear();
        self.note(Ok(()));
        Ok(())
    }

    fn note(&mut self, result: Result<()>) {
        match result {
            Ok(()) => {
                self.status.clear();
                self.error = false;
            }
            Err(e) => {
                self.status = format!("{e:#}");
                self.error = true;
            }
        }
    }

    fn start_import(&mut self, inputs: Inputs, location: Location) {
        self.status = "Validating PNG headers…".into();
        self.error = false;
        match Task::start("hmv-import", move |sender, cancelled| {
            let output = (|| {
                let dataset = auto_prepare(
                    &inputs,
                    location.strict,
                    &|| cancelled.load(Ordering::Relaxed),
                    &|p| {
                        let _ = sender.send(ImportMessage::Progress(p.into()));
                    },
                )?;
                let mut scene = Scene::new(&dataset)?;
                apply_location(&dataset, &mut scene, &location)?;
                Ok((dataset, scene))
            })();
            let _ = sender.send(ImportMessage::Done(Box::new(output)));
        }) {
            Ok(task) => self.import = Some(task),
            Err(error) => self.note(Err(error)),
        }
    }

    fn poll_tasks(&mut self) {
        while let Some(message) = self
            .import
            .as_ref()
            .and_then(|task| task.result.try_recv().ok())
        {
            match message {
                ImportMessage::Progress(text) => {
                    self.status = text;
                    self.error = false;
                }
                ImportMessage::Done(result) => {
                    self.import = None;
                    let result = result.and_then(|(dataset, scene)| self.install(dataset, scene));
                    if result.is_ok() {
                        self.import_draft = ImportDraft::default();
                        self.import_dialog = false;
                    } else if self.import_draft.height.is_some() {
                        self.import_dialog = true;
                    }
                    self.note(result);
                }
            }
        }
        if let Some(result) = self
            .overview
            .as_ref()
            .and_then(|(_, task)| task.result.try_recv().ok())
        {
            let (presence, _) = self.overview.take().unwrap();
            match result {
                Ok(()) => {
                    if let Some(loaded) = &mut self.loaded {
                        loaded.terrain.change_presence(presence.clone());
                        loaded.presence = presence;
                    }
                }
                Err(e) => {
                    self.overview_failed = Some(presence);
                    self.note(Err(e));
                }
            }
        }
    }

    fn ensure_overview(&mut self) {
        let Some(loaded) = &mut self.loaded else {
            return;
        };
        let presence = Presence::from_style(&loaded.scene.style);
        if presence == loaded.presence {
            self.overview_failed = None;
            return;
        }
        if self.overview.is_some() || self.overview_failed.as_ref() == Some(&presence) {
            return;
        }
        if !loaded.scene.style.thin_features {
            loaded.terrain.change_presence(presence.clone());
            loaded.presence = presence;
            return;
        }
        let dataset = loaded.terrain.dataset.clone();
        let requested = presence.clone();
        match Task::start("hmv-mask-presence", move |sender, cancelled| {
            let result = requested.ensure(&dataset, &|| cancelled.load(Ordering::Relaxed), &|_| {});
            let _ = sender.send(result);
        }) {
            Ok(task) => self.overview = Some((presence, task)),
            Err(e) => self.note(Err(e)),
        }
    }

    fn redraw(&mut self) -> Result<bool> {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(false);
        }
        self.poll_tasks();
        let dt = self.last_frame.elapsed();
        self.last_frame = Instant::now();
        let mut viewport = Rect::NOTHING;
        let context = self.egui.clone();
        let mut raw = self.egui_input.take_egui_input(&self.window);
        let hovering_png = raw.hovered_files.iter().any(|file| {
            file.path
                .as_ref()
                .and_then(|path| path.extension())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
        });
        if self.benchmark.is_none() && !raw.dropped_files.is_empty() {
            if self.import.is_some() {
                self.note(Err(fault(
                    "IMPORT_IN_PROGRESS",
                    "Wait for the current import or cancel it before dropping files.",
                )));
            } else {
                self.import_dialog = true;
                let mut result = Ok(());
                for file in raw.dropped_files.drain(..) {
                    if let Some(path) = file.path {
                        if let Err(error) = self.import_draft.drop_file(path) {
                            result = Err(error);
                        }
                    }
                }
                self.note(result);
            }
        }
        let output = context.run(raw, |ctx| {
            if self.benchmark.is_none() {
                self.controls(ctx);
            }
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show(ctx, |ui| {
                    viewport = ui.max_rect();
                    let response = ui.allocate_rect(viewport, egui::Sense::click_and_drag());
                    if self.benchmark.is_none() {
                        self.navigate(ui, &response, dt.as_secs_f32().min(0.1));
                    }
                    if self.loaded.is_none() && self.import.is_none() && !self.import_dialog {
                        ui.painter().text(
                            viewport.center(),
                            egui::Align2::CENTER_CENTER,
                            "Drop a height PNG here, or open a prepared cache",
                            egui::FontId::proportional(19.),
                            Color32::LIGHT_GRAY,
                        );
                    }
                    if hovering_png && self.benchmark.is_none() && self.import.is_none() {
                        ui.painter().rect_stroke(
                            viewport.shrink(5.),
                            5.,
                            egui::Stroke::new(2.0_f32, Color32::LIGHT_BLUE),
                            egui::StrokeKind::Inside,
                        );
                    }
                });
        });
        self.ensure_overview();
        let scale = output.pixels_per_point;
        let left = (viewport.min.x * scale)
            .round()
            .clamp(0., size.width.saturating_sub(1) as f32);
        let top = (viewport.min.y * scale)
            .round()
            .clamp(0., size.height.saturating_sub(1) as f32);
        let width = (viewport.width() * scale)
            .round()
            .clamp(1., size.width as f32 - left);
        let height = (viewport.height() * scale)
            .round()
            .clamp(1., size.height as f32 - top);
        let view_size = [width as u32, height as u32];
        if let Some(loaded) = &mut self.loaded {
            self.lod = loaded
                .terrain
                .update(&self.gpu, &loaded.scene, view_size, true)?;
        }
        self.egui_input
            .handle_platform_output(&self.window, output.platform_output);
        let frame = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Outdated | wgpu::SurfaceError::Lost) => {
                self.resize(size);
                return Ok(false);
            }
            Err(wgpu::SurfaceError::Timeout) => {
                self.window.request_redraw();
                return Ok(false);
            }
            Err(e) => return Err(e.into()),
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [size.width, size.height],
            pixels_per_point: scale,
        };
        let paint = context.tessellate(output.shapes, scale);
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for (id, delta) in &output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.gpu.device, &self.gpu.queue, *id, delta);
        }
        let commands = self.egui_renderer.update_buffers(
            &self.gpu.device,
            &self.gpu.queue,
            &mut encoder,
            &paint,
            &screen,
        );
        if let Some(loaded) = &self.loaded {
            loaded.terrain.draw(
                &mut encoder,
                &view,
                &self.depth,
                Some([left, top, width, height]),
            );
        }
        {
            let load = if self.loaded.is_some() {
                wgpu::LoadOp::Load
            } else {
                wgpu::LoadOp::Clear(gpu::BACKGROUND)
            };
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Controls"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            self.egui_renderer
                .render(&mut pass.forget_lifetime(), &paint, &screen);
        }
        self.gpu
            .queue
            .submit(commands.into_iter().chain([encoder.finish()]));
        self.window.pre_present_notify();
        frame.present();
        for id in &output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        if let (Some(benchmark), Some(loaded)) = (&mut self.benchmark, &mut self.loaded) {
            if benchmark.frame(
                loaded,
                &self.lod,
                [size.width, size.height],
                self.budgets,
                &self.gpu,
                dt,
            )? {
                self.benchmark = None;
                return Ok(true);
            }
        }
        if self.import.is_some()
            || self.overview.is_some()
            || self.benchmark.is_some()
            || (self.loaded.is_some() && !self.lod.settled)
        {
            self.window.request_redraw();
        }
        Ok(false)
    }
}
