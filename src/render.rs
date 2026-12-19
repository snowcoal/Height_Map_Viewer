use crate::{
    dataset::{self, Dataset},
    error::fault,
    gpu::{self, Budgets, Gpu, LodReport, Presence, Terrain},
    scene::Scene,
};
use anyhow::{Context, Result};
use serde::Serialize;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};
use wgpu::*;

#[derive(Serialize)]
pub struct Capture {
    path: PathBuf,
    width: u32,
    height: u32,
    adapter: String,
    lod: LodReport,
    scene: Scene,
}

pub fn capture(
    dataset: Dataset,
    scene: Scene,
    size: [u32; 2],
    target: &Path,
    budgets: Budgets,
    timeout: Duration,
    quiet: bool,
) -> Result<Capture> {
    let start = Instant::now();
    let check = || start.elapsed() >= timeout;
    let timed_out = || {
        fault(
            "RENDER_TIMEOUT",
            format!(
                "View did not settle and read back within {:.2} seconds.",
                timeout.as_secs_f64()
            ),
        )
    };
    let [width, height] = size;
    let bytes_per_row = width
        .checked_mul(4)
        .and_then(|v| v.checked_add(255))
        .map(|v| v / 256 * 256)
        .ok_or_else(|| fault("INVALID_SIZE", "Render size is too large."))?;
    let staging_size = u64::from(bytes_per_row) * u64::from(height);
    if width == 0 || height == 0 || staging_size > 256 << 20 {
        return Err(fault(
            "INVALID_SIZE",
            "Render dimensions must be positive and require at most 256 MiB of readback.",
        ));
    }
    let instance = gpu::instance();
    let gpu = pollster::block_on(Gpu::new(&instance, None))?;
    let limits = gpu.device.limits();
    if width.max(height) > limits.max_texture_dimension_2d || staging_size > limits.max_buffer_size
    {
        return Err(fault(
            "GPU_CAPACITY",
            "The requested image exceeds the adapter's texture or buffer size limit.",
        ));
    }
    let presence = Presence::from_style(&scene.style);
    presence
        .ensure(&dataset, &check, &|p| {
            if !quiet {
                eprintln!("{p}");
            }
        })
        .map_err(|error| if check() { timed_out() } else { error })?;
    let format = TextureFormat::Rgba8UnormSrgb;
    let mut terrain = Terrain::new(&gpu, dataset, format, budgets, presence)?;
    let lod = loop {
        if check() {
            return Err(timed_out());
        }
        let report = terrain.update(&gpu, &scene, size, false)?;
        gpu.queue.submit([]);
        let _ = gpu.device.poll(Maintain::Poll);
        if report.settled {
            break report;
        }
        thread::sleep(Duration::from_millis(2));
    };
    let color = gpu.texture(
        "Capture color",
        size,
        1,
        format,
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
    );
    let view = color.create_view(&TextureViewDescriptor::default());
    let depth = gpu.depth(size);
    let readback = gpu.device.create_buffer(&BufferDescriptor {
        label: Some("Capture readback"),
        size: staging_size,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device
        .create_command_encoder(&CommandEncoderDescriptor::default());
    terrain.draw(&mut encoder, &view, &depth, None);
    encoder.copy_texture_to_buffer(
        TexelCopyTextureInfo {
            texture: &color,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        TexelCopyBufferInfo {
            buffer: &readback,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit([encoder.finish()]);
    let slice = readback.slice(..);
    let (sender, receiver) = mpsc::channel();
    slice.map_async(MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    loop {
        let _ = gpu.device.poll(Maintain::Poll);
        match receiver.try_recv() {
            Ok(result) => {
                result.context("GPU image readback failed")?;
                break;
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                return Err(fault("NO_GPU", "GPU readback was disconnected."))
            }
            Err(mpsc::TryRecvError::Empty) if check() => return Err(timed_out()),
            Err(mpsc::TryRecvError::Empty) => thread::sleep(Duration::from_millis(2)),
        }
    }
    let pixels = slice.get_mapped_range();
    fs::create_dir_all(dataset::parent_dir(target))?;
    let mut tmp = tempfile::NamedTempFile::new_in(dataset::parent_dir(target))?;
    {
        let mut png = png::Encoder::new(tmp.as_file_mut(), width, height);
        png.set_color(png::ColorType::Rgba);
        png.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        let mut png_writer = png.write_header()?;
        let mut writer = png_writer.stream_writer()?;
        use std::io::Write;
        for row in pixels.chunks_exact(bytes_per_row as usize) {
            writer.write_all(&row[..width as usize * 4])?;
        }
        writer.finish()?;
        png_writer.finish()?;
    }
    drop(pixels);
    readback.unmap();
    tmp.as_file().sync_all()?;
    tmp.persist(target)?;
    Ok(Capture {
        path: target.canonicalize()?,
        width,
        height,
        adapter: format!(
            "{} ({:?})",
            gpu.adapter.get_info().name,
            gpu.adapter.get_info().backend
        ),
        lod,
        scene,
    })
}
