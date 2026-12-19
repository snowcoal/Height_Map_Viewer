use crate::{
    error::fault,
    scene::{MaskRule, Scale, Style},
};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashSet, VecDeque},
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

pub const CELLS: u32 = 256;
const VERSION: u32 = 2;
const STRIP_LIMIT: u64 = 128 << 20;

pub fn parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

pub fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(parent_dir(path))?;
    serde_json::to_writer_pretty(tmp.as_file_mut(), value)?;
    tmp.as_file_mut().write_all(b"\n")?;
    tmp.as_file().sync_all()?;
    tmp.persist(path)?;
    Ok(())
}

#[derive(Clone, Debug)]
pub struct MaskInput {
    pub name: String,
    pub path: PathBuf,
    pub match_value: u8,
    pub match_at_least: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Source {
    pub path: PathBuf,
    pub bytes: u64,
    pub modified_ns: Option<u128>,
    pub blake3: String,
}

impl Source {
    fn stat(path: &Path) -> Result<Self> {
        let path = path
            .canonicalize()
            .with_context(|| format!("Opening {}", path.display()))?;
        let meta = fs::metadata(&path)?;
        Ok(Self {
            path,
            bytes: meta.len(),
            modified_ns: meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|t| t.as_nanos()),
            blake3: String::new(),
        })
    }

    fn same_stat(&self, other: &Self) -> bool {
        self.path == other.path
            && self.bytes == other.bytes
            && self.modified_ns.is_some()
            && self.modified_ns == other.modified_ns
    }

    fn hash(&self, cancelled: &impl Fn() -> bool) -> Result<String> {
        let mut reader = BufReader::with_capacity(256 << 10, File::open(&self.path)?);
        let mut hasher = blake3::Hasher::new();
        let mut buf = vec![0; 256 << 10];
        loop {
            check_cancel(cancelled)?;
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        Ok(hasher.finalize().to_hex().to_string())
    }
}

struct HashReader<R> {
    input: R,
    hash: blake3::Hasher,
}

impl<R: Read> Read for HashReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.input.read(buf)?;
        self.hash.update(&buf[..n]);
        Ok(n)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mask {
    pub name: String,
    pub source: Source,
    #[serde(default)]
    pub has_alpha: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub cache_version: u32,
    pub id: String,
    pub width: u32,
    pub height: u32,
    pub height_bits: u8,
    pub height_source: Source,
    pub masks: Vec<Mask>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Current {
    generation: String,
    scale: Scale,
    style: Style,
}

#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq, Serialize)]
pub struct Key {
    pub level: usize,
    pub x: u32,
    pub y: u32,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Bounds {
    pub min: u16,
    pub max: u16,
    pub error: f32,
}

#[derive(Clone, Copy)]
struct Axis {
    samples: u32,
    tiles: u32,
}

impl Axis {
    fn new(samples: u32) -> Self {
        Self {
            samples,
            tiles: (samples - 1).div_ceil(CELLS),
        }
    }

    fn before(self, i: u32) -> u64 {
        if i == 0 {
            return 0;
        }
        if i == self.tiles {
            return self.samples as u64 + 3 * (self.tiles as u64 - 1);
        }
        // The first strip has no leading halo. Internal strips overlap by three samples.
        i as u64 * (CELLS + 3) as u64 - 1
    }

    fn span(self, i: u32) -> (u32, u32) {
        let start = (i * CELLS).saturating_sub(1);
        let count = (self.before(i + 1) - self.before(i)) as u32;
        (start, count)
    }
}

#[derive(Clone, Copy)]
pub struct Level {
    x: Axis,
    y: Axis,
    pub step: u32,
    offset: u64,
    index: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub origin: [u32; 2],
    pub stored_origin: [u32; 2],
    pub cells: [u32; 2],
    pub stored: [u32; 2],
    pub offset: u64,
}

impl Level {
    pub fn tiles(self) -> [u32; 2] {
        [self.x.tiles, self.y.tiles]
    }

    pub fn samples(self) -> [u32; 2] {
        [self.x.samples, self.y.samples]
    }

    pub fn at(self, level: usize, p: [u32; 2]) -> Key {
        Key {
            level,
            x: (p[0] / CELLS).min(self.x.tiles - 1),
            y: (p[1] / CELLS).min(self.y.tiles - 1),
        }
    }

    pub fn layout(self, key: Key) -> Layout {
        let (sx, w) = self.x.span(key.x);
        let (sy, h) = self.y.span(key.y);
        let origin = [key.x * CELLS, key.y * CELLS];
        Layout {
            origin,
            stored_origin: [sx, sy],
            cells: [
                (self.x.samples - 1 - origin[0]).min(CELLS),
                (self.y.samples - 1 - origin[1]).min(CELLS),
            ],
            stored: [w, h],
            offset: self.offset
                + self.y.before(key.y) * self.x.before(self.x.tiles)
                + h as u64 * self.x.before(key.x),
        }
    }

    fn key_index(self, key: Key) -> usize {
        self.index + key.y as usize * self.x.tiles as usize + key.x as usize
    }
}

fn levels(width: u32, height: u32) -> Result<(Vec<Level>, u64, usize)> {
    if width < 2 || height < 2 || width > i32::MAX as u32 || height > i32::MAX as u32 {
        return Err(fault(
            "INVALID_DIMENSIONS",
            "Terrain axes must each have at least two samples and fit signed 32-bit coordinates.",
        ));
    }
    let mut result = Vec::new();
    let (mut offset, mut index, mut step) = (0u64, 0usize, 1u32);
    loop {
        let x = Axis::new((width - 1).div_ceil(step) + 1);
        let y = Axis::new((height - 1).div_ceil(step) + 1);
        result.push(Level {
            x,
            y,
            step,
            offset,
            index,
        });
        offset = x
            .before(x.tiles)
            .checked_mul(y.before(y.tiles))
            .and_then(|n| offset.checked_add(n))
            .ok_or_else(|| {
                fault(
                    "SIZE_OVERFLOW",
                    "Terrain pack size exceeds addressable storage.",
                )
            })?;
        let count = (x.tiles as usize)
            .checked_mul(y.tiles as usize)
            .and_then(|n| index.checked_add(n))
            .ok_or_else(|| fault("SIZE_OVERFLOW", "Too many terrain tiles."))?;
        index = count;
        if x.tiles == 1 && y.tiles == 1 {
            return Ok((result, offset, index));
        }
        step *= 2;
    }
}

#[derive(Clone)]
pub struct Dataset {
    pub root: PathBuf,
    generation: PathBuf,
    pub manifest: Manifest,
    pub levels: Vec<Level>,
    bounds: std::sync::Arc<Vec<Bounds>>,
    defaults: Current,
    pack_samples: u64,
}

impl Dataset {
    pub fn open(path: &Path, strict: bool) -> Result<Self> {
        let root = path
            .canonicalize()
            .with_context(|| format!("Opening cache {}", path.display()))?;
        let defaults: Current = read_json(&root.join("current.json"))?;
        if !defaults.generation.starts_with("generation-")
            || defaults.generation.contains(['/', '\\', ':'])
        {
            return Err(fault(
                "INVALID_CACHE",
                "Invalid generation path in cache pointer.",
            ));
        }
        let generation = root.join(&defaults.generation);
        let manifest: Manifest = read_json(&generation.join("manifest.json"))?;
        if !matches!(manifest.cache_version, 1 | VERSION) {
            return Err(fault(
                "CACHE_VERSION",
                "Unsupported terrain cache version. Prepare the original PNGs again.",
            ));
        }
        let (levels, pack_samples, count) = levels(manifest.width, manifest.height)?;
        let bounds: Vec<Bounds> = read_json(&generation.join("bounds.json"))?;
        if bounds.len() != count || !matches!(manifest.height_bits, 8 | 16) {
            return Err(fault(
                "INVALID_CACHE",
                "Terrain pack index does not match the manifest.",
            ));
        }
        let dataset = Self {
            root,
            generation,
            manifest,
            levels,
            bounds: bounds.into(),
            defaults,
            pack_samples,
        };
        dataset.defaults.scale.validate()?;
        for i in 0..=dataset.manifest.masks.len() {
            if fs::metadata(dataset.pack_path(i))?.len() != pack_samples * dataset.bpp(i) {
                return Err(fault("INVALID_CACHE", "Terrain pack length does not match the manifest; prepare the original PNGs again."));
            }
        }
        if strict {
            dataset.verify_sources()?;
        }
        Ok(dataset)
    }

    pub fn defaults(&self) -> Result<(Scale, Style)> {
        let mut style = self.defaults.style.clone();
        let defaults = Style::new(std::iter::empty());
        // Upgrade the old stock ramp in prepared caches, without changing custom ramps or scenes.
        if style.slope_min_deg == 0.
            && style.slope_max_deg == 55.
            && style.slope_colors == defaults.slope_colors
        {
            style.slope_max_deg = defaults.slope_max_deg;
        }
        Ok((self.defaults.scale.clone(), style))
    }

    pub fn verify_sources(&self) -> Result<()> {
        for source in std::iter::once(&self.manifest.height_source)
            .chain(self.manifest.masks.iter().map(|m| &m.source))
        {
            if source.hash(&|| false)? != source.blake3 {
                return Err(fault(
                    "STALE_SOURCE",
                    format!(
                        "{} changed; prepare the original PNGs again.",
                        source.path.display()
                    ),
                ));
            }
        }
        Ok(())
    }

    pub fn root_key(&self) -> Key {
        Key {
            level: self.levels.len() - 1,
            x: 0,
            y: 0,
        }
    }

    pub fn children(&self, key: Key) -> impl Iterator<Item = Key> {
        let level = key.level.saturating_sub(1);
        let [nx, ny] = self.levels[level].tiles();
        (0..2)
            .flat_map(move |y| {
                (0..2).map(move |x| Key {
                    level,
                    x: key.x * 2 + x,
                    y: key.y * 2 + y,
                })
            })
            .filter(move |k| key.level > 0 && k.x < nx && k.y < ny)
    }

    pub fn source(&self, level: usize, p: [u32; 2]) -> [u32; 2] {
        let step = self.levels[level].step;
        [
            source_index(p[0], step, self.manifest.width),
            source_index(p[1], step, self.manifest.height),
        ]
    }

    pub fn tile_bounds(&self, key: Key) -> Bounds {
        self.bounds[self.levels[key.level].key_index(key)]
    }
    pub fn rect_bounds(&self, rect: [u32; 4]) -> Result<(u16, u16)> {
        let [left, top, right, bottom] = rect;
        let (mut min, mut max) = (u16::MAX, 0);
        let mut stack = vec![self.root_key()];
        while let Some(key) = stack.pop() {
            let l = self.levels[key.level].layout(key);
            let [x, y] = self.source(key.level, l.origin);
            let [r, b] = self.source(
                key.level,
                [l.origin[0] + l.cells[0], l.origin[1] + l.cells[1]],
            );
            if r < left || b < top || x >= right || y >= bottom {
                continue;
            }
            if x >= left && y >= top && r < right && b < bottom {
                let bounds = self.tile_bounds(key);
                min = min.min(bounds.min);
                max = max.max(bounds.max);
            } else if key.level == 0 {
                let tile = self.tile(key, 0)?;
                for py in y.max(top)..=(bottom - 1).min(b) {
                    for px in x.max(left)..=(right - 1).min(r) {
                        let h = tile.get([px, py]);
                        min = min.min(h);
                        max = max.max(h);
                    }
                }
            } else {
                stack.extend(self.children(key));
            }
        }
        Ok((min, max))
    }
    pub fn max_raw(&self) -> u16 {
        if self.manifest.height_bits == 8 {
            255
        } else {
            65_535
        }
    }
    pub fn spacing(&self, scale: &Scale) -> [f64; 2] {
        [
            scale.width_m / (self.manifest.width - 1) as f64,
            scale.depth_m / (self.manifest.height - 1) as f64,
        ]
    }
    pub fn elevation(&self, raw: u16, scale: &Scale) -> f64 {
        scale.elevation_offset_m
            + f64::from(raw) * scale.elevation_range_m / f64::from(self.max_raw())
    }
    pub fn check_pixel(&self, [x, y]: [u32; 2]) -> Result<()> {
        if x >= self.manifest.width || y >= self.manifest.height {
            return Err(fault(
                "OUT_OF_BOUNDS",
                format!(
                    "Pixel {x},{y} is outside 0..{},0..{} (exclusive).",
                    self.manifest.width, self.manifest.height
                ),
            ));
        }
        Ok(())
    }
    pub fn check_rect(&self, [l, t, r, b]: [u32; 4]) -> Result<()> {
        if l >= r || t >= b || r > self.manifest.width || b > self.manifest.height {
            return Err(fault(
                "OUT_OF_BOUNDS",
                format!(
                    "Expected a non-empty [left,top,right,bottom) inside {}×{}.",
                    self.manifest.width, self.manifest.height
                ),
            ));
        }
        Ok(())
    }

    fn bpp(&self, layer: usize) -> u64 {
        if layer == 0 || self.manifest.masks[layer - 1].has_alpha {
            2
        } else {
            1
        }
    }
    fn pack_path(&self, layer: usize) -> PathBuf {
        pack_path(&self.generation, layer)
    }
    pub fn tile(&self, key: Key, layer: usize) -> Result<Tile> {
        read_tile(
            &File::open(self.pack_path(layer))?,
            self.levels[key.level],
            key,
            self.bpp(layer),
        )
    }
    pub fn raw(&self, pixel: [u32; 2]) -> Result<u16> {
        self.check_pixel(pixel)?;
        Ok(self.tile(self.levels[0].at(0, pixel), 0)?.get(pixel))
    }

    pub fn summary_tile(&self, key: Key, mask: usize, rule: MaskRule) -> Result<Tile> {
        read_tile(
            &File::open(self.summary_path(mask, rule))?,
            self.levels[key.level],
            key,
            1,
        )
    }

    fn summary_path(&self, mask: usize, rule: MaskRule) -> PathBuf {
        let mode = if rule.at_least { "min-" } else { "" };
        self.generation
            .join(format!("presence-{mask}-{mode}{}.pack", rule.value))
    }

    pub fn ensure_summary(
        &self,
        mask: usize,
        rule: MaskRule,
        cancelled: &impl Fn() -> bool,
        progress: &impl Fn(&str),
    ) -> Result<()> {
        if self.levels.len() == 1 {
            return Ok(());
        }
        let path = self.summary_path(mask, rule);
        let first = self.levels[1].offset;
        if fs::metadata(&path).is_ok_and(|m| m.len() == self.pack_samples) {
            return Ok(());
        }
        let _lock = lock(&path.with_extension("lock"))?;
        if fs::metadata(&path).is_ok_and(|m| m.len() == self.pack_samples) {
            return Ok(());
        }
        check_space(&self.generation, self.pack_samples - first)?;
        progress(&format!(
            "Building presence overview for {} {} {}",
            self.manifest.masks[mask].name,
            if rule.at_least { ">=" } else { "=" },
            rule.value,
        ));
        let mut tmp = tempfile::NamedTempFile::new_in(&self.generation)?;
        let pack = File::open(self.pack_path(mask + 1))?;
        let output = tmp.reopen()?;
        let has_alpha = self.manifest.masks[mask].has_alpha;
        // Legacy opaque summaries use 1 for presence. Alpha summaries store the strongest coverage.
        let full = if has_alpha { 255 } else { 1 };
        use std::io::{Seek, SeekFrom};
        tmp.as_file_mut().seek(SeekFrom::Start(first))?;
        {
            let mut writer = BufWriter::with_capacity(1 << 20, tmp.as_file_mut());
            for level in 1..self.levels.len() {
                let prev = self.levels[level - 1];
                let input = if level == 1 { &pack } else { &output };
                let packed_bpp = if level == 1 { self.bpp(mask + 1) } else { 1 };
                let mut child = TileReader::new(input, prev, level - 1, packed_bpp);
                let [nx, ny] = self.levels[level].tiles();
                for y in 0..ny {
                    for x in 0..nx {
                        check_cancel(cancelled)?;
                        let k = Key { level, x, y };
                        let layout = self.levels[level].layout(k);
                        for p in points(layout) {
                            let [cx, cy] = child_coord(p, prev.samples());
                            let px = (cx + 1).min(prev.x.samples - 1);
                            let py = (cy + 1).min(prev.y.samples - 1);
                            let mut coverage = 0;
                            for p in [[cx, cy], [px, cy], [cx, py], [px, py]] {
                                let [raw, alpha] = child.get(p)?.to_le_bytes();
                                let next = if level > 1 {
                                    raw
                                } else if !rule.matches(raw) {
                                    0
                                } else if has_alpha {
                                    alpha
                                } else {
                                    1
                                };
                                coverage = coverage.max(next);
                                if coverage == full {
                                    break;
                                }
                            }
                            writer.write_all(&[coverage])?;
                        }
                    }
                }
                writer.flush()?;
            }
        }
        tmp.as_file().sync_all()?;
        tmp.persist(path)?;
        Ok(())
    }
}

fn source_index(n: u32, step: u32, samples: u32) -> u32 {
    (n as u64 * step as u64).min(samples as u64 - 1) as u32
}

fn child_coord([x, y]: [u32; 2], [w, h]: [u32; 2]) -> [u32; 2] {
    [(x * 2).min(w - 1), (y * 2).min(h - 1)]
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    (|| -> Result<T> { Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?) })()
        .with_context(|| format!("Reading {}", path.display()))
}

fn pack_path(root: &Path, layer: usize) -> PathBuf {
    root.join(format!("layer-{layer}.pack"))
}

pub struct Tile {
    pub layout: Layout,
    pub bytes: Vec<u8>,
    bpp: usize,
}

impl Tile {
    pub fn mask_sample(&self, pixel: [u32; 2]) -> (u8, u8) {
        let [value, alpha] = self.get(pixel).to_le_bytes();
        (value, if self.bpp == 2 { alpha } else { 255 })
    }

    pub fn mask_samples(&self) -> impl Iterator<Item = (u8, u8)> + '_ {
        self.bytes
            .chunks_exact(self.bpp)
            .map(|p| (p[0], p.get(1).copied().unwrap_or(255)))
    }

    pub fn get(&self, [x, y]: [u32; 2]) -> u16 {
        let l = self.layout;
        let i = ((y - l.stored_origin[1]) as usize * l.stored[0] as usize
            + (x - l.stored_origin[0]) as usize)
            * self.bpp;
        if self.bpp == 1 {
            u16::from(self.bytes[i])
        } else {
            u16::from_le_bytes([self.bytes[i], self.bytes[i + 1]])
        }
    }
}

fn read_tile(file: &File, level: Level, key: Key, bpp: u64) -> Result<Tile> {
    let layout = level.layout(key);
    let mut bytes = vec![0; layout.stored[0] as usize * layout.stored[1] as usize * bpp as usize];
    read_at(file, &mut bytes, layout.offset * bpp)?;
    Ok(Tile {
        layout,
        bytes,
        bpp: bpp as usize,
    })
}

fn read_at(file: &File, mut bytes: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !bytes.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, bytes, offset)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, bytes, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        bytes = &mut bytes[n..];
        offset += n as u64;
    }
    Ok(())
}

struct TileReader<'a> {
    file: &'a File,
    level: Level,
    lod: usize,
    bpp: u64,
    cached: VecDeque<(Key, Tile)>,
}

impl<'a> TileReader<'a> {
    fn new(file: &'a File, level: Level, lod: usize, bpp: u64) -> Self {
        Self {
            file,
            level,
            lod,
            bpp,
            cached: VecDeque::new(),
        }
    }

    fn get(&mut self, p: [u32; 2]) -> Result<u16> {
        let key = self.level.at(self.lod, p);
        if let Some(i) = self.cached.iter().position(|(k, _)| *k == key) {
            let item = self.cached.remove(i).unwrap();
            let value = item.1.get(p);
            self.cached.push_front(item);
            return Ok(value);
        }
        let tile = read_tile(self.file, self.level, key, self.bpp)?;
        let value = tile.get(p);
        if self.cached.len() == 16 {
            self.cached.pop_back();
        }
        self.cached.push_front((key, tile));
        Ok(value)
    }
}

fn points(l: Layout) -> impl Iterator<Item = [u32; 2]> {
    let [x, y] = l.stored_origin;
    let [w, h] = l.stored;
    (y..y + h).flat_map(move |py| (x..x + w).map(move |px| [px, py]))
}

fn check_cancel(cancelled: &impl Fn() -> bool) -> Result<()> {
    if cancelled() {
        return Err(fault("CANCELLED", "Preparation cancelled."));
    }
    Ok(())
}

fn lock(path: &Path) -> Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    fs2::FileExt::try_lock_exclusive(&file).map_err(|e| {
        fault(
            "CACHE_BUSY",
            format!(
                "{}: {e}; another operation may be preparing this cache.",
                path.display()
            ),
        )
    })?;
    Ok(file)
}

fn check_space(dir: &Path, bytes: u64) -> Result<()> {
    let available = fs2::available_space(dir)?;
    if bytes > available {
        return Err(fault(
            "DISK_SPACE",
            format!(
                "Need about {bytes} bytes but only {available} are available at {}.",
                dir.display()
            ),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Header {
    width: u32,
    height: u32,
    bits: u8,
    color: png::ColorType,
}

impl Header {
    fn has_alpha(self) -> bool {
        matches!(
            self.color,
            png::ColorType::GrayscaleAlpha | png::ColorType::Rgba
        )
    }
}

fn decoder<R: Read>(reader: R, mask: bool) -> png::Decoder<R> {
    let mut decoder = png::Decoder::new_with_limits(
        reader,
        png::Limits {
            bytes: STRIP_LIMIT as usize,
        },
    );
    if mask {
        // Expand indexed colors and PNG color-key transparency to ordinary RGB/alpha samples.
        decoder.set_transformations(png::Transformations::EXPAND);
    }
    decoder
}

fn header(path: &Path, mask: bool) -> Result<Header> {
    let input = decoder(BufReader::new(File::open(path)?), mask)
        .read_info()
        .map_err(|e| {
            fault(
                "INVALID_PNG",
                format!("{}: {e}; provide a valid PNG.", path.display()),
            )
        })?;
    let info = input.info();
    let (color, depth) = input.output_color_type();
    let bits = depth as u8;
    let supported = if mask {
        bits == 8 && color != png::ColorType::Indexed
    } else {
        color == png::ColorType::Grayscale && info.trns.is_none() && matches!(bits, 8 | 16)
    };
    if info.interlaced || !supported {
        let hint = if mask {
            "export a non-interlaced 8-bit grayscale, RGB, or RGBA mask PNG."
        } else {
            "export a non-interlaced 8/16-bit grayscale height PNG without transparency."
        };
        return Err(fault(
            "UNSUPPORTED_PNG",
            format!(
                "{}: got {:?} {}-bit, interlaced={}; {hint}",
                path.display(),
                info.color_type,
                info.bit_depth as u8,
                info.interlaced
            ),
        ));
    }
    Ok(Header {
        width: info.width,
        height: info.height,
        bits,
        color,
    })
}

pub fn prepare(
    height: &Path,
    masks: &[MaskInput],
    scale: Scale,
    out: &Path,
    strict: bool,
    cancelled: &impl Fn() -> bool,
    progress: &impl Fn(&str),
) -> Result<Dataset> {
    scale.validate()?;
    let mut names = HashSet::new();
    let mut height_source = Source::stat(height)?;
    let h = header(&height_source.path, false)?;
    let mut layers = Vec::new();
    let mut mask_headers = Vec::new();
    for mask in masks {
        if mask.name.trim().is_empty() || !names.insert(&mask.name) {
            return Err(fault(
                "INVALID_LAYER",
                "Mask layer names must be nonempty and unique.",
            ));
        }
        let source = Source::stat(&mask.path)?;
        let m = header(&source.path, true)?;
        if (m.width, m.height) != (h.width, h.height) {
            return Err(fault("MASK_SIZE_MISMATCH", format!("{}: expected {}×{}, actual {}×{}; export an aligned mask at the terrain resolution.",
                source.path.display(), h.width,h.height,m.width,m.height)));
        }
        layers.push(Mask {
            name: mask.name.clone(),
            source,
            has_alpha: m.has_alpha(),
        });
        mask_headers.push(m);
    }
    let (levels, samples, tile_count) = levels(h.width, h.height)?;
    if u64::from(h.width) * u64::from(CELLS + 3) * 2 > STRIP_LIMIT {
        return Err(fault(
            "IMPORT_BUDGET",
            "The row width exceeds the 128 MiB import strip budget.",
        ));
    }
    let needed = samples
        .checked_mul(
            2 + layers
                .iter()
                .map(|m| 1 + u64::from(m.has_alpha))
                .sum::<u64>(),
        )
        .and_then(|v| v.checked_add((tile_count as u64).saturating_mul(80)))
        .ok_or_else(|| {
            fault(
                "SIZE_OVERFLOW",
                "Required disk space exceeds addressable storage.",
            )
        })?;
    let mut style = Style::new(masks.iter().map(|m| (m.name.clone(), m.match_value)));
    for (overlay, input) in style.overlays.iter_mut().zip(masks) {
        overlay.match_at_least = input.match_at_least;
    }
    style.thin_features = masks.iter().any(|m| m.match_at_least);
    fs::create_dir_all(out)?;
    let _lock = lock(&out.join("prepare.lock"))?;
    if let Ok(existing) = Dataset::open(out, false) {
        let matching = existing.manifest.height_source.same_stat(&height_source)
            && existing.manifest.masks.len() == layers.len()
            && existing.manifest.masks.iter().zip(&layers).all(|(a, b)| {
                a.name == b.name && a.has_alpha == b.has_alpha && a.source.same_stat(&b.source)
            });
        if matching && (!strict || existing.verify_sources().is_ok()) {
            check_cancel(cancelled)?;
            write_json(
                &out.join("current.json"),
                &Current {
                    scale,
                    style,
                    ..existing.defaults
                },
            )?;
            return Dataset::open(out, false);
        }
    }
    check_space(out, needed)?;
    let tmp = tempfile::Builder::new()
        .prefix("building-")
        .tempdir_in(out)?;
    let mut bounds = vec![
        Bounds {
            min: 0,
            max: 0,
            error: 0.
        };
        tile_count
    ];
    progress(&format!(
        "Preparing {}×{} terrain (estimated {needed} bytes)",
        h.width, h.height
    ));
    import_layer(
        &tmp.path().join("layer-0.pack"),
        &mut height_source,
        h,
        &levels,
        0,
        &mut bounds,
        cancelled,
        progress,
    )?;
    for (i, layer) in layers.iter_mut().enumerate() {
        progress(&format!("Preparing mask {}", layer.name));
        import_layer(
            &pack_path(tmp.path(), i + 1),
            &mut layer.source,
            mask_headers[i],
            &levels,
            i + 1,
            &mut bounds,
            cancelled,
            progress,
        )?;
    }
    let mut identity = blake3::Hasher::new();
    identity.update(height_source.blake3.as_bytes());
    for layer in &layers {
        identity.update(&(layer.name.len() as u64).to_le_bytes());
        identity.update(layer.name.as_bytes());
        identity.update(layer.source.blake3.as_bytes());
    }
    let manifest = Manifest {
        cache_version: VERSION,
        id: identity.finalize().to_hex().to_string(),
        width: h.width,
        height: h.height,
        height_bits: h.bits,
        height_source,
        masks: layers,
    };
    write_json(&tmp.path().join("manifest.json"), &manifest)?;
    write_json(&tmp.path().join("bounds.json"), &bounds)?;
    check_cancel(cancelled)?;
    let generation =
        tmp.path()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .replacen("building-", "generation-", 1);
    let old = tmp.keep();
    if let Err(e) = fs::rename(&old, out.join(&generation)) {
        let _ = fs::remove_dir_all(&old);
        return Err(e.into());
    }
    write_json(
        &out.join("current.json"),
        &Current {
            generation,
            scale,
            style,
        },
    )?;
    Dataset::open(out, false)
}

#[allow(clippy::too_many_arguments)]
fn import_layer(
    path: &Path,
    source: &mut Source,
    h: Header,
    levels: &[Level],
    layer: usize,
    bounds: &mut [Bounds],
    cancelled: &impl Fn() -> bool,
    progress: &impl Fn(&str),
) -> Result<()> {
    // Hash the same byte stream that is decoded, including bytes after the PNG image data.
    let mut input = HashReader {
        input: BufReader::with_capacity(256 << 10, File::open(&source.path)?),
        hash: blake3::Hasher::new(),
    };
    let mask = layer != 0;
    let mut reader = decoder(&mut input, mask)
        .read_info()
        .with_context(|| format!("Decoding {}", source.path.display()))?;
    let info = reader.info();
    if info.width != h.width
        || info.height != h.height
        || reader.output_color_type().1 as u8 != h.bits
        || reader.output_color_type().0 != h.color
        || info.interlaced
        || (!mask && info.trns.is_some())
    {
        return Err(fault(
            "SOURCE_CHANGED",
            format!(
                "{} changed after header validation; retry prepare.",
                source.path.display()
            ),
        ));
    }
    let file = File::create(path)?;
    let input_pack = File::open(path)?;
    let mut writer = BufWriter::with_capacity(1 << 20, file);
    let base = levels[0];
    let [nx, ny] = base.tiles();
    let mut strip = VecDeque::with_capacity((CELLS + 3) as usize);
    let (mut first_row, mut next_row) = (0, 0);
    let pack_bpp = if mask && !h.has_alpha() { 1 } else { 2 };
    let strip_bpp = if mask {
        pack_bpp
    } else {
        (h.bits / 8) as usize
    };
    for y in 0..ny {
        let (start, count) = base.y.span(y);
        while first_row < start {
            strip.pop_front();
            first_row += 1;
        }
        while next_row < start + count {
            check_cancel(cancelled)?;
            let row = reader
                .next_row()?
                .ok_or_else(|| fault("INVALID_PNG", "Unexpected end of PNG scanlines."))?;
            strip.push_back(if mask {
                mask_row(row.data(), h.color)
            } else {
                row.data().to_vec()
            });
            next_row += 1;
        }
        for x in 0..nx {
            check_cancel(cancelled)?;
            let key = Key { level: 0, x, y };
            let l = base.layout(key);
            let mut limits = Bounds {
                min: u16::MAX,
                max: 0,
                error: 0.,
            };
            for (row_index, row) in strip.iter().enumerate() {
                let from = l.stored_origin[0] as usize * strip_bpp;
                let data = &row[from..from + l.stored[0] as usize * strip_bpp];
                if mask {
                    writer.write_all(data)?;
                    continue;
                }
                for (i, bytes) in data.chunks_exact(strip_bpp).enumerate() {
                    let value = if strip_bpp == 1 {
                        u16::from(bytes[0])
                    } else {
                        u16::from_be_bytes([bytes[0], bytes[1]])
                    };
                    writer.write_all(&value.to_le_bytes())?;
                    let px = l.stored_origin[0] + i as u32;
                    let py = start + row_index as u32;
                    if (l.origin[0]..=l.origin[0] + l.cells[0]).contains(&px)
                        && (l.origin[1]..=l.origin[1] + l.cells[1]).contains(&py)
                    {
                        limits.min = limits.min.min(value);
                        limits.max = limits.max.max(value);
                    }
                }
            }
            if layer == 0 {
                bounds[base.key_index(key)] = limits;
            }
        }
        if (y + 1) % 8 == 0 || y + 1 == ny {
            progress(&format!("Decoded {next_row}/{} rows", h.height));
        }
    }
    reader.finish()?;
    drop(reader);
    let mut remainder = [0; 8192];
    while input.read(&mut remainder)? != 0 {
        check_cancel(cancelled)?;
    }
    if !source.same_stat(&Source::stat(&source.path)?) {
        return Err(fault(
            "SOURCE_CHANGED",
            format!(
                "{} changed during import; retry prepare.",
                source.path.display()
            ),
        ));
    }
    source.blake3 = input.hash.finalize().to_hex().to_string();
    writer.flush()?;
    for (level, &current) in levels.iter().enumerate().skip(1) {
        let prev = levels[level - 1];
        let mut child = TileReader::new(&input_pack, prev, level - 1, pack_bpp as u64);
        let [nx, ny] = current.tiles();
        for y in 0..ny {
            for x in 0..nx {
                check_cancel(cancelled)?;
                let key = Key { level, x, y };
                let l = current.layout(key);
                let mut coarse = Tile {
                    layout: l,
                    bytes: Vec::new(),
                    bpp: pack_bpp,
                };
                for p in points(l) {
                    let value = child.get(child_coord(p, prev.samples()))?;
                    coarse
                        .bytes
                        .extend_from_slice(&value.to_le_bytes()[..coarse.bpp]);
                }
                if layer == 0 {
                    bounds[current.key_index(key)] =
                        parent_bounds(key, &coarse, current, &mut child, bounds, h)?;
                }
                writer.write_all(&coarse.bytes)?;
            }
        }
        writer.flush()?;
    }
    writer.get_ref().sync_all()?;
    Ok(())
}

fn mask_row(row: &[u8], color: png::ColorType) -> Vec<u8> {
    if !matches!(color, png::ColorType::Rgb | png::ColorType::Rgba) {
        return row.to_vec();
    }
    let channels = color.samples();
    let mut output = Vec::with_capacity(row.len() / channels * (channels - 2));
    for p in row.chunks_exact(channels) {
        // Rounded Rec.709 luma, with integer weights that preserve equal RGB channels exactly.
        let luma = (2126 * u32::from(p[0]) + 7152 * u32::from(p[1]) + 722 * u32::from(p[2]) + 5000)
            / 10_000;
        output.push(luma as u8);
        if channels == 4 {
            output.push(p[3]);
        }
    }
    output
}

fn parent_bounds(
    key: Key,
    coarse: &Tile,
    current: Level,
    child: &mut TileReader<'_>,
    bounds: &[Bounds],
    header: Header,
) -> Result<Bounds> {
    let prev = child.level;
    let mut result = Bounds {
        min: u16::MAX,
        max: 0,
        error: 0.,
    };
    let end = [2 * (key.x + 1), 2 * (key.y + 1)];
    for y in 2 * key.y..end[1].min(prev.y.tiles) {
        for x in 2 * key.x..end[0].min(prev.x.tiles) {
            let b = bounds[prev.key_index(Key {
                level: key.level - 1,
                x,
                y,
            })];
            result.min = result.min.min(b.min);
            result.max = result.max.max(b.max);
            result.error = result.error.max(b.error);
        }
    }
    let l = coarse.layout;
    let [x0, y0] = child_coord(l.origin, prev.samples());
    let [x1, y1] = child_coord(
        [l.origin[0] + l.cells[0], l.origin[1] + l.cells[1]],
        prev.samples(),
    );
    let mut delta = 0f64;
    for y in y0..=y1 {
        for x in x0..=x1 {
            if x % 2 == 0 && y % 2 == 0 {
                continue;
            }
            let [u, v] = [
                (x / 2).min(l.origin[0] + l.cells[0] - 1),
                (y / 2).min(l.origin[1] + l.cells[1] - 1),
            ];
            let fraction = |p, q, n| {
                let a = source_index(q, current.step, n);
                let b = source_index(q + 1, current.step, n);
                f64::from(source_index(p, prev.step, n) - a) / f64::from(b - a)
            };
            let t = fraction(x, u, header.width);
            let s = fraction(y, v, header.height);
            let a = f64::from(coarse.get([u, v]));
            let b = f64::from(coarse.get([u + 1, v]));
            let c = f64::from(coarse.get([u, v + 1]));
            let d = f64::from(coarse.get([u + 1, v + 1]));
            let approx = if t >= s {
                a + t * (b - a) + s * (d - b)
            } else {
                a + s * (c - a) + t * (d - c)
            };
            delta = delta.max((approx - f64::from(child.get([x, y])?)).abs());
        }
    }
    // On partial edge cells the fine and coarse diagonals need not coincide.
    // The full height interval remains a conservative bound in those cells.
    if (header.width - 1) % current.step != 0 && x1 == prev.x.samples - 1
        || (header.height - 1) % current.step != 0 && y1 == prev.y.samples - 1
    {
        result.error = f32::from(result.max - result.min);
    } else {
        result.error = (result.error + delta.ceil() as f32).min(f32::from(result.max - result.min));
    }
    Ok(result)
}
