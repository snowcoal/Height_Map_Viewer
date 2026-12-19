use crate::{
    dataset::{Dataset, Key, Tile},
    error::fault,
    scene::{MaskRule, Scale, Style},
};
use anyhow::Result;
use glam::{DVec3, Vec3};
use serde::Serialize;

#[derive(Serialize)]
pub struct MaskSample<'a> {
    pub name: &'a str,
    pub raw: u8,
    pub alpha: u8,
    match_value: u8,
    match_at_least: bool,
    pub matches: bool,
}

#[derive(Serialize)]
pub struct Probe<'a> {
    pub pixel: [u32; 2],
    pub raw_height: u16,
    pub elevation_m: f64,
    pub slope_deg: f64,
    pub world_m: [f64; 3],
    pub masks: Vec<MaskSample<'a>>,
}

pub fn slope(dataset: &Dataset, scale: &Scale, tile: &Tile, [x, y]: [u32; 2]) -> f64 {
    degrees_from_gradient(gradient_squared(dataset, scale, tile, [x, y]))
}

fn degrees_from_gradient(value: f64) -> f64 {
    value.sqrt().atan().to_degrees()
}

fn gradient_squared(dataset: &Dataset, scale: &Scale, tile: &Tile, [x, y]: [u32; 2]) -> f64 {
    let [dx, dz] = dataset.spacing(scale);
    let xm = x.saturating_sub(1);
    let xp = (x + 1).min(dataset.manifest.width - 1);
    let ym = y.saturating_sub(1);
    let yp = (y + 1).min(dataset.manifest.height - 1);
    let unit = scale.elevation_range_m / f64::from(dataset.max_raw());
    let gx = (f64::from(tile.get([xp, y])) - f64::from(tile.get([xm, y]))) * unit
        / (f64::from(xp - xm) * dx);
    let gz = (f64::from(tile.get([x, yp])) - f64::from(tile.get([x, ym]))) * unit
        / (f64::from(yp - ym) * dz);
    gx * gx + gz * gz
}

pub fn probe<'a>(
    dataset: &'a Dataset,
    scale: &Scale,
    style: &Style,
    pixel: [u32; 2],
) -> Result<Probe<'a>> {
    dataset.check_pixel(pixel)?;
    let key = dataset.levels[0].at(0, pixel);
    let heights = dataset.tile(key, 0)?;
    let raw_height = heights.get(pixel);
    let elevation_m = dataset.elevation(raw_height, scale);
    let [dx, dz] = dataset.spacing(scale);
    let mut masks = Vec::new();
    for (i, layer) in dataset.manifest.masks.iter().enumerate() {
        let (raw, alpha) = dataset.tile(key, i + 1)?.mask_sample(pixel);
        let rule = style.overlays[i].rule();
        masks.push(MaskSample {
            name: &layer.name,
            raw,
            alpha,
            match_value: rule.value,
            match_at_least: rule.at_least,
            matches: rule.matches(raw) && alpha > 0,
        });
    }
    Ok(Probe {
        pixel,
        raw_height,
        elevation_m,
        slope_deg: slope(dataset, scale, &heights, pixel),
        world_m: [
            f64::from(pixel[0]) * dx,
            elevation_m,
            f64::from(pixel[1]) * dz,
        ],
        masks,
    })
}

#[derive(Serialize)]
pub struct MatchCount<'a> {
    name: &'a str,
    match_value: u8,
    match_at_least: bool,
    matching_pixels: u64,
    representative_pixel: Option<[u32; 2]>,
    steepest_matching_pixel: Option<[u32; 2]>,
    max_matching_slope_deg: Option<f64>,
}

#[derive(Serialize)]
pub struct Region<'a> {
    rect: [u32; 4],
    pixel_count: u64,
    elevation_min_m: f64,
    elevation_max_m: f64,
    slope_min_deg: f64,
    slope_max_deg: f64,
    masks: Vec<MatchCount<'a>>,
}

pub fn region<'a>(
    dataset: &'a Dataset,
    scale: &Scale,
    style: &Style,
    rect: [u32; 4],
    filter: Option<&str>,
    override_match: Option<u8>,
) -> Result<Region<'a>> {
    dataset.check_rect(rect)?;
    let [left, top, right, bottom] = rect;
    let base = dataset.levels[0];
    let begin = base.at(0, [left, top]);
    let end = base.at(0, [right - 1, bottom - 1]);
    let selected: Vec<_> = dataset
        .manifest
        .masks
        .iter()
        .enumerate()
        .filter(|(_, l)| filter.is_none_or(|name| name == l.name))
        .collect();
    if let Some(name) = filter.filter(|_| selected.is_empty()) {
        return Err(fault("UNKNOWN_LAYER", format!("No mask named {name:?}.")));
    }
    let mut counts: Vec<_> = selected
        .iter()
        .map(|(i, l)| {
            let rule = override_match.map_or_else(|| style.overlays[*i].rule(), MaskRule::exact);
            MatchCount {
                name: &l.name,
                match_value: rule.value,
                match_at_least: rule.at_least,
                matching_pixels: 0,
                representative_pixel: None,
                steepest_matching_pixel: None,
                max_matching_slope_deg: None,
            }
        })
        .collect();
    let (mut lo, mut hi) = (u16::MAX, 0);
    let (mut min_gradient, mut max_gradient) = (f64::INFINITY, 0f64);
    for y in begin.y..=end.y {
        for x in begin.x..=end.x {
            let key = Key { level: 0, x, y };
            let heights = dataset.tile(key, 0)?;
            let l = heights.layout;
            // Shared edges belong to the tile on their right/bottom, except at the world edge.
            let x_end = (l.origin[0] + l.cells[0] + u32::from(x + 1 == base.tiles()[0])).min(right);
            let y_end =
                (l.origin[1] + l.cells[1] + u32::from(y + 1 == base.tiles()[1])).min(bottom);
            let points = || {
                (top.max(l.origin[1])..y_end)
                    .flat_map(|py| (left.max(l.origin[0])..x_end).map(move |px| [px, py]))
            };
            for p in points() {
                let raw = heights.get(p);
                lo = lo.min(raw);
                hi = hi.max(raw);
                let gradient = gradient_squared(dataset, scale, &heights, p);
                min_gradient = min_gradient.min(gradient);
                max_gradient = max_gradient.max(gradient);
            }
            for ((i, _), count) in selected.iter().zip(&mut counts) {
                let mask = dataset.tile(key, i + 1)?;
                let rule = MaskRule {
                    value: count.match_value,
                    at_least: count.match_at_least,
                };
                for p in points() {
                    let (raw, alpha) = mask.mask_sample(p);
                    if rule.matches(raw) && alpha > 0 {
                        count.matching_pixels += 1;
                        if count
                            .representative_pixel
                            .is_none_or(|old| (p[1], p[0]) < (old[1], old[0]))
                        {
                            count.representative_pixel = Some(p);
                        }
                        let gradient = gradient_squared(dataset, scale, &heights, p);
                        let current = count.max_matching_slope_deg;
                        if current.is_none_or(|old| gradient > old)
                            || current == Some(gradient)
                                && count
                                    .steepest_matching_pixel
                                    .is_some_and(|old| (p[1], p[0]) < (old[1], old[0]))
                        {
                            count.max_matching_slope_deg = Some(gradient);
                            count.steepest_matching_pixel = Some(p);
                        }
                    }
                }
            }
        }
    }
    for count in &mut counts {
        count.max_matching_slope_deg = count.max_matching_slope_deg.map(degrees_from_gradient);
    }
    Ok(Region {
        rect,
        pixel_count: u64::from(right - left) * u64::from(bottom - top),
        elevation_min_m: dataset.elevation(lo, scale),
        elevation_max_m: dataset.elevation(hi, scale),
        slope_min_deg: degrees_from_gradient(min_gradient),
        slope_max_deg: degrees_from_gradient(max_gradient),
        masks: counts,
    })
}

pub struct Pick {
    pub pixel: [u32; 2],
    pub point: Vec3,
}

struct Ray<'a> {
    dataset: &'a Dataset,
    spacing: [f64; 2],
    height_per_count: f64,
    origin: DVec3,
    direction: DVec3,
}

pub fn pick(
    dataset: &Dataset,
    scale: &Scale,
    exaggeration: f32,
    origin: Vec3,
    direction: Vec3,
) -> Result<Option<Pick>> {
    let ray = Ray {
        dataset,
        spacing: dataset.spacing(scale),
        height_per_count: scale.elevation_range_m * f64::from(exaggeration)
            / f64::from(dataset.max_raw()),
        origin: origin.as_dvec3(),
        direction: direction.as_dvec3(),
    };
    let Some(distance) = ray.visit(dataset.root_key(), f64::INFINITY)? else {
        return Ok(None);
    };
    let point = ray.origin + ray.direction * distance;
    let pixel = [
        (point.x / ray.spacing[0]).round() as u32,
        (point.z / ray.spacing[1]).round() as u32,
    ];
    Ok(Some(Pick {
        pixel: [
            pixel[0].min(dataset.manifest.width - 1),
            pixel[1].min(dataset.manifest.height - 1),
        ],
        point: point.as_vec3(),
    }))
}

impl Ray<'_> {
    fn slab(&self, lo: [f64; 3], hi: [f64; 3], limit: f64) -> Option<(f64, f64)> {
        let (mut enter, mut exit) = (0f64, limit);
        for i in 0..3 {
            let origin = self.origin[i];
            let direction = self.direction[i];
            if direction.abs() < 1e-14 {
                if origin < lo[i] || origin > hi[i] {
                    return None;
                }
                continue;
            }
            let a = (lo[i] - origin) / direction;
            let b = (hi[i] - origin) / direction;
            enter = enter.max(a.min(b));
            exit = exit.min(a.max(b));
        }
        (enter <= exit).then_some((enter, exit))
    }

    fn interval(&self, key: Key, limit: f64) -> Option<(f64, f64)> {
        let layout = self.dataset.levels[key.level].layout(key);
        let a = self.dataset.source(key.level, layout.origin);
        let b = self.dataset.source(
            key.level,
            [
                layout.origin[0] + layout.cells[0],
                layout.origin[1] + layout.cells[1],
            ],
        );
        let bounds = self.dataset.tile_bounds(key);
        self.slab(
            [
                f64::from(a[0]) * self.spacing[0],
                f64::from(bounds.min) * self.height_per_count,
                f64::from(a[1]) * self.spacing[1],
            ],
            [
                f64::from(b[0]) * self.spacing[0],
                f64::from(bounds.max) * self.height_per_count,
                f64::from(b[1]) * self.spacing[1],
            ],
            limit,
        )
    }

    fn visit(&self, key: Key, limit: f64) -> Result<Option<f64>> {
        let Some((enter, exit)) = self.interval(key, limit) else {
            return Ok(None);
        };
        if key.level == 0 {
            return self.hit_tile(key, enter, exit);
        }
        let mut children: Vec<_> = self
            .dataset
            .children(key)
            .filter_map(|k| self.interval(k, limit).map(|(a, _)| (k, a)))
            .collect();
        children.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut best = limit;
        for (child, start) in children {
            if start > best {
                break;
            }
            if let Some(t) = self.visit(child, best)? {
                best = t;
            }
        }
        Ok((best.is_finite() && best <= exit)
            .then_some(best)
            .filter(|v| *v < limit))
    }

    fn hit_tile(&self, key: Key, enter: f64, exit: f64) -> Result<Option<f64>> {
        let tile = self.dataset.tile(key, 0)?;
        let origin = [
            self.origin.x / self.spacing[0],
            self.origin.z / self.spacing[1],
        ];
        let dir = [
            self.direction.x / self.spacing[0],
            self.direction.z / self.spacing[1],
        ];
        let l = tile.layout;
        let low = l.origin.map(i64::from);
        let high = [
            low[0] + i64::from(l.cells[0]),
            low[1] + i64::from(l.cells[1]),
        ];
        let mut cell = [0; 2];
        let mut advance = [0; 2];
        for i in 0..2 {
            cell[i] = ((origin[i] + dir[i] * enter).floor() as i64).clamp(low[i], high[i] - 1);
            advance[i] = if dir[i] < 0. { -1 } else { 1 };
        }
        let mut t = enter;
        while (low[0]..high[0]).contains(&cell[0]) && (low[1]..high[1]).contains(&cell[1]) {
            let next = |i: usize| {
                if dir[i].abs() < 1e-20 {
                    return f64::INFINITY;
                }
                ((cell[i] + i64::from(advance[i] > 0)) as f64 - origin[i]) / dir[i]
            };
            let (tx, tz) = (next(0), next(1));
            let end = exit.min(tx.min(tz)).max(t);
            let [x, y] = cell.map(|v| v as u32);
            let height = |p| f64::from(tile.get(p)) * self.height_per_count;
            let (a, b, c, d) = (
                height([x, y]),
                height([x + 1, y]),
                height([x, y + 1]),
                height([x + 1, y + 1]),
            );
            let u = origin[0] - x as f64;
            let v = origin[1] - y as f64;
            let mut best = f64::INFINITY;
            for (dx, dz, upper) in [(b - a, d - b, true), (d - c, c - a, false)] {
                let denominator = self.direction.y - dx * dir[0] - dz * dir[1];
                if denominator.abs() < 1e-14 {
                    continue;
                }
                let hit = (a + dx * u + dz * v - self.origin.y) / denominator;
                let difference = u + dir[0] * hit - v - dir[1] * hit;
                let epsilon = 1e-8 * end.abs().max(1.);
                if (upper && difference >= -1e-9 || !upper && difference <= 1e-9)
                    && hit >= t - epsilon
                    && hit <= end + epsilon
                    && hit >= 0.
                {
                    best = best.min(hit);
                }
            }
            if best.is_finite() {
                return Ok(Some(best));
            }
            if end >= exit {
                break;
            }
            if tx <= tz {
                cell[0] += advance[0];
            }
            if tz <= tx {
                cell[1] += advance[1];
            }
            t = end;
        }
        Ok(None)
    }
}
