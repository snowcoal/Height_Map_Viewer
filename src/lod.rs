use crate::{
    dataset::{Dataset, Key, CELLS},
    error::fault,
    scene::Scene,
};
use anyhow::Result;
use glam::{Mat4, Vec3};
use std::collections::{HashMap, HashSet};

pub struct Selection {
    pub leaves: Vec<Key>,
    pub requests: Vec<Key>,
    pub required: HashSet<Key>,
    pub detail_factor: f32,
}

pub struct Selector<'a> {
    dataset: &'a Dataset,
    matrix: Mat4,
    eye: Vec3,
    target: Vec3,
    spacing: [f32; 2],
    vertical: f32,
    focal: f32,
    max_nodes: usize,
}

impl<'a> Selector<'a> {
    pub fn new(
        dataset: &'a Dataset,
        scene: &Scene,
        projection: (Mat4, Vec3),
        height: u32,
        max_nodes: usize,
    ) -> Self {
        Self {
            dataset,
            matrix: projection.0,
            eye: projection.1,
            target: scene
                .camera
                .target(dataset.spacing(&scene.scale), scene.style.exaggeration),
            spacing: dataset.spacing(&scene.scale).map(|v| v as f32),
            vertical: scene.scale.elevation_range_m as f32 * scene.style.exaggeration
                / f32::from(dataset.max_raw()),
            focal: height as f32 * 0.5 / (scene.camera.vertical_fov_deg.to_radians() * 0.5).tan(),
            max_nodes,
        }
    }

    fn distance(&self, key: Key) -> Option<(f32, f32)> {
        let l = self.dataset.levels[key.level].layout(key);
        let a = self.dataset.source(key.level, l.origin);
        let b = self.dataset.source(
            key.level,
            [l.origin[0] + l.cells[0], l.origin[1] + l.cells[1]],
        );
        let bounds = self.dataset.tile_bounds(key);
        let lo = Vec3::new(
            a[0] as f32 * self.spacing[0],
            f32::from(bounds.min) * self.vertical,
            a[1] as f32 * self.spacing[1],
        );
        let hi = Vec3::new(
            b[0] as f32 * self.spacing[0],
            f32::from(bounds.max) * self.vertical,
            b[1] as f32 * self.spacing[1],
        );
        let mut outside = 0b111111u8;
        for i in 0..8 {
            let p = Vec3::new(
                if i & 1 == 0 { lo.x } else { hi.x },
                if i & 2 == 0 { lo.y } else { hi.y },
                if i & 4 == 0 { lo.z } else { hi.z },
            );
            let c = self.matrix * p.extend(1.);
            let plane = [
                c.x < -c.w,
                c.x > c.w,
                c.y < -c.w,
                c.y > c.w,
                c.z < 0.,
                c.z > c.w,
            ];
            let mask = plane
                .into_iter()
                .enumerate()
                .fold(0, |acc, (n, v)| acc | (u8::from(v) << n));
            outside &= mask;
        }
        (outside == 0).then(|| {
            (
                (self.eye - self.eye.clamp(lo, hi)).length().max(0.001),
                (self.target - self.target.clamp(lo, hi)).length(),
            )
        })
    }

    pub fn select(&self, interactive: bool) -> Result<Selection> {
        let mut factor = 1.;
        loop {
            if let Some(result) = self.try_select(factor) {
                return Ok(result);
            }
            if !interactive || factor >= 128. {
                return Err(fault("TILE_BUDGET", "The requested view exceeds the tile budget. Increase --gpu-budget-mib or reduce the image size."));
            }
            factor *= 2.;
        }
    }

    fn try_select(&self, factor: f32) -> Option<Selection> {
        let mut leaves = HashMap::new();
        let mut stack = vec![self.dataset.root_key()];
        let mut count = 0;
        while let Some(key) = stack.pop() {
            let Some((distance, priority)) = self.distance(key) else {
                continue;
            };
            count += 1;
            if count > self.max_nodes {
                return None;
            }
            let pp = self.focal / distance;
            let error = self.dataset.tile_bounds(key).error * self.vertical * pp;
            let texel = self.dataset.levels[key.level].step as f32
                * self.spacing[0].max(self.spacing[1])
                * pp;
            if key.level > 0 && (error > 2. * factor || texel > 2.5 * factor) {
                stack.extend(self.dataset.children(key));
            } else {
                leaves.insert(key, priority);
            }
        }
        // Bring a visible coarse neighbor within one LOD of every finer edge.
        loop {
            let mut split = HashSet::new();
            for &key in leaves.keys() {
                for p in neighbors(self.dataset, key).into_iter().flatten() {
                    if let Some(neighbor) = covering(self.dataset, &leaves, p, key.level + 2) {
                        split.insert(neighbor);
                    }
                }
            }
            if split.is_empty() {
                break;
            }
            for key in split {
                leaves.remove(&key);
                for child in self.dataset.children(key) {
                    if let Some((_, priority)) = self.distance(child) {
                        count += 1;
                        if count > self.max_nodes {
                            return None;
                        }
                        leaves.insert(child, priority);
                    }
                }
            }
        }
        let mut required = HashMap::<Key, f32>::new();
        for (&key, &distance) in &leaves {
            let mut ancestor = key;
            loop {
                required
                    .entry(ancestor)
                    .and_modify(|d| *d = d.min(distance))
                    .or_insert(distance);
                if ancestor == self.dataset.root_key() {
                    break;
                }
                ancestor = Key {
                    level: ancestor.level + 1,
                    x: ancestor.x / 2,
                    y: ancestor.y / 2,
                };
            }
        }
        if required.len() > self.max_nodes {
            return None;
        }
        let sort = |a: &(Key, f32), b: &(Key, f32)| {
            b.0.level
                .cmp(&a.0.level)
                .then(a.1.total_cmp(&b.1))
                .then((a.0.y, a.0.x).cmp(&(b.0.y, b.0.x)))
        };
        let mut ordered: Vec<_> = required.into_iter().collect();
        ordered.sort_by(sort);
        let mut leaves: Vec<_> = leaves.into_iter().collect();
        leaves.sort_by(sort);
        Some(Selection {
            leaves: leaves.into_iter().map(|(k, _)| k).collect(),
            required: ordered.iter().map(|(k, _)| *k).collect(),
            requests: ordered.into_iter().map(|(k, _)| k).collect(),
            detail_factor: factor,
        })
    }
}

fn neighbors(dataset: &Dataset, key: Key) -> [Option<[u32; 2]>; 4] {
    let l = dataset.levels[key.level].layout(key);
    let [x, y] = dataset.source(key.level, l.origin);
    let [r, b] = dataset.source(
        key.level,
        [l.origin[0] + l.cells[0], l.origin[1] + l.cells[1]],
    );
    let (mx, my) = (x + (r - x) / 2, y + (b - y) / 2);
    [
        x.checked_sub(1).map(|x| [x, my]),
        (r < dataset.manifest.width - 1).then_some([r, my]),
        y.checked_sub(1).map(|y| [mx, y]),
        (b < dataset.manifest.height - 1).then_some([mx, b]),
    ]
}

fn covering<T>(
    dataset: &Dataset,
    keys: &HashMap<Key, T>,
    p: [u32; 2],
    start: usize,
) -> Option<Key> {
    for level in start..dataset.levels.len() {
        let span = u64::from(dataset.levels[level].step) * u64::from(CELLS);
        let key = Key {
            level,
            x: (u64::from(p[0]) / span) as u32,
            y: (u64::from(p[1]) / span) as u32,
        };
        if keys.contains_key(&key) {
            return Some(key);
        }
    }
    None
}

pub fn skirts(dataset: &Dataset, draw: &HashMap<Key, ()>, key: Key) -> u32 {
    neighbors(dataset, key)
        .into_iter()
        .enumerate()
        .fold(0, |bits, (i, p)| {
            if p.and_then(|p| covering(dataset, draw, p, 0))
                .is_some_and(|neighbor| neighbor.level != key.level)
            {
                bits | 1 << i
            } else {
                bits
            }
        })
}

pub fn balance_fallback(dataset: &Dataset, draw: &mut Vec<Key>) {
    let mut keys: HashMap<_, _> = draw.iter().map(|&k| (k, ())).collect();
    loop {
        let merge: HashSet<_> = keys
            .keys()
            .filter_map(|&key| {
                let neighbor = neighbors(dataset, key)
                    .into_iter()
                    .flatten()
                    .filter_map(|p| covering(dataset, &keys, p, key.level + 2))
                    .map(|k| k.level)
                    .max()?;
                let shift = neighbor - key.level - 1;
                Some(Key {
                    level: key.level + shift,
                    x: key.x >> shift,
                    y: key.y >> shift,
                })
            })
            .collect();
        if merge.is_empty() {
            break;
        }
        keys.retain(|&key, _| {
            !(key.level + 1..dataset.levels.len()).any(|level| {
                let shift = level - key.level;
                merge.contains(&Key {
                    level,
                    x: key.x >> shift,
                    y: key.y >> shift,
                })
            })
        });
        for &key in &merge {
            if (key.level + 1..dataset.levels.len()).any(|level| {
                let shift = level - key.level;
                merge.contains(&Key {
                    level,
                    x: key.x >> shift,
                    y: key.y >> shift,
                })
            }) {
                continue;
            }
            keys.insert(key, ());
        }
    }
    draw.clear();
    draw.extend(keys.into_keys());
    draw.sort_by_key(|k| (k.level, k.y, k.x));
}
