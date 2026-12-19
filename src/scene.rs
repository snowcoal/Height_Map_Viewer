use crate::{dataset::Dataset, error::fault};
use anyhow::{Context, Result};
use glam::{Mat3, Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Scale {
    pub preset: String,
    pub width_m: f64,
    pub depth_m: f64,
    pub elevation_range_m: f64,
    pub elevation_offset_m: f64,
}

impl Default for Scale {
    fn default() -> Self {
        Self {
            preset: "default".into(),
            width_m: 200_000.,
            depth_m: 200_000.,
            elevation_range_m: 32_000.,
            elevation_offset_m: 0.,
        }
    }
}

impl Scale {
    pub fn editor_example() -> Self {
        Self {
            preset: "editor-example".into(),
            width_m: 100_000.,
            depth_m: 100_000.,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        if [self.width_m, self.depth_m, self.elevation_range_m]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0. || *v > 1e15)
            || !self.elevation_offset_m.is_finite()
            || self.elevation_offset_m.abs() > 1e15
        {
            return Err(fault("INVALID_SCALE", "World extents and elevation range must be positive finite meters; offset must be finite."));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Overlay {
    pub name: String,
    pub color: [f32; 3],
    pub opacity: f32,
    pub match_value: u8,
    #[serde(default)]
    pub match_at_least: bool,
    pub visible: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskRule {
    pub value: u8,
    pub at_least: bool,
}

impl MaskRule {
    pub fn matches(self, sample: u8) -> bool {
        if self.at_least {
            sample >= self.value
        } else {
            sample == self.value
        }
    }

    pub fn exact(value: u8) -> Self {
        Self {
            value,
            at_least: false,
        }
    }
}

impl Overlay {
    pub fn rule(&self) -> MaskRule {
        MaskRule {
            value: self.match_value,
            at_least: self.match_at_least,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SeaLevel {
    pub enabled: bool,
    pub elevation_m: f64,
}

impl Default for SeaLevel {
    fn default() -> Self {
        Self {
            enabled: true,
            elevation_m: 1280.,
        }
    }
}

impl SeaLevel {
    pub const MAX_ABS_ELEVATION_M: f64 = 2e15;
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Style {
    pub slope_min_deg: f32,
    pub slope_max_deg: f32,
    pub slope_colors: [[f32; 3]; 3],
    pub exaggeration: f32,
    pub thin_features: bool,
    pub overlays: Vec<Overlay>,
    #[serde(default)]
    pub sea_level: SeaLevel,
}

impl Style {
    pub fn new(names: impl Iterator<Item = (String, u8)>) -> Self {
        let colors = [[0.08, 0.36, 1.], [0.8, 0.24, 0.95], [0.1, 0.9, 0.85]];
        Self {
            slope_min_deg: 0.,
            slope_max_deg: 72.,
            slope_colors: [[0.11, 0.50, 0.21], [0.99, 0.84, 0.23], [0.88, 0.14, 0.12]],
            exaggeration: 1.,
            thin_features: false,
            sea_level: SeaLevel::default(),
            overlays: names
                .enumerate()
                .map(|(i, (name, match_value))| Overlay {
                    name,
                    color: colors[i % colors.len()],
                    opacity: 1.,
                    match_value,
                    match_at_least: false,
                    visible: true,
                })
                .collect(),
        }
    }

    fn validate(&self, dataset: &Dataset) -> Result<()> {
        let max = SeaLevel::MAX_ABS_ELEVATION_M;
        if !(-max..=max).contains(&self.sea_level.elevation_m) {
            return Err(fault(
                "INVALID_SEA_LEVEL",
                format!("Sea level must be a finite elevation between -{max} and {max} meters."),
            ));
        }
        let unit = |v: &f32| (0. ..=1.).contains(v);
        if !(0. ..90.).contains(&self.slope_min_deg)
            || !(self.slope_min_deg..=90.).contains(&self.slope_max_deg)
            || self.slope_min_deg == self.slope_max_deg
            || !(0.01..=100.).contains(&self.exaggeration)
            || !self.slope_colors.iter().flatten().all(unit)
            || !self
                .overlays
                .iter()
                .all(|l| unit(&l.opacity) && l.color.iter().all(unit))
            || !self.overlays.iter().map(|l| l.name.as_str()).eq(dataset
                .manifest
                .masks
                .iter()
                .map(|l| l.name.as_str()))
        {
            return Err(fault(
                "INVALID_SCENE",
                "Invalid style values or overlay order does not match the dataset.",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Camera {
    pub target_pixel: [u32; 2],
    // Fractional offsets keep panning smooth while retaining an integer source pixel bookmark.
    pub target_subpixel: [f64; 2],
    pub target_elevation_m: f32,
    pub distance_m: f32,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub vertical_fov_deg: f32,
}

pub struct Orbit {
    pivot: Vec3,
    local_offset: Vec3,
}

impl Camera {
    fn basis(&self) -> Mat3 {
        let forward = self.forward();
        let right = self.right();
        Mat3::from_cols(right, forward.cross(right), forward)
    }

    pub fn begin_orbit(&self, pivot: Vec3, spacing: [f64; 2], exaggeration: f32) -> Orbit {
        Orbit {
            pivot,
            local_offset: self.basis().transpose() * (self.target(spacing, exaggeration) - pivot),
        }
    }

    pub fn orbit(
        &mut self,
        anchor: Option<&Orbit>,
        delta_deg: [f32; 2],
        spacing: [f64; 2],
        exaggeration: f32,
        size: [u32; 2],
    ) {
        self.yaw_deg = (self.yaw_deg + delta_deg[0]).rem_euclid(360.);
        self.pitch_deg = (self.pitch_deg + delta_deg[1]).clamp(-90., 90.);
        if let Some(anchor) = anchor {
            let target = anchor.pivot + self.basis() * anchor.local_offset;
            self.set_target(target, spacing, exaggeration, size);
        }
    }

    pub fn fit(dataset: &Dataset, scale: &Scale) -> Result<Self> {
        let mut camera = Self {
            target_pixel: [0; 2],
            target_subpixel: [0.; 2],
            target_elevation_m: 0.,
            distance_m: 1.,
            yaw_deg: 0.,
            pitch_deg: -68.,
            vertical_fov_deg: 45.,
        };
        camera.fit_rect(
            dataset,
            scale,
            [0, 0, dataset.manifest.width, dataset.manifest.height],
            1.,
            1.,
        )?;
        Ok(camera)
    }

    pub fn fit_rect(
        &mut self,
        dataset: &Dataset,
        scale: &Scale,
        rect: [u32; 4],
        aspect: f32,
        exaggeration: f32,
    ) -> Result<()> {
        dataset.check_rect(rect)?;
        let [l, t, r, b] = rect;
        self.target_pixel = [l + (r - l - 1) / 2, t + (b - t - 1) / 2];
        self.target_subpixel = [
            f64::from((r - l - 1) % 2) * 0.5,
            f64::from((b - t - 1) % 2) * 0.5,
        ];
        let [dx, dz] = dataset.spacing(scale);
        let horizontal = ((r - l - 1) as f64 * dx).hypot((b - t - 1) as f64 * dz) as f32 * 0.5;
        let (lo, hi) = dataset.rect_bounds(rect)?;
        let height_per_count = scale.elevation_range_m as f32 / f32::from(dataset.max_raw());
        self.target_elevation_m = (f32::from(lo) + f32::from(hi)) * 0.5 * height_per_count;
        let vertical = f32::from(hi - lo) * 0.5 * height_per_count * exaggeration;
        let tan = (self.vertical_fov_deg.to_radians() * 0.5).tan() * aspect.min(1.);
        self.distance_m = (horizontal.hypot(vertical) * (1. + 1. / (tan * tan)).sqrt()).max(0.1);
        Ok(())
    }

    pub fn go_to(&mut self, dataset: &Dataset, scale: &Scale, pixel: [u32; 2]) -> Result<()> {
        self.target_elevation_m = (f64::from(dataset.raw(pixel)?) * scale.elevation_range_m
            / f64::from(dataset.max_raw())) as f32;
        self.target_pixel = pixel;
        self.target_subpixel = [0.; 2];
        Ok(())
    }

    pub fn forward(&self) -> Vec3 {
        let (yaw, pitch) = (self.yaw_deg.to_radians(), self.pitch_deg.to_radians());
        Vec3::new(
            yaw.sin() * pitch.cos(),
            pitch.sin(),
            yaw.cos() * pitch.cos(),
        )
    }

    pub fn right(&self) -> Vec3 {
        let yaw = self.yaw_deg.to_radians();
        Vec3::new(yaw.cos(), 0., -yaw.sin())
    }

    pub fn target(&self, spacing: [f64; 2], exaggeration: f32) -> Vec3 {
        Vec3::new(
            ((self.target_pixel[0] as f64 + self.target_subpixel[0]) * spacing[0]) as f32,
            self.target_elevation_m * exaggeration,
            ((self.target_pixel[1] as f64 + self.target_subpixel[1]) * spacing[1]) as f32,
        )
    }

    pub fn set_target(
        &mut self,
        point: Vec3,
        spacing: [f64; 2],
        exaggeration: f32,
        size: [u32; 2],
    ) {
        for (i, world) in [point.x, point.z].into_iter().enumerate() {
            let pixel = world as f64 / spacing[i];
            self.target_pixel[i] = (pixel.round() as u32).min(size[i] - 1);
            self.target_subpixel[i] = pixel - self.target_pixel[i] as f64;
        }
        self.target_elevation_m = point.y / exaggeration;
    }

    pub fn projection(
        &self,
        dataset: &Dataset,
        scale: &Scale,
        style: &Style,
        aspect: f32,
    ) -> (Mat4, Vec3) {
        let target = self.target(dataset.spacing(scale), style.exaggeration);
        let forward = self.forward();
        let eye = target - forward * self.distance_m;
        let up = forward.cross(self.right());
        let view = Mat4::look_to_lh(eye, forward, up);
        // Infinite reverse Z avoids distant depth loss while permitting source-pixel close-ups.
        let near = (self.distance_m * 0.0001).clamp(0.00001, 10.);
        let f = 1. / (self.vertical_fov_deg.to_radians() * 0.5).tan();
        let projection = Mat4::from_cols_array(&[
            f / aspect,
            0.,
            0.,
            0.,
            0.,
            f,
            0.,
            0.,
            0.,
            0.,
            0.,
            1.,
            0.,
            0.,
            near,
            0.,
        ]);
        (projection * view, eye)
    }

    pub fn ray(&self, ndc: [f32; 2], aspect: f32) -> Vec3 {
        let forward = self.forward();
        let right = self.right();
        let up = forward.cross(right);
        let tan = (self.vertical_fov_deg.to_radians() * 0.5).tan();
        (forward + right * ndc[0] * tan * aspect + up * ndc[1] * tan).normalize()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Scene {
    pub version: u32,
    pub dataset: PathBuf,
    pub dataset_id: String,
    pub scale: Scale,
    pub camera: Camera,
    pub style: Style,
}

impl Scene {
    pub fn new(dataset: &Dataset) -> Result<Self> {
        let (scale, style) = dataset.defaults()?;
        let camera = Camera::fit(dataset, &scale)?;
        Ok(Self {
            version: 1,
            dataset: dataset.root.clone(),
            dataset_id: dataset.manifest.id.clone(),
            scale,
            camera,
            style,
        })
    }

    pub fn read(path: &Path) -> Result<Self> {
        let mut scene: Self = serde_json::from_slice(
            &fs::read(path).with_context(|| format!("Reading scene {}", path.display()))?,
        )?;
        if scene.version != 1 {
            return Err(fault(
                "SCENE_VERSION",
                format!("Unsupported scene version {}", scene.version),
            ));
        }
        if scene.dataset.is_relative() {
            scene.dataset = path.parent().unwrap_or(Path::new(".")).join(scene.dataset);
        }
        Ok(scene)
    }

    pub fn validate(&self, dataset: &Dataset) -> Result<()> {
        if self.dataset_id != dataset.manifest.id {
            return Err(fault(
                "DATASET_MISMATCH",
                "This bookmark was saved for a different dataset.",
            ));
        }
        self.scale.validate()?;
        self.style.validate(dataset)?;
        let c = &self.camera;
        dataset.check_pixel(c.target_pixel)?;
        if !(0.00001..=1e19).contains(&c.distance_m)
            || !(-90. ..=90.).contains(&c.pitch_deg)
            || !(5. ..=120.).contains(&c.vertical_fov_deg)
            || !c.yaw_deg.is_finite()
            || !c.target_elevation_m.is_finite()
            || !c.target_subpixel.iter().all(|v| v.is_finite())
        {
            return Err(fault(
                "INVALID_CAMERA",
                "Invalid perspective camera values.",
            ));
        }
        Ok(())
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let mut portable = self.clone();
        let parent = crate::dataset::parent_dir(path);
        fs::create_dir_all(parent)?;
        let parent = parent.canonicalize()?;
        if let Ok(relative) = self.dataset.strip_prefix(&parent) {
            portable.dataset = if relative.as_os_str().is_empty() {
                PathBuf::from(".")
            } else {
                relative.to_owned()
            };
        }
        crate::dataset::write_json(path, &portable)
    }
}
