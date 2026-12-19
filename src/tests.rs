use crate::{
    dataset::{self, Dataset, MaskInput},
    error,
    gpu::{Budgets, Presence},
    query,
    scene::{MaskRule, Scale, Scene},
};
use anyhow::Result;
use glam::Vec3;
use serde_json::Value;
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
};

fn png(
    path: &Path,
    width: u32,
    height: u32,
    sixteen: bool,
    at: impl Fn(u32, u32) -> u16,
) -> Result<()> {
    let mut encoder = png::Encoder::new(File::create(path)?, width, height);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(if sixteen {
        png::BitDepth::Sixteen
    } else {
        png::BitDepth::Eight
    });
    let mut bytes = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let value = at(x, y).to_be_bytes();
            bytes.extend_from_slice(if sixteen { &value } else { &value[1..] });
        }
    }
    encoder.write_header()?.write_image_data(&bytes)?;
    Ok(())
}

fn inputs(
    root: &Path,
    width: u32,
    height: u32,
    heights: impl Fn(u32, u32) -> u16,
) -> Result<(PathBuf, MaskInput)> {
    let terrain = root.join("height data.png");
    let mask = root.join("mask = river.png");
    png(&terrain, width, height, true, heights)?;
    png(&mask, width, height, false, |x, y| match (x, y) {
        (1, 1) => 1,
        (2, 1) => 254,
        (255, 2) | (1, 2) => 255,
        _ => 0,
    })?;
    Ok((
        terrain,
        MaskInput {
            name: "river".into(),
            path: mask,
            match_value: 255,
            match_at_least: false,
        },
    ))
}

fn prepare(terrain: &Path, masks: &[MaskInput], output: &Path, scale: Scale) -> Result<Dataset> {
    dataset::prepare(terrain, masks, scale, output, false, &|| false, &|_| {})
}

fn as_json(value: impl serde::Serialize) -> Result<Value> {
    Ok(serde_json::to_value(value)?)
}

fn color_png<const N: usize>(
    path: &Path,
    [width, height]: [u32; 2],
    color: png::ColorType,
    at: impl Fn(u32, u32) -> [u8; N],
) -> Result<()> {
    let mut encoder = png::Encoder::new(File::create(path)?, width, height);
    encoder.set_color(color);
    let mut pixels = Vec::new();
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&at(x, y));
        }
    }
    encoder.write_header()?.write_image_data(&pixels)?;
    Ok(())
}

#[test]
fn color_masks_preserve_luma_alpha_and_visible_matches() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let terrain = tmp.path().join("height.png");
    let rgb = tmp.path().join("rgb.png");
    let rgba = tmp.path().join("rgba.png");
    let indexed = tmp.path().join("indexed.png");
    let size = [513, 3];
    png(&terrain, size[0], size[1], true, |_, _| 20)?;
    color_png(&rgb, size, png::ColorType::Rgb, |x, y| match (x, y) {
        (0, 0) => [255; 3],
        (3, 0) => [255, 0, 0],
        (4, 0) => [0, 255, 0],
        _ => [0; 3],
    })?;
    color_png(&rgba, size, png::ColorType::Rgba, |x, y| match (x, y) {
        (0, 0) | (3, 0) => [255, 255, 255, 0],
        (2, 0) => [255, 255, 255, 127],
        (4, 0) => [255; 4],
        (5, 0) => [254, 254, 254, 64],
        _ => [0, 0, 0, 255],
    })?;
    let mut png = png::Encoder::new(File::create(&indexed)?, size[0], size[1]);
    png.set_color(png::ColorType::Indexed);
    png.set_palette(vec![0, 0, 0, 255, 255, 255, 255, 255, 255]);
    png.set_trns(vec![255, 0, 64]);
    let mut indices = vec![0; (size[0] * size[1]) as usize];
    indices[0] = 1;
    indices[2] = 2;
    png.write_header()?.write_image_data(&indices)?;
    let masks =
        [("rgb", rgb), ("rgba", rgba), ("indexed", indexed)].map(|(name, path)| MaskInput {
            name: name.into(),
            path,
            match_value: 255,
            match_at_least: false,
        });
    let scale = Scale::default();
    let d = prepare(&terrain, &masks, &tmp.path().join("cache"), scale.clone())?;
    assert!(!d.manifest.masks[0].has_alpha);
    assert!(d.manifest.masks[1..].iter().all(|mask| mask.has_alpha));
    let (_, style) = d.defaults()?;
    let at = |x| query::probe(&d, &scale, &style, [x, 0]);
    let first = at(0)?;
    assert_eq!((first.masks[0].raw, first.masks[0].alpha), (255, 255));
    assert_eq!((first.masks[1].raw, first.masks[1].alpha), (255, 0));
    assert_eq!((first.masks[2].raw, first.masks[2].alpha), (255, 0));
    assert!(!first.masks[1].matches && !first.masks[2].matches);
    assert_eq!(at(3)?.masks[0].raw, 54);
    assert_eq!(at(4)?.masks[0].raw, 182);
    assert_eq!(at(2)?.masks[1].alpha, 127);
    assert_eq!(at(2)?.masks[2].alpha, 64);
    let region = as_json(query::region(
        &d,
        &scale,
        &style,
        [0, 0, 513, 3],
        None,
        None,
    )?)?;
    assert_eq!(region["masks"][1]["matching_pixels"], 2);
    assert_eq!(region["masks"][2]["matching_pixels"], 1);
    d.ensure_summary(1, MaskRule::exact(255), &|| false, &|_| {})?;
    let overview = d.summary_tile(d.root_key(), 1, MaskRule::exact(255))?;
    assert_eq!(
        [
            overview.get([0, 0]),
            overview.get([1, 0]),
            overview.get([2, 0])
        ],
        [0, 127, 255]
    );
    assert!(!at(5)?.masks[1].matches);
    let mut threshold = style.clone();
    threshold.overlays[1].match_value = 254;
    threshold.overlays[1].match_at_least = true;
    let probe = query::probe(&d, &scale, &threshold, [5, 0])?;
    assert!(probe.masks[1].matches);
    let region = as_json(query::region(
        &d,
        &scale,
        &threshold,
        [0, 0, 513, 3],
        None,
        None,
    )?)?;
    assert_eq!(region["masks"][1]["matching_pixels"], 3);
    let exact = MaskRule::exact(254);
    let minimum = threshold.overlays[1].rule();
    d.ensure_summary(1, exact, &|| false, &|_| {})?;
    d.ensure_summary(1, minimum, &|| false, &|_| {})?;
    assert_eq!(d.summary_tile(d.root_key(), 1, exact)?.get([2, 0]), 64);
    assert_eq!(d.summary_tile(d.root_key(), 1, minimum)?.get([2, 0]), 255);
    Ok(())
}

#[test]
fn upgrades_cached_stock_ramp_but_preserves_custom_ramps_and_scenes() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let (terrain, mask) = inputs(tmp.path(), 5, 4, |x, y| (x + y) as u16)?;
    let cache = tmp.path().join("cache");
    let d = prepare(&terrain, &[mask], &cache, Scale::default())?;
    let mut scene = Scene::new(&d)?;
    scene.style.slope_max_deg = 55.;
    let bookmark = tmp.path().join("legacy.json");
    scene.save(&bookmark)?;
    assert_eq!(Scene::read(&bookmark)?.style.slope_max_deg, 55.);

    let current = cache.join("current.json");
    let mut settings: Value = serde_json::from_slice(&fs::read(&current)?)?;
    settings["style"]["slope_max_deg"] = Value::from(55.);
    dataset::write_json(&current, &settings)?;
    assert_eq!(
        Dataset::open(&cache, false)?.defaults()?.1.slope_max_deg,
        72.
    );

    settings["style"]["slope_min_deg"] = Value::from(5.);
    dataset::write_json(&current, &settings)?;
    assert_eq!(
        Dataset::open(&cache, false)?.defaults()?.1.slope_max_deg,
        55.
    );
    Ok(())
}

#[test]
fn sea_level_defaults_and_scene_overrides() -> Result<()> {
    use clap::Parser;

    let tmp = tempfile::tempdir()?;
    let (terrain, _) = inputs(tmp.path(), 5, 4, |_, _| 0)?;
    let cache = tmp.path().join("cache");
    let d = prepare(&terrain, &[], &cache, Scale::default())?;
    let bookmark = tmp.path().join("scene.json");
    let scene = Scene::new(&d)?;
    assert!(scene.style.sea_level.enabled);
    assert_eq!(scene.style.sea_level.elevation_m, 1280.);

    let mut legacy = as_json(&scene)?;
    legacy["style"].as_object_mut().unwrap().remove("sea_level");
    dataset::write_json(&bookmark, &legacy)?;
    let read = Scene::read(&bookmark)?;
    assert!(read.style.sea_level.enabled);
    assert_eq!(read.style.sea_level.elevation_m, 1280.);

    let open = |flags: &[&str]| -> Result<Scene> {
        let args = [
            "hmv",
            "render",
            "--scene",
            bookmark.to_str().unwrap(),
            "--out",
            "unused.png",
        ];
        let cli = crate::Cli::try_parse_from(args.into_iter().chain(flags.iter().copied()))?;
        let Some(crate::Command::Render(render)) = cli.command else {
            unreachable!()
        };
        Ok(crate::open_scene(&render.location)?.1)
    };
    let disabled = open(&["--no-sea-level"])?;
    assert!(!disabled.style.sea_level.enabled);
    disabled.save(&bookmark)?;
    assert!(!open(&[])?.style.sea_level.enabled);
    let custom = open(&["--sea-level-m", "-12.5"])?;
    assert!(custom.style.sea_level.enabled);
    custom.save(&bookmark)?;
    assert_eq!(open(&[])?.style.sea_level.elevation_m, -12.5);
    assert_eq!(
        error::code(&open(&["--sea-level-m", "NaN"]).unwrap_err()),
        "INVALID_SEA_LEVEL"
    );
    Ok(())
}

#[test]
fn shared_edges_and_exact_mask_counts() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let (terrain, mask) = inputs(tmp.path(), 514, 259, |x, y| (255 + x + 2 * y) as u16)?;
    let scale = Scale {
        width_m: 513.,
        depth_m: 258.,
        elevation_range_m: 65_535.,
        elevation_offset_m: -50.,
        ..Default::default()
    };
    let d = prepare(
        &terrain,
        &[mask],
        &tmp.path().join("viewer cache"),
        scale.clone(),
    )?;
    let (_, style) = d.defaults()?;
    for p in [[0, 0], [1, 0], [255, 2], [256, 2], [512, 256], [513, 258]] {
        let probe = query::probe(&d, &scale, &style, p)?;
        assert_eq!(u32::from(probe.raw_height), 255 + p[0] + 2 * p[1]);
        assert_eq!(probe.elevation_m, f64::from(probe.raw_height) - 50.);
        assert!((probe.slope_deg - 5f64.sqrt().atan().to_degrees()).abs() < 1e-10);
    }
    let full = as_json(query::region(
        &d,
        &scale,
        &style,
        [0, 0, 514, 259],
        Some("river"),
        None,
    )?)?;
    assert_eq!(full["pixel_count"], 514 * 259);
    assert_eq!(full["masks"][0]["matching_pixels"], 2);
    assert_eq!(
        full["masks"][0]["representative_pixel"],
        serde_json::json!([1, 2])
    );
    for expected in [0, 1, 254, 255] {
        let sub = as_json(query::region(
            &d,
            &scale,
            &style,
            [1, 1, 3, 3],
            Some("river"),
            Some(expected),
        )?)?;
        assert_eq!(sub["masks"][0]["matching_pixels"], 1);
    }
    let key = d.root_key();
    let end = d.levels[key.level].samples().map(|n| n - 1);
    assert_eq!(d.source(key.level, end), [513, 258]);
    assert_eq!(d.tile(key, 0)?.get(end), d.raw([513, 258])?);
    d.ensure_summary(0, MaskRule::exact(255), &|| false, &|_| {})?;
    d.ensure_summary(0, MaskRule::exact(1), &|| false, &|_| {})?;
    let layer = d.summary_tile(key, 0, MaskRule::exact(255))?;
    assert_eq!(layer.get([0, 0]), 1);
    assert_eq!(layer.get([0, 1]), 0);
    assert_eq!(d.summary_tile(key, 0, MaskRule::exact(1))?.get([0, 0]), 1);
    Ok(())
}

#[test]
fn rejects_mismatched_mask_and_keeps_last_generation_after_cancel() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let (terrain, mut mask) = inputs(tmp.path(), 257, 263, |x, _| {
        [255, 256, 65_535][x as usize % 3]
    })?;
    let output = tmp.path().join("cache");
    let wrong = tmp.path().join("wrong.png");
    png(&wrong, 256, 263, false, |_, _| 0)?;
    let bad = MaskInput {
        path: wrong,
        ..mask.clone()
    };
    let e = prepare(&terrain, &[bad], &output, Scale::default())
        .err()
        .unwrap();
    assert_eq!(error::code(&e), "MASK_SIZE_MISMATCH");
    assert!(!output.exists());
    let initial = prepare(&terrain, &[mask.clone()], &output, Scale::default())?;
    for (x, expected) in [255, 256, 65_535].into_iter().enumerate() {
        assert_eq!(initial.raw([x as u32, 0])?, expected);
    }
    mask.match_value = 254;
    let reused = prepare(&terrain, &[mask.clone()], &output, Scale::default())?;
    assert_eq!(initial.manifest.id, reused.manifest.id);
    assert_eq!(reused.defaults()?.1.overlays[0].match_value, 254);
    png(&terrain, 257, 263, true, |_, _| 50)?;
    assert_eq!(
        error::code(&initial.verify_sources().unwrap_err()),
        "STALE_SOURCE"
    );
    let cancelled = std::cell::Cell::new(false);
    let result = dataset::prepare(
        &terrain,
        &[mask.clone()],
        Scale::default(),
        &output,
        true,
        &|| cancelled.get(),
        &|text| {
            if text.starts_with("Decoded") {
                cancelled.set(true);
            }
        },
    );
    assert_eq!(error::code(&result.err().unwrap()), "CANCELLED");
    assert_eq!(Dataset::open(&output, false)?.raw([0, 0])?, 255);
    let new = prepare(&terrain, &[mask], &output, Scale::default())?;
    assert_eq!(new.raw([0, 0])?, 50);
    assert_eq!(initial.raw([0, 0])?, 255);
    assert_ne!(new.manifest.id, initial.manifest.id);
    Ok(())
}

#[test]
fn orbit_keeps_off_center_pick_fixed_from_top_down() {
    let mut camera = crate::scene::Camera {
        target_pixel: [50, 60],
        target_subpixel: [0.25, 0.5],
        target_elevation_m: 15.,
        distance_m: 100.,
        yaw_deg: 359.,
        pitch_deg: -90.,
        vertical_fov_deg: 45.,
    };
    let spacing = [2., 3.];
    let pivot = Vec3::new(120., 24., 155.);
    let anchor = camera.begin_orbit(pivot, spacing, 2.);
    let view_position = |camera: &crate::scene::Camera| {
        let forward = camera.forward();
        let right = camera.right();
        let offset = pivot - camera.target(spacing, 2.) + forward * camera.distance_m;
        Vec3::new(
            offset.dot(right),
            offset.dot(forward.cross(right)),
            offset.dot(forward),
        )
    };
    let initial = view_position(&camera);
    for delta in [[0., 0.], [2., 0.], [50., 45.], [-52., -45.]] {
        camera.orbit(Some(&anchor), delta, spacing, 2., [100, 100]);
        assert!(view_position(&camera).distance(initial) < 0.0001);
    }
    assert_eq!(camera.yaw_deg, 359.);
    assert_eq!(camera.pitch_deg, -90.);
}

#[test]
fn picks_exact_terrain_and_round_trips_scene_relative_path() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("eight bit.png");
    png(&path, 9, 10, false, |x, y| (x + y * 2) as u16)?;
    let scale = Scale {
        width_m: 8.,
        depth_m: 9.,
        elevation_range_m: 255.,
        ..Default::default()
    };
    let d = prepare(&path, &[], &tmp.path().join("with space"), scale.clone())?;
    let p = query::pick(&d, &scale, 4., Vec3::new(4.25, 120., 5.25), Vec3::NEG_Y)?.unwrap();
    assert_eq!(p.pixel, [4, 5]);
    assert!((p.point.y - 59.).abs() < 1e-5);
    let mut scene = Scene::new(&d)?;
    scene.camera.go_to(&d, &scale, [4, 5])?;
    let bookmark = tmp.path().join("saved scene.json");
    scene.save(&bookmark)?;
    let written: Value = serde_json::from_slice(&fs::read(&bookmark)?)?;
    assert_eq!(written["dataset"], "with space");
    let playback = Scene::read(&bookmark)?;
    playback.validate(&d)?;
    assert_eq!(playback.dataset.canonicalize()?, d.root);
    assert_eq!(playback.camera.target_pixel, [4, 5]);
    Ok(())
}

#[test]
fn preserves_noncoincident_ridge_bounds_and_presence() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let (terrain, mask) = inputs(
        tmp.path(),
        513,
        513,
        |x, _| if x == 255 { 65_535 } else { 0 },
    )?;
    let d = prepare(
        &terrain,
        &[mask],
        &tmp.path().join("cache"),
        Scale::default(),
    )?;
    let key = d.root_key();
    assert_eq!(key.level, 1);
    assert_eq!(d.tile_bounds(key).max, 65_535);
    assert!(d.tile_bounds(key).error >= 65_535.);
    assert_eq!(d.tile(key, 0)?.get([127, 1]), 0);
    Presence::from_style(&{
        let mut style = d.defaults()?.1;
        style.thin_features = true;
        style
    })
    .ensure(&d, &|| false, &|_| {})?;
    assert_eq!(
        d.summary_tile(key, 0, MaskRule::exact(255))?.get([127, 1]),
        1
    );
    assert_eq!(d.tile(key, 1)?.get([127, 1]), 0);
    Ok(())
}

#[test]
#[ignore = "requires a DX12, Vulkan, or Metal adapter"]
fn gpu_capture_checks_orientation_slope_and_ordered_byte_matches() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let (terrain, mask) = inputs(tmp.path(), 5, 4, |x, y| (300 + x + 2 * y) as u16)?;
    png(&mask.path, 5, 4, false, |x, y| match (x, y) {
        (1, 1) => 1,
        (2, 1) => 253,
        (1, 2) => 255,
        (3, 2) => 254,
        _ => 0,
    })?;
    let upper = tmp.path().join("upper.png");
    color_png(&upper, [5, 4], png::ColorType::Rgba, |x, y| match (x, y) {
        (3, 1) => [255; 4],
        (1, 2) => [255, 255, 255, 128],
        _ => [255, 255, 255, 0],
    })?;
    let scale = Scale {
        width_m: 4.,
        depth_m: 3.,
        elevation_range_m: 65_535.,
        ..Default::default()
    };
    let d = prepare(
        &terrain,
        &[
            mask,
            MaskInput {
                name: "upper".into(),
                path: upper,
                match_value: 255,
                match_at_least: false,
            },
        ],
        &tmp.path().join("cache"),
        scale.clone(),
    )?;
    let mut scene = Scene::new(&d)?;
    scene.camera.go_to(&d, &scale, [2, 1])?;
    scene.camera.distance_m = 16.;
    scene.camera.pitch_deg = -90.;
    scene.style.slope_max_deg = 90.;
    scene.style.sea_level.enabled = false;
    scene.style.overlays[0].color = [0., 0., 1.];
    scene.style.overlays[0].match_value = 254;
    scene.style.overlays[0].match_at_least = true;
    scene.style.overlays[1].color = [1., 0., 0.];
    let size = [320, 240];
    let budgets = Budgets {
        cpu_mib: 32,
        gpu_mib: 32,
    };
    for exaggeration in [1., 4.] {
        scene.style.exaggeration = exaggeration;
        let path = tmp.path().join("capture.png");
        crate::render::capture(
            d.clone(),
            scene.clone(),
            size,
            &path,
            budgets,
            std::time::Duration::from_secs(30),
            true,
        )?;
        let mut png = png::Decoder::new(File::open(path)?).read_info()?;
        let mut bytes = vec![0; png.output_buffer_size()];
        png.next_frame(&mut bytes)?;
        let (projection, _) =
            scene
                .camera
                .projection(&d, &scale, &scene.style, size[0] as f32 / size[1] as f32);
        let sample = |p: [u32; 2]| -> Result<[u8; 3]> {
            let raw = u32::from(d.raw(p)?) as f32;
            let q = projection * glam::Vec4::new(p[0] as f32, raw * exaggeration, p[1] as f32, 1.);
            let x = ((q.x / q.w * 0.5 + 0.5) * size[0] as f32) as usize;
            let y = ((0.5 - q.y / q.w * 0.5) * size[1] as f32) as usize;
            let i = (y * size[0] as usize + x) * 4;
            Ok(bytes[i..i + 3].try_into().unwrap())
        };
        assert_eq!(sample([3, 1])?, [255, 0, 0]);
        for (actual, expected) in sample([1, 2])?.into_iter().zip([188, 0, 187]) {
            assert!(actual.abs_diff(expected) <= 2);
        }
        assert_eq!(sample([3, 2])?, [0, 0, 255]);
        let probe = query::probe(&d, &scale, &scene.style, [2, 1])?;
        let t = (probe.slope_deg as f32 / 90. * 2. - 1.).clamp(0., 1.);
        let expected = std::array::from_fn::<_, 3, _>(|i| {
            let v = scene.style.slope_colors[1][i] * (1. - t) + scene.style.slope_colors[2][i] * t;
            ((1.055 * v.powf(1. / 2.4) - 0.055) * 255.).round() as u8
        });
        for p in [[1, 1], [2, 1]] {
            for (actual, expected) in sample(p)?.into_iter().zip(expected) {
                assert!(actual.abs_diff(expected) <= 2);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a DX12, Vulkan, or Metal adapter"]
fn gpu_capture_covers_shared_edges_during_zoom() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("plane.png");
    png(&path, 1025, 513, true, |_, _| 20)?;
    let scale = Scale {
        width_m: 1024.,
        depth_m: 512.,
        elevation_range_m: 65_535.,
        ..Default::default()
    };
    let d = prepare(&path, &[], &tmp.path().join("cache"), scale.clone())?;
    let mut scene = Scene::new(&d)?;
    scene.camera.go_to(&d, &scale, [440, 280])?;
    scene.camera.pitch_deg = -35.;
    scene.style.sea_level.enabled = false;
    let size = [320, 240];
    let budgets = Budgets {
        cpu_mib: 32,
        gpu_mib: 32,
    };
    let mut mixed = false;
    for distance in [380., 390., 410.] {
        scene.camera.distance_m = distance;
        let out = tmp.path().join("seam.png");
        let capture = crate::render::capture(
            d.clone(),
            scene.clone(),
            size,
            &out,
            budgets,
            std::time::Duration::from_secs(30),
            true,
        )?;
        let stats = as_json(capture)?;
        mixed |= stats["lod"]["tiles_by_level"].as_object().unwrap().len() > 1;
        let mut reader = png::Decoder::new(File::open(out)?).read_info()?;
        let mut bytes = vec![0; reader.output_buffer_size()];
        reader.next_frame(&mut bytes)?;
        let (projection, _) =
            scene
                .camera
                .projection(&d, &scale, &scene.style, size[0] as f32 / size[1] as f32);
        let mut tested = 0;
        for y in 80..430 {
            for x in [511., 511.5, 512., 512.5, 513.] {
                let clip = projection * glam::Vec4::new(x, 20., y as f32, 1.);
                if clip.w <= 0. || clip.x.abs() > clip.w * 0.9 || clip.y.abs() > clip.w * 0.9 {
                    continue;
                }
                let x = ((clip.x / clip.w * 0.5 + 0.5) * size[0] as f32) as usize;
                let y = ((0.5 - clip.y / clip.w * 0.5) * size[1] as f32) as usize;
                let i = (y * size[0] as usize + x) * 4;
                assert!(
                    bytes[i + 1] > 170,
                    "background at terrain seam, zoom distance {distance}, screen {x},{y}"
                );
                tested += 1;
            }
        }
        assert!(tested > 100);
    }
    assert!(mixed, "test camera never reached mixed LODs");
    Ok(())
}

#[test]
#[ignore = "requires a DX12, Vulkan, or Metal adapter"]
fn gpu_capture_sea_level_depth_and_underwater_view() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("terrain.png");
    png(&path, 9, 9, true, |_, _| 50)?;
    let scale = Scale {
        width_m: 800.,
        depth_m: 800.,
        elevation_range_m: 65_535.,
        elevation_offset_m: 1200.,
        ..Default::default()
    };
    let d = prepare(&path, &[], &tmp.path().join("cache"), scale)?;
    let mut scene = Scene::new(&d)?;
    scene.camera.pitch_deg = -90.;
    scene.style.exaggeration = 2.;
    let size = [65, 65];
    let budgets = Budgets {
        cpu_mib: 32,
        gpu_mib: 32,
    };
    let out = tmp.path().join("sea.png");
    let sample = |scene: &Scene| -> Result<[u8; 3]> {
        crate::render::capture(
            d.clone(),
            scene.clone(),
            size,
            &out,
            budgets,
            std::time::Duration::from_secs(30),
            true,
        )?;
        let mut reader = png::Decoder::new(File::open(&out)?).read_info()?;
        let mut bytes = vec![0; reader.output_buffer_size()];
        reader.next_frame(&mut bytes)?;
        let center = ((size[1] / 2 * size[0] + size[0] / 2) * 4) as usize;
        Ok(bytes[center..center + 3].try_into().unwrap())
    };

    scene.camera.distance_m = 120.;
    let [_, green, blue] = sample(&scene)?;
    assert!(
        blue > green,
        "the default water should cover submerged terrain"
    );
    scene.style.sea_level.enabled = false;
    let land = sample(&scene)?;
    assert!(land[1] > land[2]);
    scene.style.sea_level.enabled = true;
    scene.style.sea_level.elevation_m = 1240.;
    assert_eq!(
        sample(&scene)?,
        land,
        "terrain above water must stay visible"
    );
    scene.style.sea_level.elevation_m = 1280.;
    scene.camera.distance_m = 40.;
    assert_eq!(
        sample(&scene)?,
        land,
        "the underwater camera must see terrain"
    );
    // Looking upward from under the surface also leaves the plane invisible.
    scene.camera.target_elevation_m = 85.;
    scene.camera.pitch_deg = 90.;
    scene.style.sea_level.enabled = false;
    let background = sample(&scene)?;
    scene.style.sea_level.enabled = true;
    assert_eq!(sample(&scene)?, background);
    Ok(())
}
