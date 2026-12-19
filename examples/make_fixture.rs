use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::PathBuf,
};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let output = PathBuf::from(args.next().unwrap_or_else(|| "local/fixture".into()));
    let dimension = |arg: Option<std::ffi::OsString>, default| -> anyhow::Result<u32> {
        let value = match arg {
            Some(arg) => arg.to_string_lossy().parse()?,
            None => default,
        };
        anyhow::ensure!(
            (2..=100_000).contains(&value),
            "Fixture axes must be in 2..=100000"
        );
        Ok(value)
    };
    let width = dimension(args.next(), 20_001)?;
    let height = dimension(args.next(), 20_003)?;
    let river = (width * 4 / 5).max(1) | 1;
    let river = river.min(width - 1);
    fs::create_dir_all(&output)?;
    for (name, bits) in [
        ("height.png", png::BitDepth::Sixteen),
        ("river.png", png::BitDepth::Eight),
    ] {
        let mut png = png::Encoder::new(
            BufWriter::new(File::create(output.join(name))?),
            width,
            height,
        );
        png.set_color(png::ColorType::Grayscale);
        png.set_depth(bits);
        png.set_compression(png::Compression::Fast);
        let mut image = png.write_header()?;
        let mut stream = image.stream_writer()?;
        let mut row = Vec::with_capacity(width as usize * 2);
        for y in 0..height {
            row.clear();
            for x in 0..width {
                if bits == png::BitDepth::Sixteen {
                    let east = x * 100 / width;
                    let south = y * 100 / height;
                    let ridge = u32::from(x == river.saturating_sub(2)) * 1200;
                    let raw = (7000
                        + x * 22000 / width
                        + y * 9000 / height
                        + east.abs_diff(south) * 80
                        + ridge) as u16;
                    row.extend_from_slice(&raw.to_be_bytes());
                } else {
                    row.push(if x == river && y > height / 5 && y < height * 4 / 5 {
                        255
                    } else {
                        0
                    });
                }
            }
            stream.write_all(&row)?;
        }
        stream.finish()?;
        image.finish()?;
    }
    println!(
        "{width}×{height}; one-pixel river at x={river}, known water at {river},{}",
        height / 2
    );
    Ok(())
}
