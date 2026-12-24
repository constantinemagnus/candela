//! Times image decoding and fingerprints the decoded pixels.
//!
//! ```console
//! cargo run --release --locked --example decode_bench -- decode photo.jpg photo.avif
//! ```
//!
//! Each file runs in a child process, so its peak memory is its own. The hash
//! covers what the mode produced: equal hashes before and after a change mean
//! bit-identical output.

use std::error::Error;
use std::fmt::Display;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use xl_view::decode::{
    AnimationStream, DecodeLimits, DecodedImage, Rendition, decode_file_preview,
    decode_file_with_rendition,
};

type BenchResult<T> = Result<T, Box<dyn Error>>;

/// Matches `THUMBNAIL_DECODE_LIMIT_MIB` in `src/app/thumbnails.rs`.
const THUMBNAIL_LIMIT_MIB: u64 = 512;
/// About the largest tile of the strip in physical pixels.
const THUMBNAIL_BOUNDS: (u32, u32) = (236, 168);
const VIEWPORT: (u32, u32) = (3840, 2160);

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Mode {
    /// Open a file as the viewer does on an HDR display
    Decode,
    /// Decode a file as the thumbnail strip does, without the final shrink
    Thumbnail,
    /// Look for an animation, as the viewer does after opening a file
    Probe,
    /// Decode animation frames. Times are per frame
    Animation,
    /// Read every GPU tile of the decoded image
    Tiles,
    /// Draw a 4K view of an SVG at 2x
    SvgViewport,
}

#[derive(Parser)]
#[command(about = "Times image decoding and fingerprints the decoded pixels")]
struct Arguments {
    mode: Mode,
    #[arg(required = true)]
    files: Vec<PathBuf>,
    /// Timed runs per file, after one untimed run
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u32).range(1..))]
    runs: u32,
    /// Most animation frames to decode per run
    #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u32).range(1..))]
    frames: u32,
    /// Memory limit in MiB, except for thumbnails, which use the strip's
    #[arg(long, default_value_t = 8192)]
    limit_mib: u64,
    /// Measure the only file in this process
    #[arg(long, hide = true)]
    child: bool,
}

fn main() -> BenchResult<()> {
    let arguments = Arguments::parse();
    if arguments.child {
        for file in &arguments.files {
            let line = measure(&arguments, file).unwrap_or_else(|error| format!("error: {error}"));
            println!("{line}");
        }
        return Ok(());
    }

    println!("file\tmin_ms\tmedian_ms\tpeak_mib\tdimensions\thash");
    let executable = std::env::current_exe()?;
    let mode = arguments
        .mode
        .to_possible_value()
        .ok_or("the mode has no name")?;
    for file in &arguments.files {
        let output = Command::new(&executable)
            .arg("--child")
            .args(["--runs", &arguments.runs.to_string()])
            .args(["--frames", &arguments.frames.to_string()])
            .args(["--limit-mib", &arguments.limit_mib.to_string()])
            .args([mode.get_name(), "--"])
            .arg(file)
            .output()?;
        let name = file.file_name().unwrap_or(file.as_os_str());
        let line = String::from_utf8_lossy(&output.stdout);
        if output.status.success() {
            println!("{}\t{}", name.display(), line.trim_end());
        } else {
            println!("{}\tfailed: {}", name.display(), output.status);
        }
    }
    Ok(())
}

/// One run: how long it took and what it produced.
struct Run {
    time: Duration,
    /// Peak memory before the output was hashed.
    peak_mib: Option<u64>,
    dimensions: (u32, u32),
    /// Only of runs that hash their output.
    hash: Option<u64>,
}

fn measure(arguments: &Arguments, file: &Path) -> BenchResult<String> {
    // The first run warms the page cache. Only its peak counts, because later
    // runs start with whatever the allocator kept.
    let first = run(arguments, file, true)?;
    let mut times = Vec::new();
    for index in 1..=arguments.runs {
        // Hashing can take longer than decoding, so only the last run repeats it.
        let next = run(arguments, file, index == arguments.runs)?;
        if next.hash.is_some() && next.hash != first.hash {
            return Err("the output differs between runs".into());
        }
        times.push(next.time);
    }
    times.sort_unstable();
    let milliseconds = |time: Duration| format!("{:.2}", time.as_secs_f64() * 1_000.0);
    Ok(format!(
        "{}\t{}\t{}\t{}x{}\t{:016x}",
        milliseconds(times[0]),
        milliseconds(times[times.len() / 2]),
        first
            .peak_mib
            .map_or_else(|| "-".to_owned(), |mib| mib.to_string()),
        first.dimensions.0,
        first.dimensions.1,
        first.hash.unwrap_or_default(),
    ))
}

fn run(arguments: &Arguments, file: &Path, hashed: bool) -> BenchResult<Run> {
    let limits = DecodeLimits::from_memory_ceiling_mib(arguments.limit_mib);
    let mut hash = hashed.then(Hash::new);
    let (time, peak_mib, dimensions) = match arguments.mode {
        Mode::Decode => {
            let start = Instant::now();
            let image = decode_file_with_rendition(file, limits, Rendition::Hdr)?;
            let time = start.elapsed();
            let peak = peak_mib();
            if let Some(hash) = &mut hash {
                hash.image(&image)?;
            }
            (time, peak, (image.width, image.height))
        }
        Mode::Thumbnail => {
            let limits = DecodeLimits::from_memory_ceiling_mib(THUMBNAIL_LIMIT_MIB);
            let start = Instant::now();
            let preview = decode_file_preview(file, limits, THUMBNAIL_BOUNDS)?;
            let time = start.elapsed();
            let peak = peak_mib();
            if let Some(hash) = &mut hash {
                for value in preview.pixels.as_flattened() {
                    hash.word(value.to_bits());
                }
                hash.text(format_args!("{:?}", preview.source_peak));
            }
            (time, peak, (preview.width, preview.height))
        }
        Mode::Probe => {
            let start = Instant::now();
            let stream = AnimationStream::open_file(file, limits)?;
            let time = start.elapsed();
            let dimensions = stream.map_or((0, 0), |stream| {
                let info = stream.info();
                (info.source_width, info.source_height)
            });
            (time, peak_mib(), dimensions)
        }
        Mode::Animation => run_animation(arguments.frames, file, limits, hash.as_mut())?,
        Mode::Tiles => {
            let image = decode_file_with_rendition(file, limits, Rendition::Hdr)?;
            let store = &image.store;
            let mut time = Duration::ZERO;
            for y in 0..store.tile_rows() {
                for x in 0..store.tile_columns() {
                    let start = Instant::now();
                    let pixels = black_box(store.read_tile_rgba16f(x, y)?);
                    time += start.elapsed();
                    if let Some(hash) = &mut hash {
                        hash.bytes(&pixels);
                    }
                }
            }
            (time, peak_mib(), store.dimensions())
        }
        Mode::SvgViewport => {
            let image = decode_file_with_rendition(file, limits, Rendition::Hdr)?;
            let svg = image.svg.as_ref().ok_or("not an SVG")?;
            let center = (f64::from(image.width) / 2.0, f64::from(image.height) / 2.0);
            let mut output = Vec::new();
            let start = Instant::now();
            svg.render_viewport_rgba16f(VIEWPORT, center, 2.0, &mut output, || false)
                .map_err(|error| format!("{error:?}"))?;
            let time = start.elapsed();
            let peak = peak_mib();
            if let Some(hash) = &mut hash {
                hash.bytes(&output);
            }
            (time, peak, VIEWPORT)
        }
    };
    Ok(Run {
        time,
        peak_mib,
        dimensions,
        hash: hash.map(|hash| hash.0),
    })
}

fn run_animation(
    maximum_frames: u32,
    file: &Path,
    limits: DecodeLimits,
    mut hash: Option<&mut Hash>,
) -> BenchResult<(Duration, Option<u64>, (u32, u32))> {
    let mut stream = AnimationStream::open_file(file, limits)?.ok_or("not an animation")?;
    let mut time = Duration::ZERO;
    let mut frames = 0;
    while frames < maximum_frames {
        let start = Instant::now();
        let Some(frame) = stream.next_frame()? else {
            break;
        };
        time += start.elapsed();
        frames += 1;
        if let Some(hash) = &mut hash {
            hash.word(frame.source_peak_nits.to_bits());
            hash.bytes(&frame.pixels);
        }
    }
    if frames == 0 {
        return Err("the animation has no frames".into());
    }
    let info = stream.info();
    Ok((
        time / frames,
        peak_mib(),
        (info.source_width, info.source_height),
    ))
}

/// FNV-1a over 32-bit words, which stays the same across Rust releases.
struct Hash(u64);

impl Hash {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn word(&mut self, word: u32) {
        self.0 = (self.0 ^ u64::from(word)).wrapping_mul(0x0100_0000_01b3);
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for &chunk in bytes.as_chunks::<4>().0 {
            self.word(u32::from_le_bytes(chunk));
        }
    }

    fn text(&mut self, value: impl Display) {
        for byte in value.to_string().bytes() {
            self.word(u32::from(byte));
        }
    }

    /// Covers all that `DecodedImage` holds: pixels, preview, histogram, peak
    /// and metadata.
    fn image(&mut self, image: &Arc<DecodedImage>) -> BenchResult<()> {
        let (width, height) = image.store.dimensions();
        let mut row = vec![0.0; usize::try_from(width)? * 4];
        for y in 0..height {
            image
                .store
                .read_canonical_row_range_rgba_f32(y, 0, &mut row)?;
            for value in &row {
                self.word(value.to_bits());
            }
        }
        for value in image.store.coarse_pixels() {
            self.word(value.to_bits());
        }
        self.text(format_args!(
            "{:?} {:?} {:?} {:?} {:?} {:?}",
            image.histogram,
            image.source_peak,
            image.source_dynamic_range,
            image.hdr_source,
            image.gain_map,
            image.metadata,
        ));
        Ok(())
    }
}

/// The most memory this process has had resident, where Linux reports it.
fn peak_mib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?;
    let kibibytes: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    Some(kibibytes / 1024)
}
