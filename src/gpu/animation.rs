//! Single-texture in-place GPU uploader for animated images.
//!
//! Keeps one full-resolution (or budget-clamped) linear BT.2020 `Rgba16Float`
//! texture bound as `coarse_texture` with a cached linear mip generator,
//! avoiding bind-group rebuilds and tile/resampler worker churn.

#![cfg_attr(not(test), warn(clippy::unwrap_used))]

use std::io;

use wgpu::TextureFormat;

use super::mip::{LinearMipGenerator, mip_level_count, rgba16f_texture_budget_bytes};
use super::upload::TextureUploadLayout;
use super::{WorkerContext, lock_unpoisoned};
use xl_view::decode::CANONICAL_BYTES_PER_PIXEL;
use xl_view::units::{BYTES_PER_MIB, bytes_to_mib, u64_from_usize};

/// Reusable GPU upload state for an active animation on the currently loaded image.
pub(super) struct AnimationUploadState {
    width: u32,
    height: u32,
    mip_levels: u32,
    gpu_bytes: u64,
    layout: TextureUploadLayout,
    row_bytes: u32,
    mip_generator: LinearMipGenerator,
}

impl AnimationUploadState {
    pub(super) fn new(device: &wgpu::Device, width: u32, height: u32) -> Result<Self, io::Error> {
        let layout = TextureUploadLayout::rgba16f(width, height, "animation frame upload")?;
        let row_bytes = u32::try_from(layout.source_row_range(0).len())
            .expect("the layout only accepts rows whose size fits u32");
        let mip_levels = mip_level_count(width, height);
        let gpu_bytes = rgba16f_texture_budget_bytes(width, height, mip_levels, 1);
        let mip_generator = LinearMipGenerator::new(device);
        Ok(Self {
            width,
            height,
            mip_levels,
            gpu_bytes,
            layout,
            row_bytes,
            mip_generator,
        })
    }

    /// Allocates an `Rgba16Float` texture sized for animation frames. The caller
    /// populates mip 0 via [`Self::upload_frame`] before binding it so a blank
    /// texture is never presented.
    pub(super) fn create_texture(&self, device: &wgpu::Device) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("animated premultiplied linear BT.2020 texture"),
            size: wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: self.mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
    }

    pub(super) const fn mip_levels(&self) -> u32 {
        self.mip_levels
    }

    pub(super) const fn gpu_bytes(&self) -> u64 {
        self.gpu_bytes
    }

    /// Size of a frame, which wgpu copies into a temporary buffer of its own.
    pub(super) fn staging_bytes(&self) -> usize {
        self.layout.source_row_range(self.height - 1).end
    }

    pub(super) fn validate_frame(
        &self,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<(), io::Error> {
        if width != self.width || height != self.height {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "animation frame dimensions {width}x{height} do not match GPU target {}x{}",
                    self.width, self.height
                ),
            ));
        }
        self.layout.validate_source_len(pixels.len())
    }

    /// Uploads one packed premultiplied RGBA16F animation frame in-place and
    /// regenerates the linear mip chain in one locked GPU submission.
    pub(super) fn upload_frame(
        &self,
        workers: &WorkerContext,
        texture: &wgpu::Texture,
        pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<(), io::Error> {
        self.validate_frame(pixels, width, height)?;

        let _guard = lock_unpoisoned(&workers.submission_lock);
        // `write_texture` copies the frame into its own staging memory and
        // aligns the rows there, so it needs no padded copy from us.
        workers.queue.write_texture(
            texture.as_image_copy(),
            pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.row_bytes),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.submit_mips(workers, texture);
        Ok(())
    }

    fn submit_mips(&self, workers: &WorkerContext, texture: &wgpu::Texture) {
        if self.mip_levels <= 1 {
            return;
        }
        let mut encoder = workers
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("animated linear RGBA16F mip encoder"),
            });
        self.mip_generator.generate(
            &workers.device,
            &mut encoder,
            texture,
            self.mip_levels,
            &[0],
        );
        workers.queue.submit([encoder.finish()]);
    }
}

/// Computes the largest `(width, height)` preserving `source_w x source_h`'s
/// aspect ratio that fits within `max_texture_dimension_2d`,
/// `gpu_memory_limit_bytes` (including linear mip chain overhead), and
/// `max_cpu_frame_bytes` (for one packed RGBA16F frame, e.g. `64 MiB`).
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(super) fn compute_animation_texture_dimensions(
    source_w: u32,
    source_h: u32,
    max_texture_dimension_2d: u32,
    gpu_memory_limit_bytes: u64,
    max_cpu_frame_bytes: u64,
) -> Result<(u32, u32), io::Error> {
    if source_w == 0 || source_h == 0 || max_texture_dimension_2d == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "animation dimensions must be non-zero",
        ));
    }

    let bpp = u64_from_usize(CANONICAL_BYTES_PER_PIXEL);
    let mut width = source_w;
    let mut height = source_h;
    if width > max_texture_dimension_2d || height > max_texture_dimension_2d {
        let scale = f64::from(max_texture_dimension_2d) / f64::from(width.max(height));
        width = ((f64::from(width) * scale).floor() as u32).clamp(1, max_texture_dimension_2d);
        height = ((f64::from(height) * scale).floor() as u32).clamp(1, max_texture_dimension_2d);
    }

    loop {
        let mips = mip_level_count(width, height);
        let gpu_bytes = rgba16f_texture_budget_bytes(width, height, mips, 1);
        let frame_bytes = u64::from(width)
            .saturating_mul(u64::from(height))
            .saturating_mul(bpp);
        if gpu_bytes <= gpu_memory_limit_bytes && frame_bytes <= max_cpu_frame_bytes {
            return Ok((width, height));
        }
        if width == 1 && height == 1 {
            return Err(io::Error::other(format!(
                "the {} MiB GPU / {} MiB CPU animation budget cannot hold an animated texture ({:.2} MiB GPU minimum)",
                gpu_memory_limit_bytes / BYTES_PER_MIB,
                max_cpu_frame_bytes / BYTES_PER_MIB,
                bytes_to_mib(gpu_bytes),
            )));
        }
        #[expect(clippy::cast_precision_loss)]
        let gpu_ratio = if gpu_bytes > gpu_memory_limit_bytes {
            (gpu_memory_limit_bytes as f64 / gpu_bytes as f64).sqrt()
        } else {
            1.0
        };
        #[expect(clippy::cast_precision_loss)]
        let cpu_ratio = if frame_bytes > max_cpu_frame_bytes {
            (max_cpu_frame_bytes as f64 / frame_bytes as f64).sqrt()
        } else {
            1.0
        };
        let ratio = gpu_ratio.min(cpu_ratio).min(0.95);
        let next_w = ((f64::from(width) * ratio).floor() as u32).max(1);
        let next_h = ((f64::from(height) * ratio).floor() as u32).max(1);
        if next_w == width && next_h == height {
            if width >= height && width > 1 {
                width -= 1;
            } else if height > 1 {
                height -= 1;
            }
        } else {
            width = next_w;
            height = next_h;
        }
    }
}

/// Negotiates animation upload dimensions while accounting for the currently
/// resident static `coarse_texture` that coexists during activation swap.
///
/// Reuses `current_coarse_size` in-place when doing so avoids an unnecessary
/// allocation (exact match) or preserves higher resolution than allocating a
/// second texture inside `gpu_memory_limit_bytes - current_coarse_gpu_bytes`,
/// provided `current_coarse_size` matches `source`'s aspect ratio and fits the
/// single-frame CPU cap.
pub(super) fn negotiate_animation_target_dimensions(
    source_w: u32,
    source_h: u32,
    current_coarse_size: (u32, u32),
    current_coarse_gpu_bytes: u64,
    max_texture_dimension_2d: u32,
    gpu_memory_limit_bytes: u64,
    max_cpu_frame_bytes: u64,
) -> Result<(u32, u32), io::Error> {
    let bpp = u64_from_usize(CANONICAL_BYTES_PER_PIXEL);
    let (cw, ch) = current_coarse_size;
    let current_cpu_bytes = u64::from(cw)
        .saturating_mul(u64::from(ch))
        .saturating_mul(bpp);
    let can_reuse_exact = cw == source_w
        && ch == source_h
        && cw <= max_texture_dimension_2d
        && ch <= max_texture_dimension_2d
        && current_coarse_gpu_bytes <= gpu_memory_limit_bytes
        && current_cpu_bytes <= max_cpu_frame_bytes;
    if can_reuse_exact {
        return Ok((cw, ch));
    }

    // Reserve `current_coarse_gpu_bytes` during the swap so old coarse texture
    // and newly allocated animation texture stay within `gpu_memory_limit_bytes`
    // simultaneously (tile cache & resampler are released before allocation).
    let transition_gpu_budget = gpu_memory_limit_bytes.saturating_sub(current_coarse_gpu_bytes);
    let transition_candidate = compute_animation_texture_dimensions(
        source_w,
        source_h,
        max_texture_dimension_2d,
        transition_gpu_budget,
        max_cpu_frame_bytes,
    );

    let same_aspect = cw > 0
        && ch > 0
        && source_w > 0
        && source_h > 0
        && (f64::from(cw) / f64::from(ch) - f64::from(source_w) / f64::from(source_h)).abs()
            <= 0.02;
    let can_reuse_downscaled = same_aspect
        && cw <= source_w
        && ch <= source_h
        && cw <= max_texture_dimension_2d
        && ch <= max_texture_dimension_2d
        && current_coarse_gpu_bytes <= gpu_memory_limit_bytes
        && current_cpu_bytes <= max_cpu_frame_bytes;

    match transition_candidate {
        Ok((tw, th)) => {
            if can_reuse_downscaled
                && u64::from(cw).saturating_mul(u64::from(ch))
                    >= u64::from(tw).saturating_mul(u64::from(th))
            {
                Ok((cw, ch))
            } else {
                Ok((tw, th))
            }
        }
        Err(error) => {
            if can_reuse_downscaled {
                Ok((cw, ch))
            } else {
                Err(error)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::gpu::test_utils::request_native_test_gpu;

    /// Bytes per row of a readback of a texture level at most 32 pixels wide.
    const READBACK_ROW: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;

    /// Reads one mip level back, tightly packed.
    fn read_level(workers: &WorkerContext, texture: &wgpu::Texture, level: u32) -> Vec<u8> {
        let width = (texture.width() >> level).max(1);
        let height = (texture.height() >> level).max(1);
        let buffer = workers.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("animation readback"),
            size: u64::from(READBACK_ROW * height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = workers
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                mip_level: level,
                ..texture.as_image_copy()
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(READBACK_ROW),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        workers.queue.submit([encoder.finish()]);
        buffer.map_async(wgpu::MapMode::Read, .., Result::unwrap);
        workers
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let mapped = buffer.get_mapped_range(..).unwrap();
        mapped
            .chunks_exact(usize::try_from(READBACK_ROW).unwrap())
            .flat_map(|row| &row[..usize::try_from(width).unwrap() * CANONICAL_BYTES_PER_PIXEL])
            .copied()
            .collect()
    }

    #[test]
    #[ignore = "requires a native GPU adapter for texture readback"]
    fn upload_replaces_every_row_and_mip_level_of_the_previous_frame() {
        let (device, queue) = request_native_test_gpu(
            wgpu::Features::empty(),
            "animation upload test requires a native GPU adapter",
        );
        let workers = WorkerContext {
            device,
            queue,
            work_ready: Arc::new(|| {}),
            submission_lock: Arc::new(Mutex::new(())),
        };
        // 40-byte rows, which are not a multiple of the 256 bytes GPUs copy.
        let (width, height) = (5_u32, 3_u32);
        let upload = AnimationUploadState::new(&workers.device, width, height).unwrap();
        assert_eq!(upload.staging_bytes(), 5 * 3 * 8);
        let texture = upload.create_texture(&workers.device);

        // A frame with a different value in every sample, then a flat one.
        let mut gradient = Vec::new();
        for sample in 0..width * height * 4 {
            let value = f32::from(u8::try_from(sample).unwrap()) / 64.0;
            gradient.extend(half::f16::from_f32(value).to_le_bytes());
        }
        let flat = half::f16::from_f32(0.5).to_le_bytes().repeat(5 * 3 * 4);
        for frame in [&gradient, &flat] {
            upload
                .upload_frame(&workers, &texture, frame, width, height)
                .unwrap();
            assert_eq!(&read_level(&workers, &texture, 0), frame);
        }
        for level in 1..upload.mip_levels() {
            let pixels = read_level(&workers, &texture, level);
            // The levels of a 5x3 image hold 2x1 pixels and 1x1 pixel.
            let expected = &flat[..if level == 1 { 16 } else { 8 }];
            assert_eq!(pixels, expected, "mip level {level}");
        }

        assert!(
            upload
                .upload_frame(&workers, &texture, &flat[8..], width, height)
                .is_err()
        );
    }

    #[test]
    fn animation_texture_dimensions_preserve_aspect_within_limits() {
        let cpu_cap = 64 * BYTES_PER_MIB;
        let (w, h) =
            compute_animation_texture_dimensions(1920, 1080, 8192, 512 * BYTES_PER_MIB, cpu_cap)
                .unwrap();
        assert_eq!((w, h), (1920, 1080));

        // 4K (3840x2160 = 63.28 MiB/frame) is NOT downscaled under 64 MiB CPU cap.
        let (w, h) =
            compute_animation_texture_dimensions(3840, 2160, 8192, 512 * BYTES_PER_MIB, cpu_cap)
                .unwrap();
        assert_eq!((w, h), (3840, 2160));

        // 8K (7680x4320 = 253.125 MiB/frame) downscales to fit single-frame 64 MiB CPU cap.
        let (w, h) =
            compute_animation_texture_dimensions(7680, 4320, 16_384, 512 * BYTES_PER_MIB, cpu_cap)
                .unwrap();
        assert!(w < 7680 && h < 4320);
        assert!(u64::from(w) * u64::from(h) * 8 <= cpu_cap);

        // Exceeds max_texture_dimension_2d -> scales down preserving 2:1 aspect.
        let (w, h) = compute_animation_texture_dimensions(
            16_384,
            8_192,
            4_096,
            512 * BYTES_PER_MIB,
            512 * BYTES_PER_MIB,
        )
        .unwrap();
        assert_eq!((w, h), (4_096, 2_048));

        // Exceeds GPU budget -> scales down until budget fits.
        let budget = 16 * BYTES_PER_MIB;
        let (w, h) =
            compute_animation_texture_dimensions(4096, 2048, 8192, budget, cpu_cap).unwrap();
        assert!(w < 4096 && h < 2048);
        assert!(rgba16f_texture_budget_bytes(w, h, mip_level_count(w, h), 1) <= budget);
        let aspect = f64::from(w) / f64::from(h);
        assert!((aspect - 2.0).abs() < 0.05);
    }

    #[test]
    fn animation_target_negotiation_respects_transition_gpu_budget_during_swap() {
        let cpu_cap = 64 * BYTES_PER_MIB;
        let gpu_budget = 96 * BYTES_PER_MIB;
        let static_coarse_bytes =
            rgba16f_texture_budget_bytes(2048, 1024, mip_level_count(2048, 1024), 1);

        // 4096x2048 animation with 96 MiB GPU budget and 24 MiB resident coarse texture:
        // resident coarse + new animation texture must fit inside 96 MiB simultaneously.
        let (w, h) = negotiate_animation_target_dimensions(
            4096,
            2048,
            (2048, 1024),
            static_coarse_bytes,
            8192,
            gpu_budget,
            cpu_cap,
        )
        .unwrap();
        let new_gpu_bytes = rgba16f_texture_budget_bytes(w, h, mip_level_count(w, h), 1);
        assert!(static_coarse_bytes + new_gpu_bytes <= gpu_budget);
        assert!(u64::from(w) * u64::from(h) * 8 <= cpu_cap);
        assert!(w > 2048 && h > 1024);

        // Under a tight 32 MiB budget where coarse is already 24 MiB, reuse coarse in-place.
        let tight_budget = 32 * BYTES_PER_MIB;
        let (w, h) = negotiate_animation_target_dimensions(
            4096,
            2048,
            (2048, 1024),
            static_coarse_bytes,
            8192,
            tight_budget,
            cpu_cap,
        )
        .unwrap();
        assert_eq!((w, h), (2048, 1024));
    }
}
