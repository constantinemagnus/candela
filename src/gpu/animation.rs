//! Single-texture in-place GPU uploader for animated images.
//!
//! Keeps one full-resolution (or budget-clamped) linear BT.2020 `Rgba16Float`
//! texture bound as `coarse_texture` with a single reusable upload staging
//! buffer and cached linear mip generator, avoiding per-frame allocations,
//! bind-group rebuilds, and tile/resampler worker churn.

use std::io;

use wgpu::TextureFormat;

use super::mip::{LinearMipGenerator, mip_level_count, rgba16f_texture_budget_bytes};
use super::upload::TextureUploadLayout;
use super::{WorkerContext, lock_unpoisoned};
use xl_view::units::{BYTES_PER_MIB, bytes_to_mib};

/// Reusable GPU upload state for an active animation on the currently loaded image.
pub(super) struct AnimationUploadState {
    width: u32,
    height: u32,
    mip_levels: u32,
    gpu_bytes: u64,
    layout: TextureUploadLayout,
    staging: Vec<u8>,
    mip_generator: LinearMipGenerator,
}

impl AnimationUploadState {
    pub(super) fn new(device: &wgpu::Device, width: u32, height: u32) -> Result<Self, io::Error> {
        let layout = TextureUploadLayout::rgba16f(width, height, "animation frame upload")?;
        let staging = layout.allocate_staging();
        let mip_levels = mip_level_count(width, height);
        let gpu_bytes = rgba16f_texture_budget_bytes(width, height, mip_levels, 1);
        let mip_generator = LinearMipGenerator::new(device);
        Ok(Self {
            width,
            height,
            mip_levels,
            gpu_bytes,
            layout,
            staging,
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

    pub(super) const fn staging_bytes(&self) -> usize {
        self.layout.staging_bytes()
    }

    /// Uploads one packed premultiplied RGBA16F animation frame in-place and
    /// regenerates the linear mip chain in one locked GPU submission.
    pub(super) fn upload_frame(
        &mut self,
        workers: &WorkerContext,
        texture: &wgpu::Texture,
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
        self.layout.validate_source_len(pixels.len())?;

        let _guard = lock_unpoisoned(&workers.submission_lock);
        for stripe in self.layout.stripes() {
            self.layout.copy_stripe(pixels, stripe, &mut self.staging);
            self.layout
                .write_stripe(&workers.queue, texture, 0, &self.staging, stripe);
        }
        self.submit_mips(workers, texture);
        Ok(())
    }

    fn submit_mips(&self, workers: &WorkerContext, texture: &wgpu::Texture) {
        if self.mip_levels <= 1 {
            return;
        }
        let mut encoder =
            workers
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
/// aspect ratio that fits within both `max_texture_dimension_2d` and
/// `gpu_memory_limit_bytes` (including linear mip chain overhead).
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(super) fn compute_animation_texture_dimensions(
    source_w: u32,
    source_h: u32,
    max_texture_dimension_2d: u32,
    gpu_memory_limit_bytes: u64,
) -> Result<(u32, u32), io::Error> {
    if source_w == 0 || source_h == 0 || max_texture_dimension_2d == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "animation dimensions must be non-zero",
        ));
    }

    let mut width = source_w;
    let mut height = source_h;
    if width > max_texture_dimension_2d || height > max_texture_dimension_2d {
        let scale = f64::from(max_texture_dimension_2d) / f64::from(width.max(height));
        width = ((f64::from(width) * scale).floor() as u32).clamp(1, max_texture_dimension_2d);
        height = ((f64::from(height) * scale).floor() as u32).clamp(1, max_texture_dimension_2d);
    }

    loop {
        let mips = mip_level_count(width, height);
        let required = rgba16f_texture_budget_bytes(width, height, mips, 1);
        if required <= gpu_memory_limit_bytes {
            return Ok((width, height));
        }
        if width == 1 && height == 1 {
            return Err(io::Error::other(format!(
                "the {} MiB GPU memory budget cannot hold an animated texture ({:.2} MiB minimum)",
                gpu_memory_limit_bytes / BYTES_PER_MIB,
                bytes_to_mib(required),
            )));
        }
        #[expect(clippy::cast_precision_loss)]
        let ratio = (gpu_memory_limit_bytes as f64 / required as f64)
            .sqrt()
            .min(0.95);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn animation_texture_dimensions_preserve_aspect_within_limits() {
        let (w, h) =
            compute_animation_texture_dimensions(1920, 1080, 8192, 512 * BYTES_PER_MIB).unwrap();
        assert_eq!((w, h), (1920, 1080));

        // Exceeds max_texture_dimension_2d -> scales down preserving 2:1 aspect.
        let (w, h) =
            compute_animation_texture_dimensions(16_384, 8_192, 4_096, 512 * BYTES_PER_MIB)
                .unwrap();
        assert_eq!((w, h), (4_096, 2_048));

        // Exceeds GPU budget -> scales down until budget fits.
        let budget = 16 * BYTES_PER_MIB;
        let (w, h) = compute_animation_texture_dimensions(4096, 2048, 8192, budget).unwrap();
        assert!(w < 4096 && h < 2048);
        assert!(rgba16f_texture_budget_bytes(w, h, mip_level_count(w, h), 1) <= budget);
        let aspect = f64::from(w) / f64::from(h);
        assert!((aspect - 2.0).abs() < 0.05);
    }
}
