//! Separable Lanczos2 convolution for the viewport resampler.
//!
//! Source rows are read once, in increasing order, and filtered horizontally.
//! Each filtered row is added to every target row whose vertical support
//! contains it, so no complete horizontally filtered image is ever stored.
//!
//! Vertical supports are monotone: as the target row increases, neither the
//! first source row nor the exclusive end source row decreases. Target rows
//! therefore become active in order, when the scan reaches their first source
//! row, and complete in the same order, once the scan reaches the last row
//! before their `end_source_y`. The active rows form a queue: rows join at the
//! back, completed rows leave from the front and are encoded into the output,
//! and their sample buffers are reused for later rows.

use std::collections::VecDeque;
use std::io;

use half::prelude::{HalfBitsSliceExt, HalfFloatSliceExt};
use rayon::prelude::*;
use xl_view::decode::{
    CANONICAL_BYTES_PER_PIXEL, DecodedTileStore, HALF_CONVERSION_CHUNK_SAMPLES, MAX_FINITE_F16,
};
use xl_view::units::{mib_to_usize_bytes, usize_from_u32};

use super::ViewportRequest;

// Small batches expose row-independent work without delaying cancellation.
// The byte cap prevents unusually wide images from multiplying scratch use.
const RESAMPLING_ROWS_PER_WORKER: usize = 2;
const MAX_RESAMPLING_ROW_BATCH_BYTES: usize = mib_to_usize_bytes(32);
const MAX_COEFFICIENT_BYTES: usize = mib_to_usize_bytes(64);
const SERIAL_CLEAR_BYTES: usize = mib_to_usize_bytes(1);

#[derive(Debug)]
pub(super) enum ResampleError {
    Canceled,
    SoftFallback(String),
    Failed(io::Error),
}

impl From<io::Error> for ResampleError {
    fn from(error: io::Error) -> Self {
        Self::Failed(error)
    }
}

#[derive(Clone, Copy, Debug)]
struct AxisBound {
    start: u32,
    length: u32,
    weights_start: usize,
}

#[derive(Default)]
struct AxisContributions {
    bounds: Vec<AxisBound>,
    weights: Vec<f32>,
}

impl AxisContributions {
    fn clear(&mut self) {
        self.bounds.clear();
        self.weights.clear();
    }

    fn allocated_bytes(&self) -> usize {
        allocation_bytes::<AxisBound>(self.bounds.capacity())
            .saturating_add(allocation_bytes::<f32>(self.weights.capacity()))
    }
}

#[inline]
fn axis_inputs_are_invalid(
    source_size: u32,
    target_size: u32,
    view_center: f64,
    view_scale: f64,
) -> bool {
    source_size == 0
        || target_size == 0
        || !view_center.is_finite()
        || !view_scale.is_finite()
        || view_scale <= 0.0
}

#[inline]
fn validate_weight_sum(sum: f64) -> Result<(), ResampleError> {
    if !sum.is_finite() || sum == 0.0 {
        return Err(io::Error::other("Lanczos2 produced invalid coefficient weights").into());
    }
    Ok(())
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Dimensions bound the non-negative pixel indices. Weights intentionally use f32 storage.
fn build_axis_contributions(
    source_size: u32,
    target_size: u32,
    view_center: f64,
    view_scale: f64,
    contributions: &mut AxisContributions,
    is_canceled: &(impl Fn() -> bool + Sync),
) -> Result<(), ResampleError> {
    // Scratch is job-scoped and each axis is built once per job.
    debug_assert!(contributions.bounds.is_empty() && contributions.weights.is_empty());
    if axis_inputs_are_invalid(source_size, target_size, view_center, view_scale) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "resampling view must have finite coordinates and nonzero dimensions",
        )
        .into());
    }
    let source_per_target = 1.0 / view_scale;
    let filter_scale = source_per_target.max(1.0);
    let radius = 2.0 * filter_scale;
    let maximum_window = (radius.ceil() as usize)
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| io::Error::other("Lanczos2 coefficient window overflowed"))?;
    let maximum_weights = usize_from_u32(target_size)
        .checked_mul(maximum_window)
        .ok_or_else(|| io::Error::other("Lanczos2 coefficient count overflowed"))?;
    let coefficient_bytes = maximum_weights
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| io::Error::other("Lanczos2 coefficient size overflowed"))?;
    if coefficient_bytes > MAX_COEFFICIENT_BYTES {
        return Err(io::Error::other(format!(
            "Lanczos2 coefficient table needs {coefficient_bytes} bytes. The limit is {MAX_COEFFICIENT_BYTES}"
        ))
        .into());
    }

    release_oversized(&mut contributions.bounds, usize_from_u32(target_size));
    release_oversized(&mut contributions.weights, maximum_weights);
    contributions
        .bounds
        .try_reserve_exact(usize_from_u32(target_size))
        .map_err(|error| {
            io::Error::other(format!("failed to allocate Lanczos2 bounds: {error}"))
        })?;
    contributions
        .weights
        .try_reserve_exact(maximum_weights)
        .map_err(|error| {
            io::Error::other(format!("failed to allocate Lanczos2 weights: {error}"))
        })?;

    for target in 0..target_size {
        if target % 32 == 0 && is_canceled() {
            return Err(ResampleError::Canceled);
        }
        let source_center = view_center
            + (f64::from(target) + 0.5 - f64::from(target_size) * 0.5) * source_per_target;
        // Half-open, like the presentation shader: a center exactly on the
        // far edge is outside the image.
        if source_center < 0.0 || source_center >= f64::from(source_size) {
            contributions.bounds.push(AxisBound {
                start: 0,
                length: 0,
                weights_start: contributions.weights.len(),
            });
            continue;
        }
        let first = (source_center - radius).floor().max(0.0) as u32;
        let end = (source_center + radius).ceil().min(f64::from(source_size)) as u32;
        let weights_start = contributions.weights.len();
        let mut sum = 0.0_f64;
        for source in first..end {
            let distance = (f64::from(source) + 0.5 - source_center) / filter_scale;
            let weight = lanczos2(distance);
            contributions.weights.push(weight as f32);
            sum += weight;
        }
        validate_weight_sum(sum)?;
        for weight in &mut contributions.weights[weights_start..] {
            *weight = (f64::from(*weight) / sum) as f32;
        }
        contributions.bounds.push(AxisBound {
            start: first,
            length: end - first,
            weights_start,
        });
    }
    Ok(())
}

fn active_target_range(contributions: &AxisContributions) -> (usize, usize) {
    let Some(first) = contributions
        .bounds
        .iter()
        .position(|bound| bound.length != 0)
    else {
        return (0, 0);
    };
    let last = contributions
        .bounds
        .iter()
        .rposition(|bound| bound.length != 0)
        .expect("first non-empty bound exists");
    let end = last + 1;
    // INVARIANT: `source_center` is strictly increasing in target coordinate,
    // so non-empty bounds form one contiguous interval.
    debug_assert!(
        contributions.bounds[first..end]
            .iter()
            .all(|bound| bound.length != 0)
    );
    (first, end)
}

fn contribution_source_range(contributions: &AxisContributions) -> Option<(u32, u32)> {
    contributions
        .bounds
        .iter()
        .filter(|bound| bound.length != 0)
        .fold(None, |range, bound| {
            let end = bound.start + bound.length;
            Some(range.map_or((bound.start, end), |(start, previous_end)| {
                (start.min(bound.start), previous_end.max(end))
            }))
        })
}

fn lanczos2(value: f64) -> f64 {
    let value = value.abs();
    if value >= 2.0 {
        return 0.0;
    }
    if value < f64::EPSILON {
        return 1.0;
    }
    let pi_value = std::f64::consts::PI * value;
    (pi_value.sin() / pi_value) * ((pi_value * 0.5).sin() / (pi_value * 0.5))
}

type RgbaF32 = [f32; 4];

struct ActiveOutputRow {
    target_y: u32,
    /// Exclusive end of the source rows that contribute to `target_y`.
    end_source_y: u32,
    samples: Vec<RgbaF32>,
}

#[derive(Default)]
pub(super) struct ResamplingScratch {
    source_rows: Vec<RgbaF32>,
    horizontal_rows: Vec<RgbaF32>,
    pub(super) output: Vec<u8>,
    pub(super) upload_staging: Vec<u8>,
    active_rows: VecDeque<ActiveOutputRow>,
    free_row_buffers: Vec<Vec<RgbaF32>>,
    horizontal: AxisContributions,
    vertical: AxisContributions,
}

impl ResamplingScratch {
    pub(super) fn reset_for_job(&mut self) {
        self.horizontal.clear();
        self.vertical.clear();
        for row in self.active_rows.drain(..) {
            self.free_row_buffers.push(row.samples);
        }
    }

    /// Drops everything except `output`. An SVG render counts only its output
    /// against `DecodeLimits`, so nothing else may stay allocated next to it.
    pub(super) fn retain_only_output(&mut self) {
        *self = Self {
            output: std::mem::take(&mut self.output),
            ..Self::default()
        };
    }

    /// Resizes both row batches. Buffers kept from an earlier job count toward
    /// `MAX_RESAMPLING_ROW_BATCH_BYTES`, so they go if they don't fit into it.
    fn prepare_row_batches(
        &mut self,
        source_pixels: usize,
        horizontal_pixels: usize,
    ) -> Result<(), ResampleError> {
        let kept_pixels = self
            .source_rows
            .capacity()
            .max(source_pixels)
            .saturating_add(self.horizontal_rows.capacity().max(horizontal_pixels));
        if allocation_bytes::<RgbaF32>(kept_pixels) > MAX_RESAMPLING_ROW_BATCH_BYTES {
            self.source_rows = Vec::new();
            self.horizontal_rows = Vec::new();
        }
        prepare_buffer(&mut self.source_rows, source_pixels, "source row batch")?;
        prepare_buffer(
            &mut self.horizontal_rows,
            horizontal_pixels,
            "horizontal row batch",
        )?;
        Ok(())
    }

    pub(super) fn allocated_bytes(&self) -> usize {
        let direct_buffers = allocation_bytes::<RgbaF32>(self.source_rows.capacity())
            .saturating_add(allocation_bytes::<RgbaF32>(self.horizontal_rows.capacity()))
            .saturating_add(allocation_bytes::<u8>(self.output.capacity()))
            .saturating_add(allocation_bytes::<u8>(self.upload_staging.capacity()))
            .saturating_add(self.horizontal.allocated_bytes())
            .saturating_add(self.vertical.allocated_bytes())
            .saturating_add(allocation_bytes::<ActiveOutputRow>(
                self.active_rows.capacity(),
            ))
            .saturating_add(allocation_bytes::<Vec<RgbaF32>>(
                self.free_row_buffers.capacity(),
            ));
        self.active_rows
            .iter()
            .map(|row| allocation_bytes::<RgbaF32>(row.samples.capacity()))
            .chain(
                self.free_row_buffers
                    .iter()
                    .map(|row| allocation_bytes::<RgbaF32>(row.capacity())),
            )
            .fold(direct_buffers, usize::saturating_add)
    }
}

fn allocation_bytes<T>(capacity: usize) -> usize {
    capacity.saturating_mul(std::mem::size_of::<T>())
}

/// Whether a kept buffer is small enough to reuse for `length` elements. The
/// slack avoids a new allocation at every step of a resize.
fn is_reusable(capacity: usize, length: usize) -> bool {
    capacity <= length.saturating_mul(2).max(256)
}

/// INVARIANT: scratch kept between jobs never holds more than twice what the
/// current job needs (`kept_scratch_shrinks_with_the_job`).
fn release_oversized<T>(values: &mut Vec<T>, length: usize) {
    if !is_reusable(values.capacity(), length) {
        *values = Vec::new();
    }
}

fn resampling_row_batch_capacity(
    source_row_pixels: usize,
    target_row_pixels: usize,
    source_row_count: usize,
) -> usize {
    let combined_row_bytes = source_row_pixels
        .saturating_add(target_row_pixels)
        .saturating_mul(std::mem::size_of::<RgbaF32>())
        .max(1);
    let memory_limited_batch_size = (MAX_RESAMPLING_ROW_BATCH_BYTES / combined_row_bytes).max(1);
    let scheduling_batch_size = rayon::current_num_threads()
        .saturating_mul(RESAMPLING_ROWS_PER_WORKER)
        .max(1);
    source_row_count
        .min(scheduling_batch_size)
        .min(memory_limited_batch_size)
}

fn take_row_buffer(
    free_row_buffers: &mut Vec<Vec<RgbaF32>>,
    width: usize,
) -> Result<Vec<RgbaF32>, ResampleError> {
    while let Some(mut samples) = free_row_buffers.pop() {
        if samples.capacity() >= width && is_reusable(samples.capacity(), width) {
            samples.clear();
            samples.resize(width, RgbaF32::default());
            return Ok(samples);
        }
    }
    allocate_zeroed(width, "active output row")
}

#[derive(Clone, Copy)]
struct VerticalBatchView<'a> {
    vertical: &'a AxisContributions,
    horizontal_batch: &'a [RgbaF32],
    active_cols: (usize, usize),
    batch_start_y: u32,
    output_row_bytes: usize,
    output_had_existing: bool,
}

impl VerticalBatchView<'_> {
    #[inline]
    fn active_width(self) -> usize {
        self.active_cols.1 - self.active_cols.0
    }

    #[inline]
    fn accumulate_span(
        self,
        samples: &mut [RgbaF32],
        bound: AxisBound,
        source_rows: std::ops::Range<u32>,
    ) {
        // INVARIANT: accumulate `source_y` strictly ascending so each pixel's
        // floating-point addition order is bit-identical to the scalar scan.
        let active_width = self.active_width();
        let dst_floats = samples.as_flattened_mut();
        for source_y in source_rows {
            debug_assert!(bound.start <= source_y && source_y < bound.start + bound.length);
            let offset = usize_from_u32(source_y - bound.start);
            let weight = self.vertical.weights[bound.weights_start + offset];
            let batch_row = usize_from_u32(source_y - self.batch_start_y);
            let src_row = &self.horizontal_batch[batch_row * active_width..][..active_width];
            for (dst, &src) in dst_floats.iter_mut().zip(src_row.as_flattened()) {
                *dst += src * weight;
            }
        }
    }
}

fn finish_completed_active_rows(
    batch: VerticalBatchView<'_>,
    completed_active: &mut [ActiveOutputRow],
    output_before_self: &mut [u8],
    is_canceled: &(impl Fn() -> bool + Sync),
) -> Result<(), ResampleError> {
    let Some(first) = completed_active.first() else {
        return Ok(());
    };
    let first_y = usize_from_u32(first.target_y);
    let comp_output = &mut output_before_self[first_y * batch.output_row_bytes
        ..(first_y + completed_active.len()) * batch.output_row_bytes];
    completed_active
        .par_iter_mut()
        .zip(comp_output.par_chunks_exact_mut(batch.output_row_bytes))
        .enumerate()
        .try_for_each(|(idx, (row, dst_row))| -> Result<(), ResampleError> {
            if is_canceled() {
                return Err(ResampleError::Canceled);
            }
            debug_assert_eq!(usize_from_u32(row.target_y), first_y + idx);
            let bound = batch.vertical.bounds[usize_from_u32(row.target_y)];
            batch.accumulate_span(
                &mut row.samples,
                bound,
                batch.batch_start_y..row.end_source_y,
            );
            encode_resampled_row_span(
                &mut row.samples,
                dst_row,
                batch.active_cols,
                batch.output_had_existing,
            );
            Ok(())
        })
}

fn finish_self_contained_rows(
    batch: VerticalBatchView<'_>,
    self_contained_start: u32,
    self_contained_count: usize,
    worker_bufs: &mut [Vec<RgbaF32>],
    output_self_slice: &mut [u8],
    is_canceled: &(impl Fn() -> bool + Sync),
) -> Result<(), ResampleError> {
    if self_contained_count == 0 {
        return Ok(());
    }
    let chunk_rows = self_contained_count.div_ceil(worker_bufs.len());
    worker_bufs
        .par_iter_mut()
        .zip(output_self_slice.par_chunks_mut(chunk_rows * batch.output_row_bytes))
        .enumerate()
        .try_for_each(
            |(chunk_idx, (worker_buf, output_chunk))| -> Result<(), ResampleError> {
                let base_y = self_contained_start
                    + u32::try_from(chunk_idx * chunk_rows).expect("target row index fits u32");
                for (local_y, dst_row) in output_chunk
                    .chunks_exact_mut(batch.output_row_bytes)
                    .enumerate()
                {
                    if is_canceled() {
                        return Err(ResampleError::Canceled);
                    }
                    let target_y =
                        base_y + u32::try_from(local_y).expect("target row index fits u32");
                    let bound = batch.vertical.bounds[usize_from_u32(target_y)];
                    worker_buf.fill(RgbaF32::default());
                    batch.accumulate_span(
                        worker_buf,
                        bound,
                        bound.start..bound.start + bound.length,
                    );
                    encode_resampled_row_span(
                        worker_buf,
                        dst_row,
                        batch.active_cols,
                        batch.output_had_existing,
                    );
                }
                Ok(())
            },
        )
}

/// Partitions active and upcoming target rows for `[batch_start_y..batch_end_y)`:
/// pops rows completing in this batch into `completed_active`, activates newly
/// started rows that continue past `batch_end_y`, and returns the contiguous
/// range of rows that both start and finish within this batch.
fn partition_vertical_batch_rows(
    scratch: &mut ResamplingScratch,
    batch_start_y: u32,
    batch_end_y: u32,
    target_height: u32,
    active_width: usize,
    next_target_y: &mut u32,
    completed_active: &mut Vec<ActiveOutputRow>,
) -> Result<std::ops::Range<u32>, ResampleError> {
    completed_active.clear();
    while scratch
        .active_rows
        .front()
        .is_some_and(|row| row.end_source_y <= batch_end_y)
    {
        completed_active.push(
            scratch
                .active_rows
                .pop_front()
                .expect("the front row was checked before removal"),
        );
    }

    skip_empty_output_rows(&scratch.vertical, target_height, next_target_y);
    let self_contained_start = *next_target_y;
    while *next_target_y < target_height {
        let bound = scratch.vertical.bounds[usize_from_u32(*next_target_y)];
        if bound.length == 0 || bound.start + bound.length > batch_end_y {
            break;
        }
        debug_assert!(bound.start >= batch_start_y);
        *next_target_y += 1;
    }
    let self_contained_end = *next_target_y;

    while *next_target_y < target_height {
        let bound = scratch.vertical.bounds[usize_from_u32(*next_target_y)];
        if bound.length == 0 || bound.start >= batch_end_y {
            break;
        }
        debug_assert!(bound.start >= batch_start_y && bound.start + bound.length > batch_end_y);
        let samples = take_row_buffer(&mut scratch.free_row_buffers, active_width)?;
        scratch.active_rows.push_back(ActiveOutputRow {
            target_y: *next_target_y,
            end_source_y: bound.start + bound.length,
            samples,
        });
        *next_target_y += 1;
    }
    Ok(self_contained_start..self_contained_end)
}

#[expect(clippy::too_many_arguments)]
fn process_vertical_batch(
    scratch: &mut ResamplingScratch,
    horizontal_batch_len: usize,
    batch_start_y: u32,
    batch_end_y: u32,
    target_height: u32,
    output_row_bytes: usize,
    active_cols: (usize, usize),
    output_had_existing: bool,
    next_target_y: &mut u32,
    completed_active: &mut Vec<ActiveOutputRow>,
    worker_bufs: &mut Vec<Vec<RgbaF32>>,
    is_canceled: &(impl Fn() -> bool + Sync),
) -> Result<(), ResampleError> {
    let active_width = active_cols.1 - active_cols.0;
    let self_contained = partition_vertical_batch_rows(
        scratch,
        batch_start_y,
        batch_end_y,
        target_height,
        active_width,
        next_target_y,
        completed_active,
    )?;
    let self_contained_count = usize_from_u32(self_contained.end - self_contained.start);
    let self_worker_count = self_contained_count.min(rayon::current_num_threads().max(1));
    worker_bufs.clear();
    for _ in 0..self_worker_count {
        worker_bufs.push(take_row_buffer(
            &mut scratch.free_row_buffers,
            active_width,
        )?);
    }

    let batch = VerticalBatchView {
        vertical: &scratch.vertical,
        horizontal_batch: &scratch.horizontal_rows[..horizontal_batch_len],
        active_cols,
        batch_start_y,
        output_row_bytes,
        output_had_existing,
    };
    let continuing_active = scratch.active_rows.make_contiguous();
    let (output_before_self, output_from_self) = scratch
        .output
        .split_at_mut(usize_from_u32(self_contained.start) * output_row_bytes);
    let output_self_slice = &mut output_from_self[..self_contained_count * output_row_bytes];

    let ((comp_res, cont_res), self_res) = rayon::join(
        || {
            rayon::join(
                || {
                    finish_completed_active_rows(
                        batch,
                        completed_active,
                        output_before_self,
                        is_canceled,
                    )
                },
                || {
                    continuing_active.par_iter_mut().try_for_each(
                        |row| -> Result<(), ResampleError> {
                            if is_canceled() {
                                return Err(ResampleError::Canceled);
                            }
                            let bound = batch.vertical.bounds[usize_from_u32(row.target_y)];
                            batch.accumulate_span(
                                &mut row.samples,
                                bound,
                                batch_start_y.max(bound.start)..batch_end_y,
                            );
                            Ok(())
                        },
                    )
                },
            )
        },
        || {
            finish_self_contained_rows(
                batch,
                self_contained.start,
                self_contained_count,
                worker_bufs,
                output_self_slice,
                is_canceled,
            )
        },
    );

    for row in completed_active.drain(..) {
        scratch.free_row_buffers.push(row.samples);
    }
    scratch.free_row_buffers.append(worker_bufs);
    comp_res?;
    cont_res?;
    self_res?;
    Ok(())
}

#[inline]
fn skip_empty_output_rows(
    vertical: &AxisContributions,
    target_height: u32,
    next_target_y: &mut u32,
) {
    while *next_target_y < target_height
        && vertical.bounds[usize_from_u32(*next_target_y)].length == 0
    {
        *next_target_y += 1;
    }
}

pub(super) fn resample_lanczos2(
    source: &DecodedTileStore,
    view: ViewportRequest,
    scratch: &mut ResamplingScratch,
    is_canceled: impl Fn() -> bool + Sync,
) -> Result<usize, ResampleError> {
    let source_pixels = resample_lanczos2_rows(
        source.dimensions(),
        view,
        scratch,
        is_canceled,
        |row, start, destination| source.read_canonical_row_range_rgba_f32(row, start, destination),
    )?;
    Ok(source_pixels.saturating_mul(source.stored_bytes_per_pixel()))
}

#[expect(clippy::too_many_lines)] // Keeps the cancelable convolution, memory-limited output, and 64 MiB-per-axis coefficient tables in one transaction.
fn resample_lanczos2_rows(
    (source_width, source_height): (u32, u32),
    view: ViewportRequest,
    scratch: &mut ResamplingScratch,
    is_canceled: impl Fn() -> bool + Sync,
    read_source_row: impl Fn(u32, u32, &mut [f32]) -> Result<(), io::Error> + Sync,
) -> Result<usize, ResampleError> {
    scratch.reset_for_job();
    let target = view.target;
    build_axis_contributions(
        source_width,
        target.width,
        view.center_x,
        view.scale,
        &mut scratch.horizontal,
        &is_canceled,
    )?;
    build_axis_contributions(
        source_height,
        target.height,
        view.center_y,
        view.scale,
        &mut scratch.vertical,
        &is_canceled,
    )?;
    if is_canceled() {
        return Err(ResampleError::Canceled);
    }

    let horizontal_source_range = contribution_source_range(&scratch.horizontal);
    let vertical_source_range = contribution_source_range(&scratch.vertical);
    let active_cols = active_target_range(&scratch.horizontal);
    let active_rows = active_target_range(&scratch.vertical);
    let active_width = active_cols.1 - active_cols.0;
    let source_row_pixels =
        usize_from_u32(horizontal_source_range.map_or(0, |(start, end)| end - start));
    let output_row_bytes = usize_from_u32(target.width)
        .checked_mul(CANONICAL_BYTES_PER_PIXEL)
        .ok_or_else(|| io::Error::other("resampled row size overflowed"))?;
    let output_bytes = output_row_bytes
        .checked_mul(usize_from_u32(target.height))
        .ok_or_else(|| io::Error::other("resampled output size overflowed"))?;
    let (first_source_y, end_source_y) = vertical_source_range.unwrap_or((0, 0));
    let source_row_count = usize_from_u32(end_source_y - first_source_y);

    let output_had_existing =
        prepare_buffer(&mut scratch.output, output_bytes, "resampled output")?;
    if active_width == 0 || source_row_count == 0 {
        if output_had_existing {
            zero_bytes(&mut scratch.output);
        }
        return Ok(0);
    }
    if output_had_existing {
        if active_rows.0 > 0 {
            zero_bytes(&mut scratch.output[..active_rows.0 * output_row_bytes]);
        }
        if active_rows.1 < usize_from_u32(target.height) {
            zero_bytes(&mut scratch.output[active_rows.1 * output_row_bytes..]);
        }
    }

    let batch_capacity =
        resampling_row_batch_capacity(source_row_pixels, active_width, source_row_count);
    let source_batch_pixels = source_row_pixels
        .checked_mul(batch_capacity)
        .ok_or_else(|| io::Error::other("source row batch size overflowed"))?;
    let horizontal_batch_pixels = active_width
        .checked_mul(batch_capacity)
        .ok_or_else(|| io::Error::other("horizontal row batch size overflowed"))?;

    scratch.prepare_row_batches(source_batch_pixels, horizontal_batch_pixels)?;

    let mut next_target_y = 0_u32;
    let mut source_rows_read = 0_usize;
    let source_x_start = horizontal_source_range.map_or(0, |range| range.0);
    let mut batch_start_y = first_source_y;
    let mut completed_active = Vec::new();
    let mut worker_bufs = Vec::new();

    while batch_start_y < end_source_y {
        if is_canceled() {
            return Err(ResampleError::Canceled);
        }
        let batch_row_count = usize_from_u32(end_source_y - batch_start_y).min(batch_capacity);
        let batch_end_y = batch_start_y
            + u32::try_from(batch_row_count)
                .expect("a resampling row batch contains at most u32 rows");
        let source_batch_len = source_row_pixels * batch_row_count;
        let horizontal_batch_len = active_width * batch_row_count;
        let source_batch = &mut scratch.source_rows[..source_batch_len];
        let horizontal_batch = &mut scratch.horizontal_rows[..horizontal_batch_len];
        let horizontal = &scratch.horizontal;

        source_batch
            .par_chunks_exact_mut(source_row_pixels)
            .zip(horizontal_batch.par_chunks_exact_mut(active_width))
            .enumerate()
            .try_for_each(
                |(row_offset, (source_row, horizontal_row))| -> Result<(), ResampleError> {
                    if is_canceled() {
                        return Err(ResampleError::Canceled);
                    }
                    let row_offset = u32::try_from(row_offset)
                        .expect("a resampling row batch contains at most u32 rows");
                    read_source_row(
                        batch_start_y + row_offset,
                        source_x_start,
                        source_row.as_flattened_mut(),
                    )?;
                    horizontal_convolution(
                        source_row,
                        horizontal_row,
                        horizontal,
                        source_x_start,
                        active_cols,
                    );
                    Ok(())
                },
            )?;
        source_rows_read = source_rows_read.saturating_add(batch_row_count);

        process_vertical_batch(
            scratch,
            horizontal_batch_len,
            batch_start_y,
            batch_end_y,
            target.height,
            output_row_bytes,
            active_cols,
            output_had_existing,
            &mut next_target_y,
            &mut completed_active,
            &mut worker_bufs,
            &is_canceled,
        )?;
        batch_start_y = batch_end_y;
    }
    skip_empty_output_rows(&scratch.vertical, target.height, &mut next_target_y);
    ensure_output_rows_complete(next_target_y, target.height, scratch.active_rows.len())?;
    Ok(source_row_pixels.saturating_mul(source_rows_read))
}

#[inline]
fn ensure_output_rows_complete(
    next_target_y: u32,
    target_height: u32,
    active_rows: usize,
) -> Result<(), ResampleError> {
    if next_target_y != target_height || active_rows != 0 {
        return Err(io::Error::other("Lanczos2 did not complete every target row").into());
    }
    Ok(())
}

/// Resizes `values` to `length` using checked reservation and parallel
/// initialization for newly grown spans above 1 MiB. Replaces a buffer that is
/// far too large. Returns whether `values` still holds earlier elements.
pub(super) fn prepare_buffer<T: Clone + Default + Send>(
    values: &mut Vec<T>,
    length: usize,
    label: &str,
) -> Result<bool, ResampleError> {
    release_oversized(values, length);
    let had_existing = !values.is_empty();
    if values.len() < length {
        let extra = length - values.len();
        values
            .try_reserve_exact(extra)
            .map_err(|error| io::Error::other(format!("failed to allocate {label}: {error}")))?;
        let extra_bytes = extra.saturating_mul(std::mem::size_of::<T>());
        if extra_bytes > SERIAL_CLEAR_BYTES {
            values.par_extend(rayon::iter::repeat_n(T::default(), extra));
        } else {
            values.resize(length, T::default());
        }
    } else {
        values.truncate(length);
    }
    Ok(had_existing)
}

fn zero_bytes(slice: &mut [u8]) {
    if slice.len() > SERIAL_CLEAR_BYTES {
        slice
            .par_chunks_mut(SERIAL_CLEAR_BYTES)
            .for_each(|chunk| chunk.fill(0));
    } else {
        slice.fill(0);
    }
}

/// Allocates a zero-filled buffer for one job, reporting allocation failure
/// as an error instead of aborting.
pub(super) fn allocate_zeroed<T: Clone + Default + Send>(
    length: usize,
    label: &str,
) -> Result<Vec<T>, ResampleError> {
    let mut values = Vec::new();
    prepare_buffer(&mut values, length, label)?;
    Ok(values)
}

#[inline(never)] // Avoid duplicating this sizeable inner convolution loop into its streaming caller.
fn horizontal_convolution(
    source: &[RgbaF32],
    destination: &mut [RgbaF32],
    contributions: &AxisContributions,
    source_origin: u32,
    (active_col_start, active_col_end): (usize, usize),
) {
    let active_bounds = &contributions.bounds[active_col_start..active_col_end];
    debug_assert_eq!(destination.len(), active_bounds.len());
    for (destination, bound) in destination.iter_mut().zip(active_bounds) {
        let mut sum = [0.0_f32; 4];
        debug_assert!(bound.length != 0 && bound.start >= source_origin);
        let start = usize_from_u32(bound.start - source_origin);
        let end = start + usize_from_u32(bound.length);
        let weights_end = bound.weights_start + usize_from_u32(bound.length);

        for (pixel, &weight) in source[start..end]
            .iter()
            .zip(&contributions.weights[bound.weights_start..weights_end])
        {
            sum[0] += pixel[0] * weight;
            sum[1] += pixel[1] * weight;
            sum[2] += pixel[2] * weight;
            sum[3] += pixel[3] * weight;
        }
        *destination = sum;
    }
}

#[cfg(test)]
fn encode_resampled_row(samples: &mut [RgbaF32], output: &mut [u8], width: u32, row: u32) {
    debug_assert_eq!(samples.len(), usize_from_u32(width));
    let row_bytes = usize_from_u32(width) * CANONICAL_BYTES_PER_PIXEL;
    let destination = &mut output[usize_from_u32(row) * row_bytes..][..row_bytes];
    encode_resampled_row_span(samples, destination, (0, usize_from_u32(width)), false);
}

fn encode_resampled_row_span(
    samples: &mut [RgbaF32],
    dst_row: &mut [u8],
    (active_col_start, active_col_end): (usize, usize),
    clear_margins: bool,
) {
    let x0 = active_col_start * CANONICAL_BYTES_PER_PIXEL;
    let x1 = active_col_end * CANONICAL_BYTES_PER_PIXEL;
    if clear_margins {
        if x0 > 0 {
            dst_row[..x0].fill(0);
        }
        if x1 < dst_row.len() {
            dst_row[x1..].fill(0);
        }
    }
    let destination = &mut dst_row[x0..x1];
    debug_assert_eq!(samples.len(), active_col_end - active_col_start);
    let mut bits = [0_u16; HALF_CONVERSION_CHUNK_SAMPLES];
    for (pixels, encoded) in samples
        .chunks_mut(HALF_CONVERSION_CHUNK_SAMPLES / 4)
        .zip(destination.chunks_mut(HALF_CONVERSION_CHUNK_SAMPLES * std::mem::size_of::<u16>()))
    {
        // Completed samples are recycled immediately, so sanitize them in
        // place before converting each cache-sized chunk.
        for rgba in pixels.iter_mut() {
            let raw_alpha = rgba[3];
            let alpha = if raw_alpha.is_finite() {
                raw_alpha.clamp(0.0, 1.0)
            } else {
                0.0
            };
            // INVARIANT: matches `rgba[c] / raw_alpha.max(1.0)` bit-for-bit:
            // - when `alpha == 0.0` (including `-0.0`, `NaN`, `±Inf`), color
            //   becomes `+0.0` while preserving `alpha`'s sign bit (`-0.0`);
            // - when `0.0 < raw_alpha <= 1.0`, dividing by `1.0` is an exact
            //   IEEE-754 identity;
            // - when `raw_alpha > 1.0` (finite), divide premultiplied color by
            //   the overshoot so translucent edges keep their straight color.
            if alpha == 0.0 {
                *rgba = [0.0, 0.0, 0.0, alpha];
            } else if raw_alpha > 1.0 {
                rgba[0] = sanitize_resampled_color(rgba[0] / raw_alpha, alpha);
                rgba[1] = sanitize_resampled_color(rgba[1] / raw_alpha, alpha);
                rgba[2] = sanitize_resampled_color(rgba[2] / raw_alpha, alpha);
                rgba[3] = alpha;
            } else {
                rgba[0] = sanitize_resampled_color(rgba[0], alpha);
                rgba[1] = sanitize_resampled_color(rgba[1], alpha);
                rgba[2] = sanitize_resampled_color(rgba[2], alpha);
                rgba[3] = alpha;
            }
        }

        let samples = pixels.as_flattened_mut();
        let bits = &mut bits[..samples.len()];
        bits.reinterpret_cast_mut::<half::f16>()
            .convert_from_f32_slice(samples);
        if cfg!(target_endian = "little") {
            encoded.copy_from_slice(bytemuck::cast_slice(bits));
        } else {
            for (&bits, encoded) in bits.iter().zip(encoded.as_chunks_mut::<2>().0) {
                *encoded = bits.to_le_bytes();
            }
        }
    }
}

#[inline]
fn sanitize_resampled_color(value: f32, alpha: f32) -> f32 {
    if alpha == 0.0 || !value.is_finite() {
        0.0
    } else {
        value.clamp(-MAX_FINITE_F16, MAX_FINITE_F16)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    use super::*;
    use crate::gpu::resampling::ViewportTarget;
    use crate::gpu::resampling::tests::centered_view;

    fn resample_test_pixels(
        dimensions: (u32, u32),
        source: &[f32],
        view: ViewportRequest,
        is_canceled: impl Fn() -> bool + Sync,
    ) -> Result<Vec<[f32; 4]>, ResampleError> {
        let mut scratch = ResamplingScratch::default();
        resample_test_into_scratch(dimensions, source, view, &mut scratch, is_canceled)?;
        Ok(scratch
            .output
            .as_chunks::<CANONICAL_BYTES_PER_PIXEL>()
            .0
            .iter()
            .map(|rgba| {
                std::array::from_fn(|channel| {
                    let start = channel * 2;
                    half::f16::from_le_bytes([rgba[start], rgba[start + 1]]).to_f32()
                })
            })
            .collect())
    }

    fn resample_test_into_scratch(
        dimensions: (u32, u32),
        source: &[f32],
        view: ViewportRequest,
        scratch: &mut ResamplingScratch,
        is_canceled: impl Fn() -> bool + Sync,
    ) -> Result<usize, ResampleError> {
        let source_row_samples = usize::try_from(dimensions.0).unwrap() * 4;
        resample_lanczos2_rows(
            dimensions,
            view,
            scratch,
            is_canceled,
            |row, source_x, destination| {
                let start = usize::try_from(row).unwrap() * source_row_samples
                    + usize::try_from(source_x).unwrap() * 4;
                destination.copy_from_slice(&source[start..start + destination.len()]);
                Ok(())
            },
        )
    }

    fn scalar_resampled_row_encoding(samples: &[RgbaF32]) -> Vec<u8> {
        let mut encoded = Vec::with_capacity(samples.len() * CANONICAL_BYTES_PER_PIXEL);
        for rgba in samples {
            let alpha = if rgba[3].is_finite() {
                rgba[3].clamp(0.0, 1.0)
            } else {
                0.0
            };
            let overshoot = rgba[3].max(1.0);
            for value in [
                sanitize_resampled_color(rgba[0] / overshoot, alpha),
                sanitize_resampled_color(rgba[1] / overshoot, alpha),
                sanitize_resampled_color(rgba[2] / overshoot, alpha),
                alpha,
            ] {
                encoded.extend_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes());
            }
        }
        encoded
    }

    fn checkerboard_fixture(dimensions: (u32, u32)) -> Vec<f32> {
        let mut pixels =
            Vec::with_capacity(usize::try_from(dimensions.0 * dimensions.1).unwrap() * 4);
        for y in 0..dimensions.1 {
            for x in 0..dimensions.0 {
                let value = if (x + y) % 2 == 0 { 0.0 } else { 1.0 };
                pixels.extend_from_slice(&[value, value, value, 1.0]);
            }
        }
        pixels
    }

    #[test]
    fn lanczos2_has_expected_support_and_center() {
        assert!((lanczos2(0.0) - 1.0).abs() < f64::EPSILON);
        assert!(lanczos2(2.0).abs() < f64::EPSILON);
        assert!(lanczos2(-2.0).abs() < f64::EPSILON);
        assert!(lanczos2(0.5) > 0.0);
        assert!(lanczos2(1.5) < 0.0);
    }

    #[test]
    fn axis_weights_are_normalized_and_scale_aware() {
        let never_cancel = || false;
        let mut axis = AxisContributions::default();
        build_axis_contributions(100, 10, 50.0, 0.1, &mut axis, &never_cancel).unwrap();
        assert!(axis.bounds.iter().all(|bound| bound.length > 4));
        for bound in axis.bounds {
            let start = bound.weights_start;
            let end = start + usize::try_from(bound.length).unwrap();
            let sum: f32 = axis.weights[start..end].iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "{sum}");
        }
    }

    #[test]
    fn a_target_center_on_the_far_source_edge_is_outside_the_image() {
        // At scale 1, target x is centered on source position x, so the five
        // targets span source positions 0 to 4 of a four-pixel row.
        let mut axis = AxisContributions::default();
        build_axis_contributions(4, 5, 2.0, 1.0, &mut axis, &|| false).unwrap();
        let lengths = axis
            .bounds
            .iter()
            .map(|bound| bound.length)
            .collect::<Vec<_>>();
        assert!(lengths[..4].iter().all(|&length| length > 0), "{lengths:?}");
        assert_eq!(lengths[4], 0);
    }

    #[test]
    fn coefficient_generation_is_cancelable() {
        let checks = AtomicU32::new(0);
        let mut axis = AxisContributions::default();
        let result = build_axis_contributions(100_000, 10_000, 50_000.0, 0.1, &mut axis, &|| {
            checks.fetch_add(1, Ordering::Relaxed) >= 2
        });
        assert!(matches!(result, Err(ResampleError::Canceled)));
    }

    #[test]
    fn active_output_rows_stay_within_their_vertical_bounds() {
        let vertical = AxisContributions {
            bounds: vec![
                AxisBound {
                    start: 0,
                    length: 0,
                    weights_start: 0,
                },
                AxisBound {
                    start: 0,
                    length: 2,
                    weights_start: 0,
                },
                AxisBound {
                    start: 1,
                    length: 3,
                    weights_start: 2,
                },
                AxisBound {
                    start: 3,
                    length: 1,
                    weights_start: 5,
                },
                AxisBound {
                    start: 0,
                    length: 0,
                    weights_start: 6,
                },
            ],
            weights: vec![0.5, 0.5, 0.25, 0.5, 0.25, 1.0],
        };
        let target_height = u32::try_from(vertical.bounds.len()).unwrap();
        let mut scratch = ResamplingScratch {
            vertical,
            horizontal_rows: vec![[1.0; 4]; 2],
            output: vec![0; usize_from_u32(target_height) * CANONICAL_BYTES_PER_PIXEL],
            ..Default::default()
        };
        let mut next_target_y = 0;
        let mut completed_active = Vec::new();
        let mut worker_bufs = Vec::new();

        for (batch_start_y, batch_end_y) in [(0, 2), (2, 4)] {
            process_vertical_batch(
                &mut scratch,
                usize_from_u32(batch_end_y - batch_start_y),
                batch_start_y,
                batch_end_y,
                target_height,
                CANONICAL_BYTES_PER_PIXEL,
                (0, 1),
                false,
                &mut next_target_y,
                &mut completed_active,
                &mut worker_bufs,
                &|| false,
            )
            .unwrap();
            for row in &scratch.active_rows {
                let bound = scratch.vertical.bounds[usize_from_u32(row.target_y)];
                assert!(bound.start < batch_end_y && row.end_source_y > batch_end_y);
            }
        }
        skip_empty_output_rows(&scratch.vertical, target_height, &mut next_target_y);
        assert_eq!(next_target_y, target_height);
        assert!(scratch.active_rows.is_empty());
    }

    #[test]
    fn scratch_byte_accounting_includes_direct_allocations() {
        let mut scratch = ResamplingScratch::default();
        assert_eq!(scratch.allocated_bytes(), 0);
        scratch.output = allocate_zeroed(128, "test output").unwrap();
        scratch.upload_staging = allocate_zeroed(64, "test staging").unwrap();
        scratch.source_rows = allocate_zeroed(32, "test source rows").unwrap();
        scratch.horizontal_rows = allocate_zeroed(16, "test horizontal rows").unwrap();
        assert!(scratch.allocated_bytes() >= 192 + 48 * std::mem::size_of::<RgbaF32>());
    }

    #[test]
    fn kept_scratch_shrinks_with_the_job() {
        let source = checkerboard_fixture((64, 64));
        let small = centered_view((64, 64), (8, 8), 1.0);
        let large = centered_view((64, 64), (512, 512), 8.0);

        let mut fresh = ResamplingScratch::default();
        resample_test_into_scratch((64, 64), &source, small, &mut fresh, || false).unwrap();
        let mut reused = ResamplingScratch::default();
        resample_test_into_scratch((64, 64), &source, large, &mut reused, || false).unwrap();
        let large_bytes = reused.allocated_bytes();
        // Far more weights than any view above needs.
        reused.horizontal.weights.reserve_exact(1 << 20);
        reused.vertical.weights.reserve_exact(1 << 20);
        resample_test_into_scratch((64, 64), &source, small, &mut reused, || false).unwrap();

        assert_eq!(reused.output, fresh.output);
        // Room for the lists of buffers and the minimum size that is kept.
        let slack = 64 * 1024;
        assert!(large_bytes > 8 * slack, "{large_bytes}");
        assert!(
            reused.allocated_bytes() <= 2 * fresh.allocated_bytes() + slack,
            "{} bytes kept, a fresh job needs {}",
            reused.allocated_bytes(),
            fresh.allocated_bytes()
        );
    }

    #[test]
    fn kept_row_batches_stay_within_their_limit() {
        let limit = MAX_RESAMPLING_ROW_BATCH_BYTES / std::mem::size_of::<RgbaF32>();
        let mut scratch = ResamplingScratch::default();
        scratch
            .prepare_row_batches(limit / 16 * 15, limit / 16)
            .unwrap();
        // Half of the kept source batch is still in use, so it isn't oversized
        // by itself. It just leaves too little room for the other batch.
        scratch.prepare_row_batches(limit / 2, limit / 2).unwrap();
        assert_eq!(scratch.source_rows.len(), limit / 2);
        assert_eq!(scratch.horizontal_rows.len(), limit / 2);
        assert!(scratch.source_rows.capacity() + scratch.horizontal_rows.capacity() <= limit);
    }

    #[test]
    fn upscale_row_buffers_are_included_in_scratch_accounting() {
        let dimensions = (3, 2);
        let source = [0.25, 0.5, 0.75, 1.0].repeat(3 * 2);
        let mut scratch = ResamplingScratch::default();
        resample_lanczos2_rows(
            dimensions,
            centered_view(dimensions, (96, 40), 20.0),
            &mut scratch,
            || false,
            |row, source_x, destination| {
                let start =
                    usize::try_from(row).unwrap() * 3 * 4 + usize::try_from(source_x).unwrap() * 4;
                destination.copy_from_slice(&source[start..start + destination.len()]);
                Ok(())
            },
        )
        .unwrap();

        let row_buffer_bytes = scratch
            .free_row_buffers
            .iter()
            .map(|row| allocation_bytes::<RgbaF32>(row.capacity()))
            .sum::<usize>();
        assert!(row_buffer_bytes > 0);
        assert!(scratch.allocated_bytes() >= scratch.output.capacity() + row_buffer_bytes);
    }

    #[test]
    fn constant_premultiplied_hdr_values_survive_resampling() {
        let expected = [0.75, -0.125, 1.5, 0.5];
        let source = expected.repeat(7 * 5);
        let output =
            resample_test_pixels((7, 5), &source, centered_view((7, 5), (3, 2), 0.4), || {
                false
            })
            .unwrap();
        assert_eq!(output.len(), 6);
        for actual in output {
            for channel in 0..4 {
                assert!(
                    (actual[channel] - expected[channel]).abs() < 0.001,
                    "channel {channel}: {} != {}",
                    actual[channel],
                    expected[channel],
                );
            }
        }
    }

    #[test]
    fn one_pixel_source_and_transparent_edge_resample_stably() {
        let source = [0.25, 0.5, 1.0, 0.75];
        let output =
            resample_test_pixels((1, 1), &source, centered_view((1, 1), (3, 3), 3.0), || {
                false
            })
            .unwrap();
        assert_eq!(output.len(), 9);
        for pixel in output {
            for channel in 0..4 {
                assert!((pixel[channel] - source[channel]).abs() < 0.001);
            }
        }

        let opaque_to_transparent = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let output = resample_test_pixels(
            (2, 1),
            &opaque_to_transparent,
            centered_view((2, 1), (1, 1), 0.5),
            || false,
        )
        .unwrap();
        for (actual, expected) in output[0].into_iter().zip([0.5, 0.0, 0.0, 0.5]) {
            assert!((actual - expected).abs() < 0.001);
        }
    }

    #[test]
    fn odd_dimension_linear_ramp_preserves_pixel_centers() {
        let mut source = Vec::new();
        for _y in 0..3 {
            for x in 0_u16..7 {
                let value = f32::from(x);
                source.extend_from_slice(&[value, value * 2.0, value * 0.5, 1.0]);
            }
        }
        let output =
            resample_test_pixels((7, 3), &source, centered_view((7, 3), (3, 1), 1.0), || {
                false
            })
            .unwrap();

        assert_eq!(output.len(), 3);
        for (pixel, x) in output.into_iter().zip([2.0_f32, 3.0, 4.0]) {
            for (actual, expected) in pixel.into_iter().zip([x, x * 2.0, x * 0.5, 1.0]) {
                assert!((actual - expected).abs() < 0.001);
            }
        }
    }

    #[test]
    fn one_pixel_checkerboard_minifies_to_phase_stable_gray() {
        let dimensions = (128, 128);
        let source = checkerboard_fixture(dimensions);
        for phase in [0.0, 0.25, 0.5, 0.75] {
            let output = resample_test_pixels(
                dimensions,
                &source,
                ViewportRequest {
                    target: ViewportTarget {
                        width: 8,
                        height: 8,
                    },
                    center_x: f64::from(dimensions.0) * 0.5 + phase,
                    center_y: f64::from(dimensions.1) * 0.5 + phase,
                    scale: 0.125,
                },
                || false,
            )
            .unwrap();
            for (index, rgba) in output.into_iter().enumerate() {
                for (channel, value) in rgba[..3].iter().copied().enumerate() {
                    assert!(
                        (value - 0.5).abs() < 0.01,
                        "phase {phase}, pixel {index}, channel {channel}: {value}"
                    );
                }
                assert!(
                    (rgba[3] - 1.0).abs() < 0.001,
                    "phase {phase}, pixel {index}, alpha: {}",
                    rgba[3]
                );
            }
        }
    }

    #[test]
    fn partial_final_row_batch_is_consumed() {
        let dimensions = (8, 100);
        let expected = [0.25, 0.5, 0.75, 1.0];
        let source = expected.repeat(8 * 100);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let output = pool
            .install(|| {
                resample_test_pixels(
                    dimensions,
                    &source,
                    centered_view(dimensions, (2, 25), 0.25),
                    || false,
                )
            })
            .unwrap();

        assert_eq!(output.len(), 2 * 25);
        for pixel in output {
            for (actual, expected) in pixel.into_iter().zip(expected) {
                assert!((actual - expected).abs() < 0.001);
            }
        }
    }

    #[test]
    fn viewport_center_maps_to_the_same_source_pixel_centers_as_presentation() {
        let mut source = Vec::new();
        for x in 0..8 {
            source.extend_from_slice(&[f32::from(u16::try_from(x).unwrap()), 0.0, 0.0, 1.0]);
        }
        let output = resample_test_pixels(
            (8, 1),
            &source,
            ViewportRequest {
                target: ViewportTarget {
                    width: 4,
                    height: 1,
                },
                center_x: 4.0,
                center_y: 0.5,
                scale: 1.0,
            },
            || false,
        )
        .unwrap();
        let red: Vec<f32> = output.iter().map(|rgba| rgba[0]).collect();
        assert_eq!(red, [2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn output_policy_clamps_alpha_and_keeps_rgba16f_finite() {
        let mut samples = [
            [1.0, 2.0, 3.0, -1.0],
            [f32::INFINITY, -140_000.0, 140_000.0, 2.0],
            [f32::NAN, -0.0, f32::MIN_POSITIVE, 0.5],
            [0.333_251_95, -MAX_FINITE_F16, MAX_FINITE_F16, f32::NAN],
            // An alpha overshoot also divides the premultiplied color.
            [0.5625, 0.0, 0.0, 1.125],
        ];
        let scalar_reference = scalar_resampled_row_encoding(&samples);
        let mut encoded = vec![0_u8; samples.len() * CANONICAL_BYTES_PER_PIXEL];
        encode_resampled_row(&mut samples, &mut encoded, 5, 0);
        assert_eq!(encoded, scalar_reference);
        let output: Vec<f32> = encoded
            .as_chunks::<2>()
            .0
            .iter()
            .map(|value| half::f16::from_le_bytes(*value).to_f32())
            .collect();
        assert_eq!(&output[..4], &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(&output[4..8], &[0.0, -MAX_FINITE_F16, MAX_FINITE_F16, 1.0]);
        assert_eq!(&output[16..20], &[0.5, 0.0, 0.0, 1.0]);
        assert!(output.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn chunked_output_encoding_matches_scalar_reference() {
        let mut samples: Vec<RgbaF32> = (0..HALF_CONVERSION_CHUNK_SAMPLES / 4 + 13)
            .map(|index| {
                let value = f32::from(u16::try_from(index).unwrap()) / 127.0;
                let alpha = f32::from(u8::try_from(index % 5).unwrap()) * 0.25;
                [value, -value, value * 0.5, alpha]
            })
            .collect();
        let scalar_reference = scalar_resampled_row_encoding(&samples);
        let mut encoded = vec![0_u8; samples.len() * CANONICAL_BYTES_PER_PIXEL];
        let width = u32::try_from(samples.len()).unwrap();

        encode_resampled_row(&mut samples, &mut encoded, width, 0);

        assert_eq!(encoded, scalar_reference);
    }

    #[test]
    fn row_batch_capacity_handles_zero_widths() {
        assert_eq!(resampling_row_batch_capacity(0, 0, 0), 0);
        assert_eq!(resampling_row_batch_capacity(0, 0, 1), 1);
    }

    #[test]
    fn source_scan_stops_after_cancellation() {
        let checks = AtomicU32::new(0);
        let rows_read = AtomicU32::new(0);
        let source = vec![1.0; 64 * 64 * 4];
        let mut scratch = ResamplingScratch::default();
        let maximum_rows_read = resampling_row_batch_capacity(64, 16, 64);
        let result = resample_lanczos2_rows(
            (64, 64),
            centered_view((64, 64), (16, 16), 0.25),
            &mut scratch,
            || checks.fetch_add(1, Ordering::Relaxed) >= 8,
            |row, source_x, destination| {
                rows_read.fetch_add(1, Ordering::Relaxed);
                let row_samples = 64 * 4;
                let start = usize::try_from(row).unwrap() * row_samples
                    + usize::try_from(source_x).unwrap() * 4;
                destination.copy_from_slice(&source[start..start + destination.len()]);
                Ok(())
            },
        );
        assert!(matches!(result, Err(ResampleError::Canceled)));
        let rows_read = usize::try_from(rows_read.load(Ordering::Relaxed)).unwrap();
        assert!((1..=maximum_rows_read).contains(&rows_read));
    }

    #[test]
    fn viewport_resampling_reads_only_the_required_source_region() {
        let source = vec![1.0; 100 * 100 * 4];
        let rows_read = AtomicU32::new(0);
        let smallest_start = AtomicU32::new(u32::MAX);
        let widest_row = AtomicUsize::new(0);
        let mut scratch = ResamplingScratch::default();
        let source_pixels = resample_lanczos2_rows(
            (100, 100),
            centered_view((100, 100), (10, 10), 2.0),
            &mut scratch,
            || false,
            |row, source_x, destination| {
                rows_read.fetch_add(1, Ordering::Relaxed);
                smallest_start.fetch_min(source_x, Ordering::Relaxed);
                widest_row.fetch_max(destination.len() / 4, Ordering::Relaxed);
                let start = usize::try_from(row).unwrap() * 100 * 4
                    + usize::try_from(source_x).unwrap() * 4;
                destination.copy_from_slice(&source[start..start + destination.len()]);
                Ok(())
            },
        )
        .unwrap();
        assert!(rows_read.load(Ordering::Relaxed) < 100);
        assert!(smallest_start.load(Ordering::Relaxed) > 0);
        assert!(widest_row.load(Ordering::Relaxed) < 100);
        assert!(source_pixels < 100 * 100);
    }

    #[test]
    fn viewport_pixels_outside_the_image_stay_transparent() {
        let source = [1.0, 1.0, 1.0, 1.0].repeat(2 * 2);
        let output =
            resample_test_pixels((2, 2), &source, centered_view((2, 2), (6, 2), 1.0), || {
                false
            })
            .unwrap();
        let alpha: Vec<f32> = output.iter().map(|rgba| rgba[3]).collect();
        assert_eq!(alpha, [0.0, 0.0, 1.0, 1.0, 0.0, 0.0].repeat(2));
    }

    fn scalar_reference_lanczos2(
        (source_width, source_height): (u32, u32),
        source: &[f32],
        view: ViewportRequest,
    ) -> Vec<u8> {
        let mut horizontal = AxisContributions::default();
        let mut vertical = AxisContributions::default();
        build_axis_contributions(
            source_width,
            view.target.width,
            view.center_x,
            view.scale,
            &mut horizontal,
            &|| false,
        )
        .unwrap();
        build_axis_contributions(
            source_height,
            view.target.height,
            view.center_y,
            view.scale,
            &mut vertical,
            &|| false,
        )
        .unwrap();

        let src_w = usize_from_u32(source_width);
        let dst_w = usize_from_u32(view.target.width);
        let dst_h = usize_from_u32(view.target.height);
        let mut horiz = vec![[0.0_f32; 4]; usize_from_u32(source_height) * dst_w];
        for sy in 0..usize_from_u32(source_height) {
            for (tx, bound) in horizontal.bounds.iter().enumerate() {
                let mut sum = [0.0_f32; 4];
                if bound.length != 0 {
                    for i in 0..usize_from_u32(bound.length) {
                        let sx = usize_from_u32(bound.start) + i;
                        let w = horizontal.weights[bound.weights_start + i];
                        let base = (sy * src_w + sx) * 4;
                        for c in 0..4 {
                            sum[c] += source[base + c] * w;
                        }
                    }
                }
                horiz[sy * dst_w + tx] = sum;
            }
        }
        let mut output = vec![0_u8; dst_w * dst_h * CANONICAL_BYTES_PER_PIXEL];
        for (ty, vbound) in vertical.bounds.iter().enumerate() {
            if vbound.length == 0 {
                continue;
            }
            let mut row = vec![[0.0_f32; 4]; dst_w];
            for i in 0..usize_from_u32(vbound.length) {
                let sy = usize_from_u32(vbound.start) + i;
                let w = vertical.weights[vbound.weights_start + i];
                for tx in 0..dst_w {
                    for c in 0..4 {
                        row[tx][c] += horiz[sy * dst_w + tx][c] * w;
                    }
                }
            }
            let encoded = scalar_resampled_row_encoding(&row);
            let row_bytes = dst_w * CANONICAL_BYTES_PER_PIXEL;
            output[ty * row_bytes..(ty + 1) * row_bytes].copy_from_slice(&encoded);
        }
        output
    }

    #[test]
    fn parallel_resampling_matches_scalar_bit_for_bit_across_geometries_and_edge_cases() {
        let dims = (47_u32, 39_u32);
        let mut source = Vec::with_capacity(usize_from_u32(dims.0 * dims.1) * 4);
        for y in 0..dims.1 {
            for x in 0..dims.0 {
                let px = if y == 3 && x == 5 {
                    [f32::NAN, -0.0, f32::INFINITY, 0.5]
                } else if y == 7 && x == 11 {
                    [100_000.0, -100_000.0, 0.25, f32::NAN]
                } else if y == 13 && x == 17 {
                    [1.0, 0.5, 0.25, f32::INFINITY]
                } else if (x / 2 + y / 2) % 2 == 0 {
                    [2.0, -0.25, 0.8, 1.0]
                } else {
                    [-0.0, 0.0, 0.0, 0.0]
                };
                source.extend_from_slice(&px);
            }
        }
        let views = [
            centered_view(dims, (31, 23), 0.55), // downscale fill
            centered_view(dims, (64, 48), 0.7),  // letterbox all 4 sides
            centered_view(dims, (96, 80), 2.35), // upscale spanning batches
            centered_view(dims, (40, 20), 0.25), // strong minification + empty cols
            ViewportRequest {
                target: ViewportTarget {
                    width: 32,
                    height: 32,
                },
                center_x: 200.0,
                center_y: 200.0,
                scale: 1.0,
            }, // completely offscreen
        ];
        let mut reused = ResamplingScratch {
            output: vec![0xFF_u8; 64 * 64 * CANONICAL_BYTES_PER_PIXEL],
            ..Default::default()
        };
        for view in views {
            let expected = scalar_reference_lanczos2(dims, &source, view);
            let mut fresh = ResamplingScratch::default();
            resample_test_into_scratch(dims, &source, view, &mut fresh, || false).unwrap();
            assert_eq!(fresh.output, expected, "fresh mismatch for {view:?}");
            resample_test_into_scratch(dims, &source, view, &mut reused, || false).unwrap();
            assert_eq!(reused.output, expected, "reused mismatch for {view:?}");
            reused.output.fill(0xCD);
        }
    }

    #[test]
    fn encode_resampled_row_preserves_negative_zero_and_overshoot_edge_cases() {
        let mut samples = [
            [-0.0, 0.0, 1.0, -0.0],
            [1.0, 2.0, 3.0, 0.0],
            [0.5, -0.25, 1.5, 1.0],
            [1.2, -0.3, 0.6, 1.25],
            [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5],
            [1.0, 1.0, 1.0, f32::NAN],
            [1.0, 1.0, 1.0, f32::INFINITY],
            [1.0, 1.0, 1.0, f32::NEG_INFINITY],
        ];
        let expected = scalar_resampled_row_encoding(&samples);
        let width = u32::try_from(samples.len()).unwrap();
        let mut actual = vec![0xAA_u8; samples.len() * CANONICAL_BYTES_PER_PIXEL];
        encode_resampled_row(&mut samples, &mut actual, width, 0);
        assert_eq!(actual, expected);
    }
}
