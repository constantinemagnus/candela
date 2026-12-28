//! Streaming animated AVIF (`.avis` / `msf1`) decoder powered by `isobmff` +
//! `dav1d` (`libdav1d`).
//!
//! Decodes AV1 track samples incrementally through stateful `dav1d::Decoder`
//! instances (handling `ctts` presentation-order reordering, invisible frames,
//! EOF draining, and optional paired `auxl` alpha tracks matched by PTS), and
//! converts each frame through `yuv.rs` + [`FrameColorConverter`] into tightly
//! packed premultiplied linear-light BT.2020 RGBA16F bytes.

use std::collections::BTreeMap;
use std::io;
use std::sync::Arc;

use dav1d::{Decoder, Error as Dav1dError, Picture, PlanarImageComponent};

use super::{
    AnimationFrame, AnimationInfo, LoopPolicy, check_memory_budget, clamp_jxl_delay_ms,
    conversion_peak_bytes,
};
use crate::decode::decoders::avif::{
    BitstreamCicp, DecodedPlanes, create_dav1d_decoder_with_delay, extract_picture_planes,
    resolve_cicp, resolve_color_and_target,
};
use crate::decode::decoders::isobmff::{
    AvisSequence, AvisTrack, CleanAperture, ContentLightLevel, Crop, MasteringDisplay, NclxColor,
    TrackRepeat, TrackSample, has_moov_box,
};
use crate::decode::decoders::pipeline::{
    AlphaMode, FrameColorConverter, Orientation, PixelData, PixelSlice, checked_pixel_count,
    validate_dimensions,
};
use crate::decode::decoders::yuv::YuvLayout;
use crate::decode::{CANONICAL_BYTES_PER_PIXEL, DecodeError, DecodeLimits};
use crate::units::usize_from_u32;

/// Maximum number of decoded `dav1d::Picture` frames buffered simultaneously to
/// satisfy `ctts` presentation-order reordering.
const MAX_REORDER_BUFFER_FRAMES: usize = 16;
/// Maximum consecutive `send_pending_data -> Again` + `get_picture -> Again`
/// drain steps for one AV1 Temporal Unit (covers multi-frame / multi-layer TUs
/// while bounding pathological spins).
const MAX_PENDING_DRAIN_SPINS: u32 = 64;

/// Zero-copy slice view over an `Arc<Vec<u8>>` suitable for `dav1d::Decoder::send_data`.
struct SharedRange {
    bytes: Arc<Vec<u8>>,
    start: usize,
    end: usize,
}

impl AsRef<[u8]> for SharedRange {
    fn as_ref(&self) -> &[u8] {
        &self.bytes[self.start..self.end]
    }
}

struct EmittedPicture {
    picture: Picture,
    plane_bytes: usize,
    pts: i64,
    duration: u64,
}

fn picture_plane_bytes(pic: &Picture) -> Result<usize, DecodeError> {
    let mut total = 0_usize;
    for component in [
        PlanarImageComponent::Y,
        PlanarImageComponent::U,
        PlanarImageComponent::V,
    ] {
        let (stride, height) = pic.plane_data_geometry(component);
        let bytes = usize_from_u32(stride)
            .checked_mul(usize_from_u32(height))
            .ok_or(DecodeError::SizeOverflow)?;
        total = total.checked_add(bytes).ok_or(DecodeError::SizeOverflow)?;
    }
    Ok(total)
}

struct TrackDecoder {
    bytes: Arc<Vec<u8>>,
    samples: Vec<TrackSample>,
    /// `suffix_min_pts[i] = min_{j >= i} samples[j].pts`, allowing immediate
    /// emission as soon as no unconfirmed or unfed sample can precede the front
    /// of `reorder_buf`.
    suffix_min_pts: Vec<i64>,
    decoder: Decoder,
    max_frame_delay: u32,
    next_feed_idx: usize,
    has_pending_data: bool,
    /// Whether the last call into `decoder` was a `get_picture` that followed
    /// the last input. Another one makes dav1d wait for its frames in flight.
    polled_since_input: bool,
    /// An input error held back until the frames before it are emitted.
    input_error: Option<DecodeError>,
    eof_drained: bool,
    last_emitted_sample: Option<usize>,
    emit_seq: u32,
    reorder_buf: BTreeMap<(i64, usize, u32), EmittedPicture>,
    retained_bytes: usize,
    /// Size of `samples` and `suffix_min_pts`.
    table_bytes: usize,
    limits: DecodeLimits,
}

impl TrackDecoder {
    /// `reserved_bytes` is what is in memory beside `samples`.
    ///
    /// INVARIANT: a few kilobytes can declare any number of samples, and their tables stay as
    /// long as the decoder (`avis_images_count_their_tables_of_samples`,
    /// `avis_tables_and_the_profile_count_beside_the_pictures`).
    fn new(
        bytes: Arc<Vec<u8>>,
        samples: Vec<TrackSample>,
        reserved_bytes: usize,
        limits: DecodeLimits,
        n_threads: u32,
        max_frame_delay: u32,
    ) -> Result<Self, DecodeError> {
        let suffix_bytes = samples
            .len()
            .checked_mul(size_of::<i64>())
            .ok_or(DecodeError::SizeOverflow)?;
        let table_bytes = size_of_val(samples.as_slice())
            .checked_add(suffix_bytes)
            .ok_or(DecodeError::SizeOverflow)?;
        let required = reserved_bytes
            .checked_add(table_bytes)
            .ok_or(DecodeError::SizeOverflow)?;
        if required > limits.memory_ceiling_bytes {
            return Err(DecodeError::DecoderMemoryLimit {
                limit: limits.memory_ceiling_bytes,
            });
        }
        let mut suffix_min_pts = Vec::new();
        suffix_min_pts
            .try_reserve_exact(samples.len())
            .map_err(|source| DecodeError::ScratchAllocation {
                required: suffix_bytes,
                source,
            })?;
        suffix_min_pts.resize(samples.len(), i64::MAX);
        let mut running_min = i64::MAX;
        for (idx, sample) in samples.iter().enumerate().rev() {
            running_min = running_min.min(sample.pts);
            suffix_min_pts[idx] = running_min;
        }
        let decoder = create_dav1d_decoder_with_delay(limits, n_threads, max_frame_delay)?;
        Ok(Self {
            bytes,
            samples,
            suffix_min_pts,
            decoder,
            max_frame_delay,
            next_feed_idx: 0,
            has_pending_data: false,
            polled_since_input: false,
            input_error: None,
            eof_drained: false,
            last_emitted_sample: None,
            emit_seq: 0,
            reorder_buf: BTreeMap::new(),
            retained_bytes: 0,
            table_bytes,
            limits,
        })
    }

    const fn retained_bytes(&self) -> usize {
        self.retained_bytes.saturating_add(self.table_bytes)
    }

    fn rewind(&mut self) {
        self.decoder.flush();
        self.next_feed_idx = 0;
        self.has_pending_data = false;
        self.polled_since_input = false;
        self.input_error = None;
        self.eof_drained = false;
        self.last_emitted_sample = None;
        self.emit_seq = 0;
        self.reorder_buf.clear();
        self.retained_bytes = 0;
    }

    /// Keeps a picture until its turn.
    ///
    /// INVARIANT: this counts each picture once, beside the other pictures, the tables and
    /// what the caller reserves. [`extract_picture_planes`] and all planes share the picture
    /// instead of copying it (`avis_images_count_their_picture_once`).
    fn push_emitted(
        &mut self,
        pic: Picture,
        peer_retained_bytes: usize,
    ) -> Result<(), DecodeError> {
        if self.reorder_buf.len() >= MAX_REORDER_BUFFER_FRAMES {
            return Err(DecodeError::DecoderMemoryLimit {
                limit: self.limits.memory_ceiling_bytes,
            });
        }
        let plane_bytes = picture_plane_bytes(&pic)?;
        let next_retained = self
            .retained_bytes
            .checked_add(plane_bytes)
            .ok_or(DecodeError::SizeOverflow)?;
        let combined_retained = next_retained
            .checked_add(self.table_bytes)
            .and_then(|b| b.checked_add(peer_retained_bytes))
            .ok_or(DecodeError::SizeOverflow)?;
        if combined_retained > self.limits.memory_ceiling_bytes {
            return Err(DecodeError::DecoderMemoryLimit {
                limit: self.limits.memory_ceiling_bytes,
            });
        }
        let sample_idx = usize::try_from(pic.offset())
            .ok()
            .filter(|&i| i < self.samples.len())
            .ok_or_else(|| avis_err("AVIS dav1d emitted frame with out-of-range sample index"))?;
        let sample = self.samples[sample_idx];
        let pts = pic.timestamp().unwrap_or(sample.pts);
        let duration = u64::try_from(pic.duration())
            .ok()
            .filter(|&d| d > 0)
            .unwrap_or(sample.duration);
        self.last_emitted_sample = Some(
            self.last_emitted_sample
                .map_or(sample_idx, |prev| prev.max(sample_idx)),
        );
        let seq = self.emit_seq;
        self.emit_seq = self.emit_seq.wrapping_add(1);
        self.retained_bytes = next_retained;
        self.reorder_buf.insert(
            (pts, sample_idx, seq),
            EmittedPicture {
                picture: pic,
                plane_bytes,
                pts,
                duration,
            },
        );
        Ok(())
    }

    fn next_picture(
        &mut self,
        peer_retained_bytes: usize,
    ) -> Result<Option<EmittedPicture>, DecodeError> {
        let mut stalled_pending_spins = 0_u32;
        loop {
            let future_min_pts = if self.eof_drained {
                i64::MAX
            } else {
                let min_unconfirmed = self.last_emitted_sample.map_or(0, |s| s + 1);
                self.suffix_min_pts
                    .get(min_unconfirmed)
                    .copied()
                    .unwrap_or(i64::MAX)
            };
            if let Some((&(first_pts, _, _), _)) = self.reorder_buf.first_key_value()
                && first_pts <= future_min_pts
            {
                let (_, emitted) = self
                    .reorder_buf
                    .pop_first()
                    .expect("reorder_buf was just checked non-empty");
                self.retained_bytes = self.retained_bytes.saturating_sub(emitted.plane_bytes);
                return Ok(Some(emitted));
            }

            if self.eof_drained {
                return Ok(None);
            }

            // INVARIANT: a second `get_picture` without input in between makes
            // dav1d drain, which idles its frame threads. So with a frame delay,
            // new input goes first, and only the end of the input drains.
            // Checked by `avis_frame_threading_keeps_frames_order_and_errors`.
            let input_ended =
                self.input_error.is_some() || self.next_feed_idx >= self.samples.len();
            let draining = input_ended && !self.has_pending_data;
            if self.max_frame_delay == 1 || !self.polled_since_input || draining {
                let was_polled = std::mem::replace(&mut self.polled_since_input, true);
                match self.decoder.get_picture() {
                    Ok(pic) => {
                        stalled_pending_spins = 0;
                        self.push_emitted(pic, peer_retained_bytes)?;
                        continue;
                    }
                    Err(Dav1dError::Again) => {}
                    Err(err) => return Err(map_dav1d_error(err, self.limits)),
                }
                if draining {
                    if self.max_frame_delay > 1 && !was_polled {
                        continue;
                    }
                    if let Some(err) = self.input_error.take() {
                        return Err(err);
                    }
                    self.eof_drained = true;
                    continue;
                }
            }

            if self.has_pending_data {
                match self.decoder.send_pending_data() {
                    Ok(()) => {
                        self.has_pending_data = false;
                        self.polled_since_input = false;
                        stalled_pending_spins = 0;
                    }
                    Err(Dav1dError::Again) => match self.decoder.get_picture() {
                        Ok(pic) => {
                            stalled_pending_spins = 0;
                            self.push_emitted(pic, peer_retained_bytes)?;
                        }
                        Err(Dav1dError::Again) => {
                            stalled_pending_spins += 1;
                            if stalled_pending_spins > MAX_PENDING_DRAIN_SPINS {
                                return Err(avis_err(
                                    "AVIS dav1d stalled draining pending packet data",
                                ));
                            }
                        }
                        Err(err) => return Err(map_dav1d_error(err, self.limits)),
                    },
                    Err(err) => {
                        self.has_pending_data = false;
                        self.fail_input(map_dav1d_error(err, self.limits))?;
                    }
                }
                continue;
            }

            if let Err(err) = self.feed_next_sample() {
                self.fail_input(err)?;
            }
        }
    }

    /// Reports an input error at once if no earlier frame can be in flight.
    fn fail_input(&mut self, err: DecodeError) -> Result<(), DecodeError> {
        if self.max_frame_delay == 1 {
            return Err(err);
        }
        self.polled_since_input = false;
        self.input_error = Some(err);
        Ok(())
    }

    fn feed_next_sample(&mut self) -> Result<(), DecodeError> {
        let idx = self.next_feed_idx;
        self.next_feed_idx += 1;
        let sample = self.samples[idx];
        if sample.size == 0 {
            return Ok(());
        }
        let end = sample
            .offset
            .checked_add(sample.size)
            .ok_or(DecodeError::SizeOverflow)?;
        if end > self.bytes.len() {
            return Err(avis_err("AVIS sample slice extends past end of buffer"));
        }
        let slice = SharedRange {
            bytes: Arc::clone(&self.bytes),
            start: sample.offset,
            end,
        };
        let offset_i64 = i64::try_from(idx).map_err(|_| DecodeError::SizeOverflow)?;
        let duration_i64 = i64::try_from(sample.duration).unwrap_or(i64::MAX);
        self.polled_since_input = false;
        match self.decoder.send_data(
            slice,
            Some(offset_i64),
            Some(sample.pts),
            Some(duration_i64),
        ) {
            Ok(()) => Ok(()),
            Err(Dav1dError::Again) => {
                self.has_pending_data = true;
                Ok(())
            }
            Err(err) => Err(map_dav1d_error(err, self.limits)),
        }
    }
}

struct AlphaStreamState {
    decoder: TrackDecoder,
    timescale: u32,
    nclx: Option<NclxColor>,
    expected_extents: Option<(u32, u32)>,
    held: Option<EmittedPicture>,
}

impl AlphaStreamState {
    fn retained_bytes(&self) -> usize {
        self.decoder
            .retained_bytes()
            .saturating_add(self.held.as_ref().map_or(0, |e| e.plane_bytes))
    }

    fn rewind(&mut self) {
        self.decoder.rewind();
        self.held = None;
    }

    fn pair_for_color(
        &mut self,
        color_pts: i64,
        color_timescale: u32,
        peer_retained_bytes: usize,
    ) -> Result<EmittedPicture, DecodeError> {
        let target = i128::from(color_pts) * i128::from(self.timescale);
        loop {
            let candidate = if let Some(held) = self.held.take() {
                held
            } else {
                self.decoder
                    .next_picture(peer_retained_bytes)?
                    .ok_or_else(|| avis_err("AVIS alpha track ended before color track"))?
            };
            let alpha_time = i128::from(candidate.pts) * i128::from(color_timescale);
            if alpha_time == target {
                return Ok(candidate);
            }
            if alpha_time < target {
                // Alpha emitted an earlier timestamp than the visible color frame;
                // continue advancing alpha until timestamps match.
                continue;
            }
            self.held = Some(candidate);
            return Err(avis_err(
                "AVIS alpha track PTS does not match color frame PTS",
            ));
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct ConverterKey {
    cicp: BitstreamCicp,
    clli: Option<ContentLightLevel>,
    mdcv: Option<MasteringDisplay>,
    color_channels: usize,
}

pub(super) struct AvisAnimation {
    limits: DecodeLimits,
    color_decoder: TrackDecoder,
    alpha_stream: Option<AlphaStreamState>,
    alpha_mode: AlphaMode,
    orientation: Orientation,
    clap: Option<CleanAperture>,
    alpha_clap: Option<CleanAperture>,
    expected_extents: Option<(u32, u32)>,
    timescale: u32,
    container_nclx: Option<NclxColor>,
    container_icc: Option<Vec<u8>>,
    container_clli: Option<ContentLightLevel>,
    container_mdcv: Option<MasteringDisplay>,
    cached_converter: Option<(ConverterKey, FrameColorConverter)>,
    max_source_peak_nits: f32,
    finished_pass: bool,
    next_index: u32,
    discovered_frame_count: Option<u32>,
}

impl AvisAnimation {
    #[expect(clippy::too_many_lines)]
    pub(super) fn open(
        bytes: Vec<u8>,
        limits: DecodeLimits,
    ) -> Result<Option<(AnimationInfo, Self)>, DecodeError> {
        if !has_moov_box(&bytes) {
            return Ok(None);
        }
        let Some(sequence) = AvisSequence::parse(&bytes, limits)? else {
            return Ok(None);
        };
        if sequence.color_track.samples.len() <= 1 {
            return Ok(None);
        }

        let color_track = sequence.color_track;
        let expected_extents = color_track.expected_extents();
        let crop = Crop::resolve(color_track.width, color_track.height, color_track.clap);
        let (width, height) = (crop.width, crop.height);
        let alpha_clap = sequence.alpha_track.as_ref().and_then(|track| track.clap);
        validate_dimensions(width, height)?;

        let orientation = color_track.orientation;
        let (out_w, out_h) = orientation.oriented_dimensions(width, height);
        validate_dimensions(out_w, out_h)?;

        let alpha_samples = sequence
            .alpha_track
            .as_ref()
            .map_or(0, |track| track.samples.len());
        let has_alpha = sequence.alpha_track.is_some();
        let required = precheck_sequence_memory(
            &color_track,
            crop.width,
            crop.height,
            out_w,
            out_h,
            has_alpha,
            alpha_samples,
            limits,
        )?;

        let loop_policy = match color_track.repeat {
            TrackRepeat::Default | TrackRepeat::Infinite => LoopPolicy::Infinite,
            TrackRepeat::Once => LoopPolicy::TotalPlays(1),
            TrackRepeat::TotalPlays(plays) => LoopPolicy::TotalPlays(plays.max(1)),
        };
        let frame_count = u32::try_from(color_track.samples.len()).ok();

        let shared_bytes = Arc::new(bytes);
        let threads = u32::try_from(rayon::current_num_threads().clamp(1, 4)).unwrap_or(1);
        let max_frame_delay = frame_delay(threads, required, limits);
        let icc_bytes = color_track.icc.as_ref().map_or(0, Vec::len);
        let alpha_bytes = sequence
            .alpha_track
            .as_ref()
            .map_or(0, AvisTrack::held_bytes);
        let color_decoder = TrackDecoder::new(
            Arc::clone(&shared_bytes),
            color_track.samples,
            icc_bytes.saturating_add(alpha_bytes),
            limits,
            threads,
            max_frame_delay,
        )?;
        let (alpha_stream, alpha_mode) = if let Some(alpha_track) = sequence.alpha_track {
            let alpha_extents = if alpha_track.clap.is_some() {
                alpha_track.expected_extents()
            } else {
                expected_extents.or_else(|| alpha_track.expected_extents())
            };
            let alpha_decoder = TrackDecoder::new(
                Arc::clone(&shared_bytes),
                alpha_track.samples,
                icc_bytes.saturating_add(color_decoder.retained_bytes()),
                limits,
                threads,
                max_frame_delay,
            )?;
            let mode = if sequence.alpha_premultiplied {
                AlphaMode::Associated
            } else {
                AlphaMode::Straight
            };
            (
                Some(AlphaStreamState {
                    decoder: alpha_decoder,
                    timescale: alpha_track.timescale,
                    nclx: alpha_track.nclx,
                    expected_extents: alpha_extents,
                    held: None,
                }),
                mode,
            )
        } else {
            (None, AlphaMode::Opaque)
        };

        let info = AnimationInfo {
            source_width: out_w,
            source_height: out_h,
            frame_count,
            loop_policy,
            first_frame_differs_from_static: sequence.has_meta_primary,
        };

        Ok(Some((
            info,
            Self {
                limits,
                color_decoder,
                alpha_stream,
                alpha_mode,
                orientation,
                clap: color_track.clap,
                alpha_clap,
                expected_extents,
                timescale: color_track.timescale,
                container_nclx: color_track.nclx,
                container_icc: color_track.icc,
                container_clli: color_track.clli,
                container_mdcv: color_track.mdcv,
                cached_converter: None,
                max_source_peak_nits: 0.0,
                finished_pass: false,
                next_index: 0,
                discovered_frame_count: None,
            },
        )))
    }

    pub(super) fn next_frame(
        &mut self,
        target_w: u32,
        target_h: u32,
    ) -> Result<Option<AnimationFrame>, DecodeError> {
        if self.finished_pass {
            return Ok(None);
        }

        let icc_bytes = self.container_icc.as_ref().map_or(0, Vec::len);
        let alpha_retained = self
            .alpha_stream
            .as_ref()
            .map_or(0, AlphaStreamState::retained_bytes);
        let reserved_bytes = icc_bytes.saturating_add(alpha_retained);
        let Some(color_emitted) = self.color_decoder.next_picture(reserved_bytes)? else {
            self.finished_pass = true;
            self.discovered_frame_count = Some(self.next_index);
            return Ok(None);
        };

        let color_planes =
            extract_picture_planes(&color_emitted.picture, self.expected_extents, self.limits)?;
        let color_pts = color_emitted.pts;
        let color_duration = color_emitted.duration;
        drop(color_emitted);

        let color_retained = self
            .color_decoder
            .retained_bytes()
            .checked_add(color_planes.plane_bytes())
            .and_then(|bytes| bytes.checked_add(icc_bytes))
            .ok_or(DecodeError::SizeOverflow)?;
        let (alpha_planes, alpha_full_range) = if let Some(alpha) = &mut self.alpha_stream {
            let alpha_emitted = alpha.pair_for_color(color_pts, self.timescale, color_retained)?;
            let planes = extract_picture_planes(
                &alpha_emitted.picture,
                alpha.expected_extents,
                self.limits,
            )?;
            drop(alpha_emitted);
            if planes.width != color_planes.width || planes.height != color_planes.height {
                return Err(avis_err(
                    "AVIS alpha frame dimensions do not match color frame",
                ));
            }
            let full_range = alpha
                .nclx
                .map_or(planes.bitstream_cicp.full_range, |n| n.full_range);
            (Some(planes), full_range)
        } else {
            (None, true)
        };

        let (pixels, frame_peak_nits) = self.convert_frame_planes(
            &color_planes,
            alpha_planes.as_ref(),
            alpha_full_range,
            target_w,
            target_h,
        )?;
        if frame_peak_nits.is_finite() {
            self.max_source_peak_nits = self.max_source_peak_nits.max(frame_peak_nits);
        }
        let source_peak_nits = if self.max_source_peak_nits > 0.0 {
            self.max_source_peak_nits
        } else {
            frame_peak_nits
        };

        #[expect(clippy::cast_precision_loss)] // Sample durations fit accurately in f64 ms.
        let duration_ms = (color_duration as f64) * 1_000.0 / f64::from(self.timescale);
        let delay = clamp_jxl_delay_ms(duration_ms);

        let index = self.next_index;
        self.next_index = self.next_index.saturating_add(1);
        Ok(Some(AnimationFrame {
            index,
            width: target_w,
            height: target_h,
            delay,
            source_peak_nits,
            pixels,
        }))
    }

    #[expect(clippy::too_many_lines)]
    fn convert_frame_planes(
        &mut self,
        color_planes: &DecodedPlanes,
        alpha_planes: Option<&DecodedPlanes>,
        alpha_full_range: bool,
        target_w: u32,
        target_h: u32,
    ) -> Result<(Vec<u8>, f32), DecodeError> {
        let resolved_cicp = resolve_cicp(self.container_nclx, color_planes.bitstream_cicp);
        let crop = Crop::resolve(color_planes.width, color_planes.height, self.clap);
        let color_channels = if color_planes.layout == YuvLayout::Monochrome {
            1
        } else {
            3
        };
        let total_channels = color_channels + usize::from(alpha_planes.is_some());
        let bps = if color_planes.bit_depth > 8
            || alpha_planes.is_some_and(|alpha| alpha.bit_depth > 8)
        {
            2_usize
        } else {
            1_usize
        };
        let reorder_and_tables = self
            .color_decoder
            .retained_bytes()
            .checked_add(
                self.alpha_stream
                    .as_ref()
                    .map_or(0, AlphaStreamState::retained_bytes),
            )
            .ok_or(DecodeError::SizeOverflow)?;
        let planes_bytes = color_planes
            .plane_bytes()
            .checked_add(alpha_planes.map_or(0, DecodedPlanes::plane_bytes))
            .ok_or(DecodeError::SizeOverflow)?;
        let interleaved_bytes = checked_pixel_count(crop.width, crop.height)?
            .checked_mul(total_channels)
            .and_then(|n| n.checked_mul(bps))
            .ok_or(DecodeError::SizeOverflow)?;
        let (out_w, out_h) = self
            .orientation
            .oriented_dimensions(crop.width, crop.height);
        let canonical_bytes = checked_pixel_count(out_w, out_h)?
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        let target_bytes = checked_pixel_count(target_w, target_h)?
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        let conversion_peak = conversion_peak_bytes(
            canonical_bytes,
            target_bytes,
            (target_w, target_h) != (out_w, out_h),
        )?;
        let live_before_convert = reorder_and_tables
            .checked_add(self.container_icc.as_ref().map_or(0, Vec::len))
            .and_then(|b| b.checked_add(planes_bytes))
            .and_then(|b| b.checked_add(interleaved_bytes))
            .ok_or(DecodeError::SizeOverflow)?;
        let total_peak = live_before_convert
            .checked_add(conversion_peak)
            .ok_or(DecodeError::SizeOverflow)?;
        check_memory_budget(total_peak, self.limits.memory_ceiling_bytes)?;
        let remaining_limits = DecodeLimits {
            memory_ceiling_bytes: self
                .limits
                .memory_ceiling_bytes
                .saturating_sub(live_before_convert),
        };

        let pixel_data = color_planes.region_pixels(
            crop,
            resolved_cicp,
            alpha_planes,
            alpha_full_range,
            self.alpha_clap,
        )?;
        let key = ConverterKey {
            cicp: resolved_cicp,
            clli: color_planes.clli,
            mdcv: color_planes.mdcv,
            color_channels,
        };
        if self
            .cached_converter
            .as_ref()
            .is_none_or(|(k, _)| *k != key)
        {
            let (color_spec, intensity_target) = resolve_color_and_target(
                self.container_clli,
                self.container_mdcv,
                self.container_icc
                    .as_deref()
                    .map(std::borrow::Cow::Borrowed),
                resolved_cicp,
                color_planes.clli,
                color_planes.mdcv,
                color_channels,
                |icc_len| {
                    let peak = live_before_convert
                        .checked_add(icc_len)
                        .ok_or(DecodeError::SizeOverflow)?;
                    check_memory_budget(peak, self.limits.memory_ceiling_bytes)
                },
            )?;
            let converter = FrameColorConverter::new(
                color_spec,
                self.alpha_mode,
                self.orientation,
                intensity_target,
                None,
                color_channels,
                true,
            )?;
            self.cached_converter = Some((key, converter));
        }
        let (_, converter) = self
            .cached_converter
            .as_ref()
            .expect("converter populated above");

        let pixel_slice = match &pixel_data {
            PixelData::U8 { samples, channels } => PixelSlice::U8 {
                samples,
                channels: *channels,
            },
            PixelData::U16 { samples, channels } => PixelSlice::U16 {
                samples,
                channels: *channels,
            },
            PixelData::F32 { .. } | PixelData::PlanarRgb16(_) => {
                return Err(avis_err(
                    "expected interleaved integer YUV conversion output",
                ));
            }
        };
        converter.convert_frame(
            pixel_slice,
            crop.width,
            crop.height,
            target_w,
            target_h,
            remaining_limits,
        )
    }

    pub(super) fn rewind(&mut self) {
        self.color_decoder.rewind();
        if let Some(alpha) = &mut self.alpha_stream {
            alpha.rewind();
        }
        self.finished_pass = false;
        self.next_index = 0;
    }

    pub(super) const fn discovered_frame_count(&self) -> Option<u32> {
        self.discovered_frame_count
    }
}

/// Decodes the first visible presentation-order frame (plus paired alpha if
/// present) from an `.avis` sequence for static still-image fallback when the
/// container has a `moov` sequence without a primary `meta` `pitm` item.
pub(in crate::decode::decoders) fn decode_avis_first_frame_planes(
    bytes: &[u8],
    sequence: &mut AvisSequence,
    limits: DecodeLimits,
) -> Result<(DecodedPlanes, Option<DecodedPlanes>), DecodeError> {
    if sequence.color_track.samples.is_empty() {
        return Err(avis_err("AVIS sequence contains no samples"));
    }
    // The profiles and the samples of the tracks are in memory beside everything that is
    // decoded. A decoder takes over the samples of its track and counts them itself.
    let reserved_bytes = |sequence: &AvisSequence| {
        let held_bytes = sequence.held_bytes();
        let required = bytes.len().checked_add(held_bytes);
        required.ok_or(DecodeError::SizeOverflow)
    };
    check_memory_budget(reserved_bytes(sequence)?, limits.memory_ceiling_bytes)?;
    let mut owned = Vec::new();
    owned
        .try_reserve_exact(bytes.len())
        .map_err(|source| DecodeError::ScratchAllocation {
            required: bytes.len(),
            source,
        })?;
    owned.extend_from_slice(bytes);
    let shared_bytes = Arc::new(owned);
    let threads = u32::try_from(rayon::current_num_threads().clamp(1, 8)).unwrap_or(1);
    let expected_extents = sequence.color_track.expected_extents();
    let color_timescale = sequence.color_track.timescale;
    let color_samples = std::mem::take(&mut sequence.color_track.samples);
    let reserved = reserved_bytes(sequence)?;
    let mut color_decoder = TrackDecoder::new(
        Arc::clone(&shared_bytes),
        color_samples,
        reserved,
        limits,
        threads,
        1,
    )?;
    let color_emitted = color_decoder
        .next_picture(reserved)?
        .ok_or_else(|| avis_err("AVIS sequence produced no visible frames"))?;
    let color_planes = extract_picture_planes(&color_emitted.picture, expected_extents, limits)?;
    let color_pts = color_emitted.pts;
    drop(color_emitted);
    drop(color_decoder);

    let alpha_track = sequence.alpha_track.as_mut();
    let alpha_samples = alpha_track.map(|track| std::mem::take(&mut track.samples));
    let reserved = reserved_bytes(sequence)?
        .checked_add(color_planes.plane_bytes())
        .ok_or(DecodeError::SizeOverflow)?;
    let alpha_track = sequence.alpha_track.as_ref();
    let alpha_planes = if let (Some(alpha_track), Some(samples)) = (alpha_track, alpha_samples) {
        let alpha_extents = if alpha_track.clap.is_some() {
            alpha_track.expected_extents()
        } else {
            expected_extents.or_else(|| alpha_track.expected_extents())
        };
        let alpha_decoder = TrackDecoder::new(
            Arc::clone(&shared_bytes),
            samples,
            reserved,
            limits,
            threads,
            1,
        )?;
        let mut alpha_state = AlphaStreamState {
            decoder: alpha_decoder,
            timescale: alpha_track.timescale,
            nclx: alpha_track.nclx,
            expected_extents: alpha_extents,
            held: None,
        };
        let alpha_emitted = alpha_state.pair_for_color(color_pts, color_timescale, reserved)?;
        let planes = extract_picture_planes(&alpha_emitted.picture, alpha_extents, limits)?;
        if planes.width != color_planes.width || planes.height != color_planes.height {
            return Err(avis_err(
                "AVIS alpha frame dimensions do not match color frame",
            ));
        }
        Some(planes)
    } else {
        None
    };

    Ok((color_planes, alpha_planes))
}

/// Lets dav1d decode the next frame while Candela converts the current one.
///
/// The second frame context took less memory than `required_bytes` in 8-bit,
/// 10-bit and alpha sequences, so it is used only if the limit holds twice that.
/// More threads or a longer delay were not faster.
fn frame_delay(threads: u32, required_bytes: usize, limits: DecodeLimits) -> u32 {
    if threads > 1 && required_bytes <= limits.memory_ceiling_bytes / 2 {
        2
    } else {
        1
    }
}

#[expect(clippy::too_many_arguments)]
fn precheck_sequence_memory(
    color_track: &AvisTrack,
    crop_w: u32,
    crop_h: u32,
    out_w: u32,
    out_h: u32,
    has_alpha: bool,
    alpha_samples: usize,
    limits: DecodeLimits,
) -> Result<usize, DecodeError> {
    let high_bit_depth = color_track.av1_config.is_some_and(|cfg| cfg.bit_depth > 8);
    let bps = if high_bit_depth { 2_usize } else { 1_usize };
    let channels = if has_alpha { 4_usize } else { 3_usize };
    let yuv_bytes = checked_pixel_count(color_track.width, color_track.height)?
        .checked_mul(channels)
        .and_then(|v| v.checked_mul(bps))
        .ok_or(DecodeError::SizeOverflow)?;
    let interleaved_bytes = checked_pixel_count(crop_w, crop_h)?
        .checked_mul(channels)
        .and_then(|v| v.checked_mul(bps))
        .ok_or(DecodeError::SizeOverflow)?;
    let canonical_bytes = checked_pixel_count(out_w, out_h)?
        .checked_mul(CANONICAL_BYTES_PER_PIXEL)
        .ok_or(DecodeError::SizeOverflow)?;
    let suffix_bytes = color_track
        .samples
        .len()
        .checked_add(alpha_samples)
        .and_then(|n| n.checked_mul(size_of::<i64>()))
        .ok_or(DecodeError::SizeOverflow)?;
    let required = yuv_bytes
        .checked_add(interleaved_bytes)
        .and_then(|b| b.checked_add(canonical_bytes.checked_mul(2)?))
        .and_then(|b| b.checked_add(suffix_bytes))
        .ok_or(DecodeError::SizeOverflow)?;
    check_memory_budget(required, limits.memory_ceiling_bytes)?;
    Ok(required)
}

fn map_dav1d_error(error: Dav1dError, limits: DecodeLimits) -> DecodeError {
    match error {
        Dav1dError::NotEnoughMemory => DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        },
        other => DecodeError::Decoder(Box::new(other)),
    }
}

fn avis_err(message: impl Into<String>) -> DecodeError {
    DecodeError::Decoder(Box::new(io::Error::new(
        io::ErrorKind::InvalidData,
        message.into(),
    )))
}

#[cfg(test)]
mod tests {
    use super::{DecodeLimits, frame_delay};

    #[test]
    fn frame_threading_needs_threads_and_twice_the_memory() {
        let limits = DecodeLimits {
            memory_ceiling_bytes: 1_000,
        };
        assert_eq!(frame_delay(4, 500, limits), 2);
        assert_eq!(frame_delay(4, 501, limits), 1);
        assert_eq!(frame_delay(1, 500, limits), 1);
    }
}
