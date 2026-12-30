//! Image-session state machine for selection, decode completion, cache reuse,
//! folder navigation, and neighbor prefetch. This module returns narrow effects
//! to the application coordinator and never owns Winit windows or GPU state.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use xl_view::decode::{
    DecodeCompletion, DecodeCoordinator, DecodeError, DecodePurpose, DecodeQueueDisposition,
    DecodedImage, ImageKey, Rendition,
};
use xl_view::units::milliseconds;

use super::clipboard::{CopySource, PastedImage};
use super::decoded_cache::{CachedDecodedImage, DecodedImageCache};
use super::files::{ImageFile, file_name, io_failure_reason, open_failure};
use super::folder::{
    FolderDirection, FolderPosition, FolderReadError, FolderScope, FolderTarget, NeighborPaths,
};
use super::info::{DecodeTiming, LoadedImageSummary};
use crate::ui::{Notice, Progress};

const PREFETCH_DELAY: Duration = Duration::from_millis(250);

trait DecodeQueue {
    fn request_demand(
        &self,
        path: PathBuf,
        key: ImageKey,
        selection_generation: u64,
    ) -> DecodeQueueDisposition;

    fn request_prefetch(
        &self,
        path: PathBuf,
        key: ImageKey,
        prefetch_generation: u64,
        maximum_retained_bytes: u64,
    ) -> DecodeQueueDisposition;

    fn cancel_queued(&self);
    fn contains(&self, key: &ImageKey) -> bool;
    fn set_rendition(&self, rendition: Rendition);
    fn shutdown(&mut self);
}

impl DecodeQueue for DecodeCoordinator {
    fn request_demand(
        &self,
        path: PathBuf,
        key: ImageKey,
        selection_generation: u64,
    ) -> DecodeQueueDisposition {
        DecodeCoordinator::request_demand(self, path, key, selection_generation)
    }

    fn request_prefetch(
        &self,
        path: PathBuf,
        key: ImageKey,
        prefetch_generation: u64,
        maximum_retained_bytes: u64,
    ) -> DecodeQueueDisposition {
        DecodeCoordinator::request_prefetch(
            self,
            path,
            key,
            prefetch_generation,
            maximum_retained_bytes,
        )
    }

    fn cancel_queued(&self) {
        DecodeCoordinator::cancel_queued(self);
    }

    fn contains(&self, key: &ImageKey) -> bool {
        DecodeCoordinator::contains(self, key)
    }

    fn set_rendition(&self, rendition: Rendition) {
        DecodeCoordinator::set_rendition(self, rendition);
    }

    fn shutdown(&mut self) {
        DecodeCoordinator::shutdown(self);
    }
}

/// Owns non-GPU state for one committed image and at most one pending open.
///
/// `current_key`, `current_path`, and `loaded_image` describe the same image
/// and change together only in `commit_install`. `decoded_image` optionally
/// retains that image until a GPU becomes available. `pending_open` is the
/// authoritative in-flight selection. Selection, navigation, and prefetch
/// generations independently invalidate their corresponding asynchronous
/// results, while `current_image_presentation` belongs to the committed image.
///
/// A pasted image has no file. It sets `loaded_image` without a key and a path,
/// so everything that needs the file does nothing.
///
/// Gain map files show their SDR image until the display is known to be
/// HDR. `rendition` follows the display, and a shown image of the other
/// rendition is decoded again and swapped in place.
pub(super) struct ImageSession {
    current_key: Option<ImageKey>,
    current_image_presentation: ImagePresentationState,
    current_path: Option<PathBuf>,
    decoded_cache: DecodedImageCache,
    decode_queue: Box<dyn DecodeQueue>,
    decoded_image: Option<Arc<DecodedImage>>,
    /// Set once the file of the shown image was deleted.
    deleted: Option<DeletedImage>,
    loaded_image: Option<LoadedImageSummary>,
    navigation_generation: u64,
    /// The file that navigation chose last, until an image is installed. The
    /// next step continues from it. So quick steps add up, and a file that
    /// fails to open does not block the files behind it.
    navigation_path: Option<PathBuf>,
    pending_open: Option<ImageOpenContext>,
    prefetch_generation: u64,
    prefetch_plan: Option<PrefetchPlan>,
    /// Reloads and deletions with potentially stale reads in flight.
    reloads: Vec<Reload>,
    rendition: Rendition,
    /// Stops retrying a swap of the shown image after it failed once.
    rendition_swap_failed: bool,
    /// What navigation goes through from `navigation_path` or `current_path`.
    ///
    /// INVARIANT: it changes only together with where navigation starts. A dropped file
    /// that fails to open, or that is still opening, leaves a selection as it is
    /// (`a_selection_ends_only_when_another_image_is_shown`), also while no image is
    /// shown, unless no file is left to start from
    /// (`a_failed_open_keeps_a_selection_that_shows_nothing`). But while an image is
    /// shown, the next step then starts from it again, even if navigation had moved on to
    /// a file that failed or is still opening.
    scope: FolderScope,
    /// What a folder search that is still running looks for, and when it began.
    searching: Option<(FolderTarget, Instant)>,
    selection_generation: u64,
    /// Share pixels with the GPU state so copies still work after cache eviction.
    shown_pixels: Option<CopySource>,
    /// Waits here until the UI takes it.
    notice: Option<Notice>,
}

/// Request identity that moves through selection, decoding, and GPU install.
///
/// A single value remains authoritative for stale-generation checks, moves
/// intact into `PendingImageInstall`, and is destructured only after the GPU
/// installation succeeds.
#[derive(Debug)]
struct ImageOpenContext {
    generation: u64,
    key: ImageKey,
    path: PathBuf,
    started: Instant,
    direction: Option<FolderDirection>,
    /// What navigation goes through once the image is shown. `None` keeps it.
    scope: Option<FolderScope>,
    /// Replaces the shown image with its other gain map rendition.
    rendition_swap: bool,
}

/// A deleted image stays visible until replacement or closure.
#[derive(Clone, Debug, Eq, PartialEq)]
enum DeletedImage {
    /// Retry successor lookup if user navigation fails.
    Shown,
    /// Look up or open the successor. Failure leaves no image to show.
    Replacing(Option<PathBuf>),
    /// Look up another successor, because this one was gone when it was opened.
    ///
    /// INVARIANT: a folder can list a file whose metadata cannot be read, such as on a
    /// broken mount. Finding it again ends the search, or it would never end
    /// (`a_listed_successor_that_is_never_there_closes_the_deleted_image`).
    Retrying(PathBuf),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum LeaveDeleted {
    OpenSuccessor,
    Close,
}

/// Tells decodes that read a file before its reload or deletion from those
/// after it.
#[derive(Debug)]
struct Reload {
    key: ImageKey,
    /// First selection generation that must see the reload or deletion.
    generation: u64,
    /// A running decode can inherit a later demand for the same key, including the reload.
    running: bool,
}

#[derive(Debug)]
pub(super) struct PendingPresentation {
    pub(super) cache_hit: bool,
    pub(super) decode_time: Duration,
    pub(super) direction: Option<FolderDirection>,
    pub(super) generation: u64,
    pub(super) height: u32,
    pub(super) rendition_swap: bool,
    pub(super) started: Instant,
    pub(super) width: u32,
}

impl PendingPresentation {
    pub(super) const fn request_kind(&self) -> &'static str {
        request_kind(self.direction, self.rendition_swap)
    }
}

const fn request_kind(direction: Option<FolderDirection>, rendition_swap: bool) -> &'static str {
    match direction {
        _ if rendition_swap => "rendition swap",
        Some(FolderDirection::Previous) => "previous-image navigation",
        Some(FolderDirection::Next) => "next-image navigation",
        None => "image open",
    }
}

#[derive(Debug)]
struct PrefetchPlan {
    generation: u64,
    anchor_key: ImageKey,
    anchor_path: PathBuf,
    deadline: Option<Instant>,
    direction: Option<FolderDirection>,
    remaining: VecDeque<PathBuf>,
    protected: Vec<ImageKey>,
}

#[derive(Debug)]
struct PrefetchCandidate {
    path: PathBuf,
    generation: u64,
    protected: Vec<ImageKey>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PrefetchStep {
    Continue,
    Stop,
}

impl PrefetchPlan {
    fn pop_candidate(&mut self) -> Option<PrefetchCandidate> {
        let path = self.remaining.pop_front()?;
        Some(PrefetchCandidate {
            path,
            generation: self.generation,
            protected: self.protected.clone(),
        })
    }
}

/// First-presentation status for the installed image.
///
/// `Pending(None)` means presentation has not completed but its timing was
/// deliberately canceled, for example during replacement or shutdown.
#[derive(Debug)]
enum ImagePresentationState {
    Pending(Option<PendingPresentation>),
    Presented,
}

pub(super) struct PendingImageInstall {
    cached: CachedDecodedImage,
    context: ImageOpenContext,
    cache_hit: bool,
}

impl PendingImageInstall {
    pub(super) fn image(&self) -> &Arc<DecodedImage> {
        &self.cached.image
    }

    pub(super) fn path(&self) -> &Path {
        &self.context.path
    }

    /// The decoded file.
    pub(super) fn file(&self) -> ImageFile {
        ImageFile::from_key(&self.context.path, &self.context.key)
    }

    pub(super) fn direction(&self) -> Option<FolderDirection> {
        self.context.direction
    }

    /// Whether navigation goes through other images once this one is shown.
    pub(super) fn changes_scope(&self, session: &ImageSession) -> bool {
        let scope = self.context.scope.as_ref();
        scope.is_some_and(|scope| *scope != session.scope)
    }

    pub(super) const fn generation(&self) -> u64 {
        self.context.generation
    }

    /// A rendition swap shows the same picture, so zoom and pan carry over.
    pub(super) const fn preserves_view(&self) -> bool {
        self.context.rendition_swap
    }
}

pub(super) enum DecodeEffect {
    Install(PendingImageInstall),
    StatusChanged,
    None,
}

pub(super) struct NavigationRequest {
    pub(super) generation: u64,
    pub(super) target: FolderTarget,
    pub(super) source_path: PathBuf,
    pub(super) scope: FolderScope,
}

pub(super) enum NavigationEffect {
    Select {
        position: FolderPosition,
        direction: FolderDirection,
    },
    StatusChanged,
    None,
}

pub(super) struct NeighborLookupRequest {
    pub(super) generation: u64,
    pub(super) anchor_key: ImageKey,
    pub(super) anchor_path: PathBuf,
    pub(super) scope: FolderScope,
}

impl ImageSession {
    /// `rendition` applies until [`Self::sync_rendition`] reports the display's.
    pub(super) fn new(
        maximum_cache_bytes: u64,
        decode_coordinator: DecodeCoordinator,
        rendition: Rendition,
    ) -> Self {
        let mut session = Self::with_decode_queue(maximum_cache_bytes, decode_coordinator);
        // Set unconditionally, so the decoder's own default never matters.
        session.rendition = rendition;
        session.decode_queue.set_rendition(rendition);
        session
    }

    fn with_decode_queue(
        maximum_cache_bytes: u64,
        decode_queue: impl DecodeQueue + 'static,
    ) -> Self {
        Self {
            current_key: None,
            current_image_presentation: ImagePresentationState::Pending(None),
            current_path: None,
            decoded_cache: DecodedImageCache::new(maximum_cache_bytes),
            decode_queue: Box::new(decode_queue),
            decoded_image: None,
            deleted: None,
            loaded_image: None,
            navigation_generation: 0,
            navigation_path: None,
            pending_open: None,
            prefetch_generation: 0,
            prefetch_plan: None,
            reloads: Vec::new(),
            rendition: Rendition::Sdr,
            rendition_swap_failed: false,
            scope: FolderScope::Folder,
            searching: None,
            selection_generation: 0,
            shown_pixels: None,
            notice: None,
        }
    }

    /// Follows the rendition the display needs, and decodes the shown image
    /// again when it does not match.
    pub(super) fn sync_rendition(&mut self, rendition: Rendition) {
        if rendition != self.rendition {
            self.rendition = rendition;
            self.rendition_swap_failed = false;
            self.decode_queue.set_rendition(rendition);
            self.decoded_cache.evict_other_renditions(rendition);
            // Prefetch the evicted neighbors again. A pending open or swap
            // starts its own plan when it is installed.
            if self.pending_open.is_none()
                && let (Some(key), Some(path)) =
                    (self.current_key.clone(), self.current_path.clone())
            {
                self.schedule_neighbor_prefetch(key, path, None);
            }
        }
        self.swap_current_rendition();
    }

    fn swap_current_rendition(&mut self) {
        // Checked on every redraw, so the common case must stay cheap.
        if !self.shown_image_differs_for(self.rendition)
            || self.pending_open.is_some()
            || self.rendition_swap_failed
            || self.deleted.is_some()
        {
            return;
        }
        let (Some(key), Some(path)) = (self.current_key.clone(), self.current_path.clone()) else {
            return;
        };
        self.selection_generation = self.selection_generation.wrapping_add(1);
        let generation = self.selection_generation;
        let disposition = self
            .decode_queue
            .request_demand(path.clone(), key.clone(), generation);
        tracing::debug!(
            path = %path.display(),
            purpose = "demand",
            selection_generation = generation,
            rendition = ?self.rendition,
            ?disposition,
            "queued rendition swap"
        );
        self.pending_open = Some(ImageOpenContext {
            generation,
            key,
            path,
            started: Instant::now(),
            direction: None,
            scope: None,
            rendition_swap: true,
        });
    }

    fn shown_image_differs_for(&self, rendition: Rendition) -> bool {
        self.loaded_image
            .as_ref()
            .and_then(|image| image.gain_map)
            .is_some_and(|status| status.differs_for(rendition))
    }

    /// Whether the HDR image of a gain map file is shown, which also has an SDR one.
    pub(super) fn shows_hdr_rendition(&self) -> bool {
        self.shown_image_differs_for(Rendition::Sdr)
    }

    /// Returns the image if it is cached and ready to install. Otherwise it is
    /// being decoded, or a notice says why it cannot be opened.
    pub(super) fn select_path(
        &mut self,
        path: PathBuf,
        direction: Option<FolderDirection>,
    ) -> Option<PendingImageInstall> {
        let scope = direction.is_none().then_some(FolderScope::Folder);
        self.open(path, direction, scope, false)
    }

    /// Like [`Self::select_path`] without a direction, but navigation then goes
    /// through `scope`.
    pub(super) fn select_in_scope(
        &mut self,
        path: PathBuf,
        scope: FolderScope,
    ) -> Option<PendingImageInstall> {
        self.open(path, None, Some(scope), false)
    }

    /// Bypass cached pixels even if the file's size and timestamp match.
    pub(super) fn reload(&mut self) -> Option<PathBuf> {
        let path = self.current_path.clone()?;
        // The folder stays the same, so its other decoded images are kept.
        let cached = self.open(path.clone(), Some(FolderDirection::Next), None, true);
        debug_assert!(cached.is_none(), "the image was just evicted");
        Some(path)
    }

    fn open(
        &mut self,
        path: PathBuf,
        direction: Option<FolderDirection>,
        scope: Option<FolderScope>,
        reload: bool,
    ) -> Option<PendingImageInstall> {
        self.navigation_generation = self.navigation_generation.wrapping_add(1);
        self.searching = None;
        if let Some(deleted) = self.deleted.as_mut()
            && *deleted != DeletedImage::Replacing(Some(path.clone()))
        {
            *deleted = DeletedImage::Shown;
        }
        // Any other file, such as a dropped one, moves navigation only once it
        // is shown. Without a shown image it is the only place to start from,
        // unless navigation can still go on in a selection.
        let nothing_shown = self.current_path.is_none() && self.loaded_image.is_none();
        let selection_goes_on = nothing_shown
            && direction.is_none()
            && matches!(self.scope, FolderScope::Selection(_))
            && self
                .navigation_path
                .as_ref()
                .is_some_and(|path| path.is_file());
        if !selection_goes_on {
            self.navigation_path = (direction.is_some() || nothing_shown).then(|| path.clone());
            if nothing_shown && let Some(scope) = &scope {
                self.scope = scope.clone();
            }
        }
        self.cancel_pending_presentation();
        self.selection_generation = self.selection_generation.wrapping_add(1);
        self.prefetch_generation = self.prefetch_generation.wrapping_add(1);
        self.prefetch_plan = None;
        self.decode_queue.cancel_queued();
        let generation = self.selection_generation;
        let started = Instant::now();
        // Invalidate old reads even if looking up the new key fails.
        if reload && let Some(key) = self.current_key.clone() {
            // Queued work was canceled above, so this one is running.
            let running = self.decode_queue.contains(&key);
            self.invalidate_decodes(key, generation, running);
        }
        let key = match ImageKey::from_path(&path) {
            Ok(key) => key,
            Err(error) => {
                tracing::warn!(
                    path = %path.display(),
                    purpose = "demand",
                    selection_generation = generation,
                    direction = ?direction,
                    %error,
                    "failed to identify image source"
                );
                let reason = decode_failure_reason(&error);
                self.notify(Notice::error(open_failure(&path, &reason)));
                self.pending_open = None;
                return None;
            }
        };
        if reload {
            // A symbolic link may lead to another file by now.
            self.decoded_cache.evict_path(&key.normalized_path);
        }
        let context = ImageOpenContext {
            generation,
            key: key.clone(),
            path: path.clone(),
            started,
            direction,
            scope,
            rendition_swap: false,
        };
        // An image cached for another display's rendition is decoded again.
        if let Some(image) = self
            .decoded_cache
            .get(&key)
            .filter(|cached| !cached.differs_for(self.rendition))
        {
            tracing::debug!(
                path = %path.display(),
                purpose = "demand",
                selection_generation = generation,
                direction = ?direction,
                "decoded image cache hit"
            );
            self.pending_open = None;
            Some(PendingImageInstall {
                cached: image,
                context,
                cache_hit: true,
            })
        } else {
            let disposition = self
                .decode_queue
                .request_demand(path, key.clone(), generation);
            if reload {
                // Only a running decode can be promoted here, as above.
                let running = disposition == DecodeQueueDisposition::Promoted;
                self.invalidate_decodes(key, generation, running);
            }
            tracing::debug!(
                path = %context.path.display(),
                purpose = "demand",
                selection_generation = generation,
                direction = ?direction,
                ?disposition,
                "queued image demand"
            );
            self.pending_open = Some(context);
            None
        }
    }

    /// Disable deletion during an open because the intended target is ambiguous.
    pub(super) fn deletable_file(&self) -> Option<(PathBuf, ImageKey)> {
        if self.is_opening() || self.deleted.is_some() {
            return None;
        }
        self.current_path.clone().zip(self.current_key.clone())
    }

    /// The displayed image can outlive its file.
    pub(super) const fn shows_deleted_image(&self) -> bool {
        self.deleted.is_some()
    }

    /// Prevent pending work from restoring a deleted file. [`Self::leave_deleted_image`]
    /// handles replacement if the file is still on screen.
    pub(super) fn forget_deleted(&mut self, path: &Path, key: &ImageKey) {
        if self.navigation_path.as_deref() == Some(path) {
            self.navigation_path = None;
        }
        if self
            .pending_open
            .as_ref()
            .is_some_and(|open| open.path == path)
        {
            self.pending_open = None;
        }
        let is_successor = matches!(
            &self.deleted,
            Some(DeletedImage::Replacing(Some(successor)) | DeletedImage::Retrying(successor))
                if successor == path
        );
        // A deleted successor needs one itself.
        if is_successor || self.current_path.as_deref() == Some(path) {
            self.deleted = Some(DeletedImage::Shown);
        }
        // Rebuild the plan so a late preload cannot restore the deleted neighbor.
        let direction = self.prefetch_plan.as_ref().and_then(|plan| plan.direction);
        self.prefetch_generation = self.prefetch_generation.wrapping_add(1);
        self.prefetch_plan = None;
        if self.pending_open.is_none() {
            self.decode_queue.cancel_queued();
            if self.deleted.is_none()
                && let (Some(key), Some(path)) =
                    (self.current_key.clone(), self.current_path.clone())
            {
                self.schedule_neighbor_prefetch(key, path, direction);
            }
        }
        self.selection_generation = self.selection_generation.wrapping_add(1);
        let running = self.decode_queue.contains(key);
        self.invalidate_decodes(key.clone(), self.selection_generation, running);
    }

    /// Wait for other opens, then try the deleted image's successor or close the image.
    pub(super) fn leave_deleted_image(&mut self) -> Option<LeaveDeleted> {
        if self.is_opening() {
            return None;
        }
        let next = match self.deleted.as_ref()? {
            DeletedImage::Shown => DeletedImage::Replacing(None),
            // A successor may be gone before its own deletion is reported.
            DeletedImage::Replacing(Some(successor)) if !successor.is_file() => {
                DeletedImage::Retrying(successor.clone())
            }
            DeletedImage::Replacing(_) | DeletedImage::Retrying(_) => {
                return Some(LeaveDeleted::Close);
            }
        };
        self.deleted = Some(next);
        Some(LeaveDeleted::OpenSuccessor)
    }

    /// Suspend successor lookup during a user open and retry if it fails.
    /// Return whether a search was running.
    pub(super) fn cancel_successor_search(&mut self) -> bool {
        if self.search_target() != Some(FolderTarget::Successor) {
            return false;
        }
        self.searching = None;
        self.navigation_generation = self.navigation_generation.wrapping_add(1);
        self.deleted = Some(DeletedImage::Shown);
        true
    }

    /// Keep the failed file as the navigation origin after clearing the image.
    pub(super) fn close_image(&mut self) {
        self.current_key = None;
        self.current_path = None;
        self.current_image_presentation = ImagePresentationState::Pending(None);
        self.decoded_image = None;
        self.deleted = None;
        self.loaded_image = None;
        self.shown_pixels = None;
        self.prefetch_generation = self.prefetch_generation.wrapping_add(1);
        self.prefetch_plan = None;
        self.rendition_swap_failed = false;
    }

    /// Gives up the image that is being opened. The shown one stays.
    pub(super) fn cancel_open(&mut self) {
        self.pending_open = None;
        self.decode_queue.cancel_queued();
    }

    /// Pasted images have no folder and take precedence over pending opens.
    pub(super) fn commit_pasted(&mut self, pasted: &PastedImage) {
        self.close_image();
        self.navigation_path = None;
        self.scope = FolderScope::Folder;
        self.navigation_generation = self.navigation_generation.wrapping_add(1);
        self.searching = None;
        self.selection_generation = self.selection_generation.wrapping_add(1);
        self.pending_open = None;
        self.decode_queue.cancel_queued();
        self.decoded_cache.clear();
        self.shown_pixels = Some(CopySource::from_image(&pasted.image));
        self.loaded_image = Some(LoadedImageSummary::from_pasted(
            pasted.encoded_bytes,
            &pasted.image,
            pasted.decode_time,
        ));
    }

    pub(super) fn search_target(&self) -> Option<FolderTarget> {
        self.searching.map(|(target, _)| target)
    }

    /// Evict the file and reject decodes that read it before `generation`.
    fn invalidate_decodes(&mut self, key: ImageKey, generation: u64, running: bool) {
        self.decoded_cache.evict_path(&key.normalized_path);
        self.reloads.retain(|reload| reload.key != key);
        self.reloads.push(Reload {
            key,
            generation,
            running,
        });
    }

    /// INVARIANT: A stale read can inherit the reload generation. Only the first result can do
    /// so because reads finish in order (`a_decode_that_was_running_before_a_reload_is_not_its_result`).
    fn is_outdated(&mut self, key: &ImageKey, selection_generation: u64) -> bool {
        let stale = self.reloads.iter().any(|reload| {
            reload.key.normalized_path == key.normalized_path
                && (selection_generation < reload.generation
                    || reload.running && reload.key == *key)
        });
        self.reloads
            .retain(|reload| reload.generation > selection_generation);
        stale
    }

    /// Retry the pending open after discarding a stale decode.
    fn decode_pending_again(&mut self) {
        let Some(context) = self.pending_open.as_mut() else {
            return;
        };
        // INVARIANT: A file deleted by another path leaves its open pending with a generation
        // from before the deletion. Kept, it would outdate every retry, without end
        // (`a_file_deleted_by_another_path_while_it_opens_is_not_decoded_forever`).
        context.generation = self.selection_generation;
        // If the file is gone, decoding reports it.
        if let Ok(key) = ImageKey::from_path(&context.path) {
            context.key = key;
        }
        let disposition = self.decode_queue.request_demand(
            context.path.clone(),
            context.key.clone(),
            context.generation,
        );
        tracing::debug!(
            path = %context.path.display(),
            purpose = "demand",
            selection_generation = context.generation,
            ?disposition,
            "decoding again, because the file was read too early"
        );
    }

    /// Pairs a decoded image with the pending open it completes.
    fn prepare_current_install(
        &mut self,
        cached: CachedDecodedImage,
    ) -> Option<PendingImageInstall> {
        Some(PendingImageInstall {
            cached,
            context: self.pending_open.take()?,
            cache_hit: false,
        })
    }

    pub(super) fn commit_install(
        &mut self,
        install: PendingImageInstall,
        retain_decoded_image: bool,
    ) {
        let PendingImageInstall {
            cached,
            context,
            cache_hit,
        } = install;
        let ImageOpenContext {
            generation,
            key,
            path,
            started,
            direction,
            scope,
            rendition_swap,
        } = context;
        let decode_time = cached.decode_time;
        let dimensions = (cached.image.width, cached.image.height);
        let decode_timing = if cache_hit {
            DecodeTiming::CacheHit(decode_time)
        } else {
            DecodeTiming::Measured(decode_time)
        };
        // The key holds the size of the file that was decoded. Decoding checks
        // that the file still has that size.
        let summary =
            LoadedImageSummary::from_decoded(&path, key.source_len, &cached.image, decode_timing);
        let decoded_image = retain_decoded_image.then(|| Arc::clone(&cached.image));
        tracing::info!(
            path = %path.display(),
            purpose = "demand",
            request = request_kind(direction, rendition_swap),
            selection_generation = generation,
            cache_hit,
            width = dimensions.0,
            height = dimensions.1,
            decode_ms = milliseconds(decode_time),
            install_ready_ms = milliseconds(started.elapsed()),
            ?direction,
            "image installation completed"
        );
        // A swap replaces the shown image's own entry and keeps its neighbors.
        if direction.is_none() && !rendition_swap {
            self.decoded_cache.clear();
        }
        self.shown_pixels = Some(CopySource::from_image(&cached.image));
        self.decoded_cache.commit_current(key.clone(), cached);
        self.current_key = Some(key.clone());
        self.current_path = Some(path.clone());
        self.navigation_path = None;
        if let Some(scope) = scope.filter(|scope| *scope != self.scope) {
            self.scope = scope;
            // INVARIANT: a search that is still running goes through the old scope, so its
            // result has no place in the new one
            // (`a_search_in_a_selection_that_ended_opens_nothing`).
            self.navigation_generation = self.navigation_generation.wrapping_add(1);
            self.searching = None;
        }
        self.loaded_image = Some(summary);
        self.deleted = None;
        self.rendition_swap_failed = false;
        self.current_image_presentation =
            ImagePresentationState::Pending(Some(PendingPresentation {
                cache_hit,
                decode_time,
                direction,
                generation,
                height: dimensions.1,
                rendition_swap,
                started,
                width: dimensions.0,
            }));
        self.decoded_image = decoded_image;
        self.schedule_neighbor_prefetch(key, path, direction);
    }

    /// The caller logs the GPU error. It is too technical for the toast.
    pub(super) fn reject_install(&mut self, install: &PendingImageInstall) {
        if install.context.rendition_swap {
            self.fail_rendition_swap(install.path());
        } else {
            self.notify(Notice::error(format!(
                "Failed to display {}",
                file_name(install.path())
            )));
        }
        self.cancel_pending_presentation();
    }

    /// The shown image stays, in the rendition for the previous display. No
    /// swap is tried again until the display changes.
    fn fail_rendition_swap(&mut self, path: &Path) {
        self.rendition_swap_failed = true;
        self.notify(Notice::error(format!(
            "Failed to update {} for this display",
            file_name(path)
        )));
    }

    /// Starts a plan for the image just installed. Every plan gets its own
    /// generation, even for the same image after a rendition swap, so the
    /// replaced plan's prefetches can never advance or end this one. Its
    /// queued prefetches are canceled and a running one's result is
    /// discarded, as after navigation.
    fn schedule_neighbor_prefetch(
        &mut self,
        anchor_key: ImageKey,
        anchor_path: PathBuf,
        direction: Option<FolderDirection>,
    ) {
        self.prefetch_generation = self.prefetch_generation.wrapping_add(1);
        self.decode_queue.cancel_queued();
        if self.decoded_cache.available_for_prefetch(&[]) == 0 {
            self.prefetch_plan = None;
            return;
        }
        self.prefetch_plan = Some(PrefetchPlan {
            generation: self.prefetch_generation,
            anchor_key,
            anchor_path,
            deadline: Some(Instant::now() + PREFETCH_DELAY),
            direction,
            remaining: VecDeque::new(),
            protected: Vec::new(),
        });
    }

    /// When the plan looks up its neighbors. A pending open or swap starts
    /// its own plan when it is installed, so a lookup before that would only
    /// queue prefetches that are then canceled or discarded.
    pub(super) fn prefetch_deadline(&self) -> Option<Instant> {
        if self.pending_open.is_some() {
            return None;
        }
        self.prefetch_plan.as_ref().and_then(|plan| plan.deadline)
    }

    pub(super) fn begin_neighbor_lookup(&mut self) -> Option<NeighborLookupRequest> {
        self.prefetch_deadline()?;
        let plan = self.prefetch_plan.as_mut()?;
        plan.deadline = None;
        Some(NeighborLookupRequest {
            generation: plan.generation,
            anchor_key: plan.anchor_key.clone(),
            anchor_path: plan.anchor_path.clone(),
            scope: self.scope.clone(),
        })
    }

    pub(super) fn neighbor_lookup_start_failed(
        &mut self,
        request: &NeighborLookupRequest,
        error: &impl std::fmt::Display,
    ) {
        tracing::warn!(
            path = %request.anchor_path.display(),
            purpose = "prefetch",
            prefetch_generation = request.generation,
            %error,
            "failed to start neighboring-image lookup"
        );
        if self.prefetch_plan.as_ref().is_some_and(|plan| {
            plan.generation == request.generation && plan.anchor_key == request.anchor_key
        }) {
            self.prefetch_plan = None;
        }
    }

    pub(super) fn handle_neighbor_paths(
        &mut self,
        generation: u64,
        anchor_key: &ImageKey,
        result: Result<NeighborPaths, FolderReadError>,
    ) {
        let Some(plan) = self.prefetch_plan.as_mut() else {
            return;
        };
        if plan.generation != generation
            || &plan.anchor_key != anchor_key
            || self.current_key.as_ref() != Some(anchor_key)
        {
            return;
        }
        let neighbors = match result {
            Ok(neighbors) => neighbors,
            Err(error) => {
                tracing::debug!(
                    path = %plan.anchor_path.display(),
                    purpose = "prefetch",
                    prefetch_generation = generation,
                    %error,
                    "failed to inspect neighboring images"
                );
                self.prefetch_plan = None;
                return;
            }
        };
        plan.remaining = ordered_neighbor_paths(neighbors, plan.direction)
            .into_iter()
            .flatten()
            .collect();
        self.queue_next_neighbor_prefetch();
    }

    fn queue_next_neighbor_prefetch(&mut self) {
        loop {
            let Some(candidate) = self
                .prefetch_plan
                .as_mut()
                .and_then(PrefetchPlan::pop_candidate)
            else {
                self.prefetch_plan = None;
                return;
            };
            if self.queue_neighbor_prefetch_candidate(candidate) == PrefetchStep::Stop {
                return;
            }
        }
    }

    fn queue_neighbor_prefetch_candidate(&mut self, candidate: PrefetchCandidate) -> PrefetchStep {
        let PrefetchCandidate {
            path,
            generation,
            protected,
        } = candidate;
        let key = match ImageKey::from_path(&path) {
            Ok(key) => key,
            Err(error) => {
                tracing::debug!(path = %path.display(), %error, "failed to identify prefetch source");
                return PrefetchStep::Continue;
            }
        };
        if self.current_key.as_ref() == Some(&key) {
            return PrefetchStep::Continue;
        }
        if self.decoded_cache.contains(&key) {
            if let Some(plan) = self.prefetch_plan.as_mut() {
                plan.protected.push(key);
            }
            return PrefetchStep::Continue;
        }
        if self.decode_queue.contains(&key) {
            return PrefetchStep::Continue;
        }
        let available = self.decoded_cache.available_for_prefetch(&protected);
        if available == 0 {
            self.prefetch_plan = None;
            return PrefetchStep::Stop;
        }
        let disposition =
            self.decode_queue
                .request_prefetch(path.clone(), key, generation, available);
        tracing::debug!(
            path = %path.display(),
            purpose = "prefetch",
            prefetch_generation = generation,
            maximum_retained_bytes = available,
            ?disposition,
            "queued neighbor prefetch"
        );
        if matches!(disposition, DecodeQueueDisposition::Queued) {
            PrefetchStep::Stop
        } else {
            PrefetchStep::Continue
        }
    }

    /// Navigation can still fail in [`Self::begin_navigation`] because this skips disk I/O.
    pub(super) const fn can_navigate(&self) -> bool {
        self.navigation_path.is_some() || self.current_path.is_some()
    }

    pub(super) fn begin_navigation(
        &mut self,
        target: impl Into<FolderTarget>,
    ) -> Option<NavigationRequest> {
        let target = target.into();
        if self.deleted.is_some() && target != FolderTarget::Successor {
            self.deleted = Some(DeletedImage::Shown);
        }
        // Replace a deleted image relative to its own position, even after a failed open.
        let chosen_path = self
            .navigation_path
            .as_ref()
            .filter(|path| target != FolderTarget::Successor && path.is_file());
        let Some(source_path) = chosen_path.or(self.current_path.as_ref()).cloned() else {
            // A pasted image is in no folder.
            if matches!(target, FolderTarget::Adjacent(_)) && self.loaded_image.is_none() {
                self.notify(Notice::info("Open an image first"));
            }
            return None;
        };
        self.navigation_generation = self.navigation_generation.wrapping_add(1);
        let generation = self.navigation_generation;
        self.searching = Some((target, Instant::now()));
        Some(NavigationRequest {
            generation,
            target,
            source_path,
            scope: self.scope.clone(),
        })
    }

    pub(super) fn navigation_start_failed(
        &mut self,
        request: &NavigationRequest,
        error: &impl std::fmt::Display,
    ) {
        tracing::warn!(
            path = %request.source_path.display(),
            target = ?request.target,
            %error,
            "failed to start folder navigation"
        );
        // The error is about the thread, not the folder, so only the log
        // shows it.
        if request.generation == self.navigation_generation {
            self.searching = None;
            self.notify(Notice::error("Failed to inspect the image folder"));
        }
    }

    pub(super) fn handle_navigation_result(
        &mut self,
        generation: u64,
        target: FolderTarget,
        source_path: &Path,
        result: Result<Option<FolderPosition>, FolderReadError>,
    ) -> NavigationEffect {
        if generation != self.navigation_generation {
            return NavigationEffect::None;
        }
        self.searching = None;
        match result {
            Ok(Some(position))
                if target == FolderTarget::Successor
                    && matches!(&self.deleted, Some(DeletedImage::Retrying(failed)) if *failed == position.path) =>
            {
                tracing::warn!(
                    path = %position.path.display(),
                    "the folder still lists a successor that cannot be opened"
                );
                NavigationEffect::StatusChanged
            }
            Ok(Some(position))
                if matches!(target, FolderTarget::Adjacent(_)) || position.path != source_path =>
            {
                if target == FolderTarget::Successor {
                    self.deleted = Some(DeletedImage::Replacing(Some(position.path.clone())));
                }
                NavigationEffect::Select {
                    position,
                    direction: target.direction(),
                }
            }
            Ok(None) if matches!(target, FolderTarget::Adjacent(_)) => {
                self.notify(Notice::info(format!(
                    "No {} image in this {}",
                    target.as_str(),
                    self.scope.as_str()
                )));
                NavigationEffect::StatusChanged
            }
            // A jump to the image that navigation is already at, or in a
            // folder without visible images.
            Ok(_) => NavigationEffect::StatusChanged,
            Err(error) => {
                tracing::warn!(
                    path = %source_path.display(),
                    ?target,
                    %error,
                    "failed to inspect the image folder"
                );
                self.notify(Notice::error(format!(
                    "Failed to inspect the image folder: {}",
                    error.reason()
                )));
                NavigationEffect::StatusChanged
            }
        }
    }

    pub(super) fn handle_decode_completion(
        &mut self,
        completion: DecodeCompletion,
    ) -> DecodeEffect {
        match completion.purpose {
            DecodePurpose::Demand {
                selection_generation,
            } => self.handle_demand_decode_completion(completion, selection_generation),
            DecodePurpose::Prefetch {
                prefetch_generation,
                maximum_retained_bytes,
            } => {
                self.handle_prefetch_decode_completion(
                    completion,
                    prefetch_generation,
                    maximum_retained_bytes,
                );
                DecodeEffect::None
            }
        }
    }

    fn handle_demand_decode_completion(
        &mut self,
        completion: DecodeCompletion,
        selection_generation: u64,
    ) -> DecodeEffect {
        let current = self.pending_open.as_ref().filter(|context| {
            context.generation == selection_generation && context.key == completion.key
        });
        let is_current = current.is_some();
        if self.is_outdated(&completion.key, selection_generation) {
            if is_current {
                self.decode_pending_again();
            }
            return DecodeEffect::None;
        }
        let current = self.pending_open.as_ref().filter(|_| is_current);
        let direction = current.and_then(|context| context.direction);
        let rendition_swap = current.is_some_and(|context| context.rendition_swap);
        match completion.result {
            Ok(image) => {
                let request_to_decode_complete =
                    current.map_or(Duration::ZERO, |context| context.started.elapsed());
                if is_current {
                    tracing::info!(
                        path = %completion.path.display(),
                        purpose = "demand",
                        selection_generation,
                        direction = ?direction,
                        width = image.width,
                        height = image.height,
                        bytes = image.memory_cost_bytes,
                        color_encoding = ?image.metadata.color_encoding,
                        gain_map = ?image.gain_map,
                        decode_ms = milliseconds(completion.decode_time),
                        request_to_decode_complete_ms = milliseconds(request_to_decode_complete),
                        "image decode completed"
                    );
                } else {
                    tracing::debug!(
                        path = %completion.path.display(),
                        purpose = "demand",
                        selection_generation,
                        width = image.width,
                        height = image.height,
                        bytes = image.memory_cost_bytes,
                        color_encoding = ?image.metadata.color_encoding,
                        decode_ms = milliseconds(completion.decode_time),
                        "stale image decode completed"
                    );
                }
                let cached = CachedDecodedImage::new(image, completion.decode_time);
                if is_current {
                    self.prepare_current_install(cached)
                        .map_or(DecodeEffect::None, DecodeEffect::Install)
                } else {
                    if !cached.differs_for(self.rendition) {
                        let protected = self
                            .prefetch_plan
                            .as_ref()
                            .map_or_else(Vec::new, |plan| plan.protected.clone());
                        let _ =
                            self.decoded_cache
                                .admit_inactive(completion.key, cached, &protected);
                    }
                    DecodeEffect::None
                }
            }
            Err(error) if rendition_swap => {
                tracing::warn!(
                    path = %completion.path.display(),
                    purpose = "demand",
                    selection_generation,
                    decode_ms = milliseconds(completion.decode_time),
                    %error,
                    "rendition swap failed. Keeping the shown image"
                );
                self.pending_open = None;
                self.fail_rendition_swap(&completion.path);
                DecodeEffect::None
            }
            Err(error) if is_current => {
                self.handle_current_decode_failure(
                    &completion.path,
                    selection_generation,
                    direction,
                    completion.decode_time,
                    &error,
                );
                DecodeEffect::StatusChanged
            }
            Err(error) => {
                tracing::debug!(
                    path = %completion.path.display(),
                    purpose = "demand",
                    selection_generation,
                    decode_ms = milliseconds(completion.decode_time),
                    %error,
                    "stale demand decode failed"
                );
                DecodeEffect::None
            }
        }
    }

    fn handle_prefetch_decode_completion(
        &mut self,
        completion: DecodeCompletion,
        prefetch_generation: u64,
        maximum_retained_bytes: u64,
    ) {
        let Some(plan) = self.prefetch_plan.as_ref() else {
            return;
        };
        if prefetch_generation != self.prefetch_generation
            || plan.generation != prefetch_generation
            || self.current_key.as_ref() != Some(&plan.anchor_key)
        {
            return;
        }
        match completion.result {
            Ok(image) => {
                let protected = plan.protected.clone();
                let key = completion.key;
                let cached = CachedDecodedImage::new(image, completion.decode_time);
                // A decode that began before the display changed may hold
                // the other rendition.
                let admitted = !cached.differs_for(self.rendition)
                    && self
                        .decoded_cache
                        .admit_inactive(key.clone(), cached, &protected);
                if admitted && let Some(plan) = self.prefetch_plan.as_mut() {
                    plan.protected.push(key);
                }
                tracing::debug!(
                    path = %completion.path.display(),
                    purpose = "prefetch",
                    prefetch_generation,
                    maximum_retained_bytes,
                    decode_ms = milliseconds(completion.decode_time),
                    admitted,
                    "neighbor prefetch completed"
                );
            }
            Err(error) => {
                tracing::debug!(
                    path = %completion.path.display(),
                    purpose = "prefetch",
                    prefetch_generation,
                    maximum_retained_bytes,
                    decode_ms = milliseconds(completion.decode_time),
                    %error,
                    "neighbor prefetch failed"
                );
            }
        }
        self.queue_next_neighbor_prefetch();
    }

    fn handle_current_decode_failure(
        &mut self,
        path: &Path,
        selection_generation: u64,
        direction: Option<FolderDirection>,
        decode_time: Duration,
        error: &DecodeError,
    ) {
        tracing::warn!(
            path = %path.display(),
            purpose = "demand",
            selection_generation,
            direction = ?direction,
            decode_ms = milliseconds(decode_time),
            %error,
            "image decode failed"
        );
        self.pending_open = None;
        let reason = decode_failure_reason(error);
        self.notify(Notice::error(open_failure(path, &reason)));
        self.cancel_pending_presentation();
    }

    pub(super) fn loaded_image(&self) -> Option<&LoadedImageSummary> {
        self.loaded_image.as_ref()
    }

    /// Whether no image is shown or on its way, so a new one replaces nothing.
    #[cfg(any(test, target_os = "macos"))]
    pub(super) const fn is_empty(&self) -> bool {
        self.loaded_image.is_none() && self.pending_open.is_none() && self.searching.is_none()
    }

    pub(super) const fn has_loaded_image(&self) -> bool {
        self.loaded_image.is_some()
    }

    pub(super) fn current_path(&self) -> Option<&Path> {
        self.current_path.as_deref()
    }

    pub(super) const fn scope(&self) -> &FolderScope {
        &self.scope
    }

    /// Whether an image is being opened or neighbors are being preloaded, also
    /// while the preload waits to start.
    pub(super) const fn is_decode_busy(&self) -> bool {
        self.pending_open.is_some() || self.prefetch_plan.is_some()
    }

    /// Whether another image is being opened or looked up. A rendition swap
    /// does not count, since it shows the same image.
    pub(super) fn is_opening(&self) -> bool {
        self.searching.is_some() || self.opening_path().is_some()
    }

    /// Exclude rendition swaps because the displayed image stays the same.
    fn opening_path(&self) -> Option<&Path> {
        self.pending_open
            .as_ref()
            .filter(|open| !open.rendition_swap)
            .map(|open| open.path.as_path())
    }

    /// The decoded image of `file`, if it is still in memory. The cache knows
    /// images by their real path, so except for the shown one, this does not
    /// find images in a folder that was opened through a symbolic link.
    pub(super) fn decoded_image(&self, file: &ImageFile) -> Option<&Arc<DecodedImage>> {
        let current = self
            .current_path
            .as_deref()
            .zip(self.current_key.as_ref())
            .filter(|(path, key)| ImageFile::from_key(path, key) == *file)
            .map(|(_, key)| key.clone());
        let key = current.or_else(|| file.key())?;
        self.decoded_cache.peek(&key).map(|cached| &cached.image)
    }

    pub(super) fn current_key(&self) -> Option<&ImageKey> {
        self.current_key.as_ref()
    }

    pub(super) fn shown_pixels(&self) -> Option<&CopySource> {
        self.shown_pixels.as_ref()
    }

    pub(super) const fn rendition(&self) -> Rendition {
        self.rendition
    }

    /// What is in progress, for the window title.
    pub(super) fn status_message(&self) -> Option<String> {
        if let Some((target, _)) = self.searching {
            return Some(format!("Looking for the {} image…", target.as_str()));
        }
        self.opening_path()
            .map(|path| format!("Opening {}…", file_name(path)))
    }

    /// The same for the toast, which appears after a delay.
    pub(super) fn progress(&self) -> Option<Progress> {
        let (text, started) = if let Some((target, started)) = self.searching {
            let target = target.as_str();
            (format!("Still looking for the {target} image…"), started)
        } else {
            let open = self
                .pending_open
                .as_ref()
                .filter(|open| !open.rendition_swap)?;
            let name = file_name(&open.path);
            (format!("Still opening {name}…"), open.started)
        };
        let age = started.elapsed();
        Some(Progress { text, age })
    }

    /// Shows `notice` in a toast, in place of any notice not yet taken.
    pub(super) fn notify(&mut self, notice: Notice) {
        self.notice = Some(notice);
    }

    /// The notice for the UI to show, once.
    pub(super) fn take_notice(&mut self) -> Option<Notice> {
        self.notice.take()
    }

    pub(super) fn take_decoded_image(&mut self) -> Option<Arc<DecodedImage>> {
        self.decoded_image.take()
    }

    pub(super) fn finish_presentation(&mut self) -> Option<(&Path, PendingPresentation)> {
        let ImagePresentationState::Pending(pending) = &mut self.current_image_presentation else {
            return None;
        };
        let opening = pending.take()?;
        let path = self.current_path.as_deref()?;
        self.current_image_presentation = ImagePresentationState::Presented;
        Some((path, opening))
    }

    pub(super) fn cancel_pending_presentation(&mut self) {
        if let ImagePresentationState::Pending(pending) = &mut self.current_image_presentation {
            *pending = None;
        }
    }

    pub(super) fn current_image_was_presented(&self) -> bool {
        matches!(
            self.current_image_presentation,
            ImagePresentationState::Presented
        )
    }

    pub(super) fn set_animation_info(&mut self, value: Option<String>) {
        if let Some(image) = self.loaded_image.as_mut() {
            image.set_animation_row(value);
        }
    }

    pub(super) fn set_animation_dimensions(&mut self, width: u32, height: u32) {
        if width > 0
            && height > 0
            && let Some(image) = self.loaded_image.as_mut()
        {
            image.set_dimensions(width, height);
        }
    }

    pub(super) fn set_cache_budget(&mut self, maximum_bytes: u64) {
        self.decoded_cache.set_maximum_bytes(maximum_bytes);
    }

    #[cfg(test)]
    pub(super) const fn cache_budget(&self) -> u64 {
        self.decoded_cache.maximum_bytes()
    }

    pub(super) fn shutdown(&mut self) {
        self.decode_queue.shutdown();
    }
}

fn ordered_neighbor_paths(
    neighbors: NeighborPaths,
    direction: Option<FolderDirection>,
) -> [Option<PathBuf>; 2] {
    match direction {
        Some(FolderDirection::Previous) => [neighbors.previous, neighbors.next],
        Some(FolderDirection::Next) | None => [neighbors.next, neighbors.previous],
    }
}

/// A short reason for a failed open, for a toast. It follows the wording of
/// the error's own message, without paths and sizes. A decoder's message shows
/// too, because it tells a damaged file from one with an unsupported feature.
/// The log keeps the full error.
pub(super) fn decode_failure_reason(error: &DecodeError) -> String {
    let reason = match error {
        DecodeError::SourceMetadata { source, .. } | DecodeError::Read { source, .. } => {
            io_failure_reason(source)
        }
        DecodeError::SourceChanged { .. } => "the file changed while it was being opened",
        DecodeError::Decoder(source) => return decoder_failure_reason(&source.to_string()),
        DecodeError::UnsupportedFormat => "unsupported image format",
        DecodeError::DecoderMemoryLimit { .. }
        | DecodeError::OutputMemoryLimit { .. }
        | DecodeError::PrefetchTooLarge { .. } => "memory limit exceeded",
        DecodeError::OutputAllocation { .. } | DecodeError::ScratchAllocation { .. } => {
            "out of memory"
        }
        DecodeError::InvalidDimensions { .. } => "invalid image dimensions",
        DecodeError::SizeOverflow => "the image is too large",
        DecodeError::UnsupportedExtraChannel(_) => "unsupported extra channel",
        DecodeError::UnsupportedAssociatedAlphaEncoding => "unsupported alpha encoding",
        DecodeError::NonFiniteOutput => "color conversion failed",
        DecodeError::UnsupportedColorProfile(_) => "unsupported color profile",
        DecodeError::Canceled => "decoding was canceled",
    };
    reason.to_owned()
}

/// INVARIANT: Bound file-supplied names because the toast lays out the entire message
/// (`a_decoders_message_is_cut_to_fit_a_toast`).
fn decoder_failure_reason(message: &str) -> String {
    const MAX_CHARS: usize = 120;
    let line = message.lines().next().unwrap_or_default();
    match line.char_indices().nth(MAX_CHARS) {
        Some((end, _)) => format!("{}…", &line[..end]),
        None if line.is_empty() => "invalid or unsupported image data".to_owned(),
        None => line.to_owned(),
    }
}

#[cfg(test)]
mod tests;
