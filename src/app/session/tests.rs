use std::collections::HashSet;
use std::sync::Mutex;
use std::time::SystemTime;

use super::*;
use crate::test_utils::{TestTempDir, fixture_path};
use crate::ui::NoticeLevel;
use xl_view::decode::{DecodeLimits, decode_file};

fn permission_denied() -> FolderReadError {
    FolderReadError::new(
        Path::new("/photos"),
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, "permission denied"),
    )
}

#[derive(Debug)]
struct FakeDecodeState {
    demand_disposition: DecodeQueueDisposition,
    demands: Vec<(PathBuf, ImageKey, u64)>,
    prefetches: Vec<(PathBuf, ImageKey, u64, u64)>,
    cancellations: usize,
    contained: HashSet<ImageKey>,
    renditions: Vec<Rendition>,
    shutdown: bool,
}

#[derive(Clone, Debug)]
struct FakeDecodeQueue {
    state: Arc<Mutex<FakeDecodeState>>,
}

impl FakeDecodeQueue {
    fn new(demand_disposition: DecodeQueueDisposition) -> Self {
        Self {
            state: Arc::new(Mutex::new(FakeDecodeState {
                demand_disposition,
                demands: Vec::new(),
                prefetches: Vec::new(),
                cancellations: 0,
                contained: HashSet::new(),
                renditions: Vec::new(),
                shutdown: false,
            })),
        }
    }
}

impl DecodeQueue for FakeDecodeQueue {
    fn request_demand(
        &self,
        path: PathBuf,
        key: ImageKey,
        selection_generation: u64,
    ) -> DecodeQueueDisposition {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.demands.push((path, key, selection_generation));
        state.demand_disposition
    }

    fn request_prefetch(
        &self,
        path: PathBuf,
        key: ImageKey,
        prefetch_generation: u64,
        maximum_retained_bytes: u64,
    ) -> DecodeQueueDisposition {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .prefetches
            .push((path, key, prefetch_generation, maximum_retained_bytes));
        DecodeQueueDisposition::Queued
    }

    fn cancel_queued(&self) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .cancellations += 1;
    }

    fn contains(&self, key: &ImageKey) -> bool {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contained
            .contains(key)
    }

    fn set_rendition(&self, rendition: Rendition) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .renditions
            .push(rendition);
    }

    fn shutdown(&mut self) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .shutdown = true;
    }
}

fn decoded_fixture() -> (PathBuf, ImageKey, Arc<DecodedImage>) {
    let path = fixture_path("jxl/ramp-pq-1000.jxl");
    let key = ImageKey::from_path(&path).unwrap();
    let image = decode_file(&path, DecodeLimits::from_memory_ceiling_mib(3)).unwrap();
    (path, key, image)
}

fn session_with_queued_neighbors() -> (
    ImageSession,
    Arc<Mutex<FakeDecodeState>>,
    Arc<DecodedImage>,
    PathBuf,
    PathBuf,
) {
    let (anchor_path, anchor_key, image) = decoded_fixture();
    let preferred = fixture_path("jxl/alpha.jxl");
    let secondary = fixture_path("jxl/grayscale.jxl");
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    session.decoded_cache.commit_current(
        anchor_key.clone(),
        CachedDecodedImage::new(Arc::clone(&image), Duration::from_millis(5)),
    );
    session.current_key = Some(anchor_key.clone());
    session.current_path = Some(anchor_path.clone());
    session.prefetch_generation = 7;
    session.prefetch_plan = Some(PrefetchPlan {
        generation: 7,
        anchor_key: anchor_key.clone(),
        anchor_path,
        deadline: None,
        direction: Some(FolderDirection::Next),
        remaining: VecDeque::new(),
        protected: Vec::new(),
    });
    session.handle_neighbor_paths(
        7,
        &anchor_key,
        Ok(NeighborPaths {
            previous: Some(secondary.clone()),
            next: Some(preferred.clone()),
        }),
    );
    (session, queue_state, image, preferred, secondary)
}

fn session_with_pending_neighbor_lookup() -> (
    ImageSession,
    NeighborLookupRequest,
    Arc<Mutex<FakeDecodeState>>,
) {
    let (path, key, image) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    session.decoded_cache.commit_current(
        key.clone(),
        CachedDecodedImage::new(image, Duration::from_millis(5)),
    );
    session.current_key = Some(key.clone());
    session.current_path = Some(path.clone());
    session.schedule_neighbor_prefetch(key, path, None);
    let request = session
        .begin_neighbor_lookup()
        .expect("the current prefetch plan should start a lookup");
    (session, request, queue_state)
}

#[test]
fn current_demand_failure_clears_pending_state_and_reports_the_error() {
    let (path, key, _) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    assert!(session.is_empty());
    assert!(session.select_path(path.clone(), None).is_none());
    // Another file from Finder must not replace an image that is still opening.
    assert!(!session.is_empty());

    let effect = session.handle_decode_completion(DecodeCompletion {
        decode_time: Duration::from_millis(10),
        key,
        path,
        purpose: DecodePurpose::Demand {
            selection_generation: 1,
        },
        result: Err(DecodeError::Canceled),
    });

    assert!(matches!(effect, DecodeEffect::StatusChanged));
    assert!(session.pending_open.is_none());
    assert!(session.is_empty());
    // The title no longer says that the image is opening.
    assert_eq!(session.status_message(), None);
    assert_eq!(
        error_notice(&mut session).as_deref(),
        Some("Failed to open ramp-pq-1000.jxl: decoding was canceled")
    );
}

#[test]
fn a_decoders_message_is_cut_to_fit_a_toast() {
    let reason = |message: &str| decode_failure_reason(&DecodeError::Decoder(message.into()));
    assert_eq!(reason("truncated WebP metadata"), "truncated WebP metadata");
    assert_eq!(reason("first line\nsecond line"), "first line");
    // A name from the file, cut between characters.
    let long = reason(&"é".repeat(1 << 20));
    assert_eq!(long, format!("{}…", "é".repeat(120)));
    assert_eq!(reason(""), "invalid or unsupported image data");
}

#[test]
fn invalid_source_path_reports_status_without_queueing_decode() {
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);

    assert!(
        session
            .select_path(fixture_path("missing.jxl"), None)
            .is_none()
    );
    assert!(session.pending_open.is_none());
    assert_eq!(
        error_notice(&mut session).as_deref(),
        Some("Failed to open missing.jxl: not found")
    );
    assert_eq!(
        queue_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .demands,
        []
    );
}

#[test]
fn stale_demand_failure_does_not_disturb_the_current_selection() {
    let (path, key, _) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    assert!(session.select_path(path.clone(), None).is_none());
    assert!(session.select_path(path.clone(), None).is_none());
    let status = session.status_message();

    let effect = session.handle_decode_completion(DecodeCompletion {
        decode_time: Duration::from_millis(10),
        key,
        path,
        purpose: DecodePurpose::Demand {
            selection_generation: 1,
        },
        result: Err(DecodeError::Canceled),
    });

    assert!(matches!(effect, DecodeEffect::None));
    assert_eq!(session.status_message(), status);
    assert_eq!(session.take_notice(), None);
    assert!(
        session
            .pending_open
            .as_ref()
            .is_some_and(|context| context.generation == 2)
    );
}

#[test]
fn stale_demand_completion_is_cached_without_replacing_the_current_selection() {
    let (path, current_key, image) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    session.pending_open = Some(ImageOpenContext {
        generation: 2,
        key: current_key,
        path: path.clone(),
        started: Instant::now(),
        direction: None,
        scope: None,
        rendition_swap: false,
    });
    let stale_key = ImageKey {
        normalized_path: path.clone(),
        source_len: 1,
        source_modified: SystemTime::UNIX_EPOCH,
    };

    let effect = session.handle_decode_completion(DecodeCompletion {
        decode_time: Duration::from_millis(10),
        key: stale_key.clone(),
        path,
        purpose: DecodePurpose::Demand {
            selection_generation: 1,
        },
        result: Ok(image),
    });

    assert!(matches!(effect, DecodeEffect::None));
    assert_eq!(
        session
            .pending_open
            .as_ref()
            .map(|context| context.generation),
        Some(2)
    );
    assert!(session.decoded_cache.contains(&stale_key));
}

#[test]
fn stale_neighbor_lookup_cannot_queue_prefetch_work() {
    let (path, key, _) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    session.current_key = Some(key.clone());
    session.prefetch_plan = Some(PrefetchPlan {
        generation: 7,
        anchor_key: key.clone(),
        anchor_path: path,
        deadline: None,
        direction: None,
        remaining: VecDeque::new(),
        protected: Vec::new(),
    });

    session.handle_neighbor_paths(
        6,
        &key,
        Ok(NeighborPaths {
            previous: Some(PathBuf::from("previous.jxl")),
            next: Some(PathBuf::from("next.jxl")),
        }),
    );

    assert!(
        session
            .prefetch_plan
            .as_ref()
            .is_some_and(|plan| plan.remaining.is_empty())
    );
    assert_eq!(
        queue_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .prefetches,
        []
    );
}

#[test]
fn neighbor_lookup_start_failure_clears_the_current_plan() {
    let (mut session, request, _) = session_with_pending_neighbor_lookup();

    session.neighbor_lookup_start_failed(&request, &"thread unavailable");

    assert!(session.prefetch_plan.is_none());
}

#[test]
fn decoding_is_busy_until_the_preload_has_nothing_left_to_decode() {
    let (mut session, request, queue_state) = session_with_pending_neighbor_lookup();
    assert!(session.is_decode_busy());
    let neighbor = fixture_path("jxl/alpha.jxl");
    let image = decode_file(&neighbor, DecodeLimits::from_memory_ceiling_mib(64)).unwrap();
    assert!(session.decoded_cache.admit_inactive(
        ImageKey::from_path(&neighbor).unwrap(),
        CachedDecodedImage::new(image, Duration::from_millis(5)),
        &[],
    ));
    // The only neighbor is cached, so no decode completion follows.
    session.handle_neighbor_paths(
        request.generation,
        &request.anchor_key,
        Ok(NeighborPaths {
            previous: None,
            next: Some(neighbor),
        }),
    );
    assert!(!session.is_decode_busy());
    let _ = session.select_path(fixture_path("jxl/grayscale.jxl"), None);
    assert!(session.is_decode_busy());
    let state = queue_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!((state.prefetches.len(), state.demands.len()), (0, 1));
}

#[test]
fn selecting_the_shown_image_again_cancels_a_pending_open() {
    let (mut session, _, _) = session_with_pending_neighbor_lookup();
    let (shown, _, image) = decoded_fixture();
    let slow = fixture_path("jxl/alpha.jxl");
    assert!(!session.is_opening());
    let next = Some(FolderDirection::Next);
    assert!(session.select_path(slow.clone(), next).is_none());
    assert!(session.is_opening());
    let slow_generation = session.selection_generation;
    // The shown image is in memory, so it is ready at once.
    let Some(install) = session.select_path(shown.clone(), next) else {
        panic!("the shown image should be cached");
    };
    session.commit_install(install, false);
    assert!(!session.is_opening());
    let effect = session.handle_decode_completion(DecodeCompletion {
        decode_time: Duration::from_millis(10),
        key: ImageKey::from_path(&slow).unwrap(),
        path: slow,
        purpose: DecodePurpose::Demand {
            selection_generation: slow_generation,
        },
        result: Ok(image),
    });
    assert!(matches!(effect, DecodeEffect::None));
    assert_eq!(session.current_path(), Some(shown.as_path()));
    // A folder lookup also counts as opening.
    assert!(session.begin_navigation(FolderDirection::Next).is_some());
    assert!(session.is_opening());
}

#[test]
fn decoded_images_are_found_by_their_listed_file() {
    let (mut session, _, _) = session_with_pending_neighbor_lookup();
    let (shown, shown_key, image) = decoded_fixture();
    // The shown image is found by the path it was opened with.
    let linked = Path::new("/linked/image.jxl");
    session.current_path = Some(linked.to_path_buf());
    let found = |session: &ImageSession, path: &Path, key: &ImageKey| {
        session
            .decoded_image(&ImageFile::from_key(path, key))
            .is_some()
    };
    assert!(found(&session, linked, &shown_key));
    session.current_path = Some(shown);

    let neighbor = ImageKey::from_path(&fixture_path("jxl/alpha.jxl")).unwrap();
    let path = neighbor.normalized_path.clone();
    assert!(!found(&session, &path, &neighbor));
    assert!(session.decoded_cache.admit_inactive(
        neighbor.clone(),
        CachedDecodedImage::new(image, Duration::from_millis(5)),
        &[],
    ));
    assert!(found(&session, &path, &neighbor));
    // The file has changed since it was decoded.
    let changed = ImageKey {
        source_len: neighbor.source_len + 1,
        ..neighbor
    };
    assert!(!found(&session, &path, &changed));
}

#[test]
fn neighbor_lookup_failure_is_silent_and_clears_the_current_plan() {
    let (mut session, request, queue_state) = session_with_pending_neighbor_lookup();

    session.handle_neighbor_paths(
        request.generation,
        &request.anchor_key,
        Err(permission_denied()),
    );

    assert!(session.prefetch_plan.is_none());
    assert_eq!(session.take_notice(), None);
    assert_eq!(
        queue_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .prefetches,
        []
    );
}

type QueuedPrefetch = (PathBuf, ImageKey, u64, u64);

fn swap_neighbors() -> NeighborPaths {
    NeighborPaths {
        previous: Some(fixture_path("jxl/grayscale.jxl")),
        next: Some(fixture_path("jxl/alpha.jxl")),
    }
}

/// Shows an SDR gain map image whose plan has queued its first neighbor,
/// then swaps in the HDR rendition. Returns that first prefetch.
fn swap_after_first_prefetch(
    session: &mut ImageSession,
    queue_state: &Mutex<FakeDecodeState>,
) -> QueuedPrefetch {
    let (path, _, sdr) = gain_map_fixture(Rendition::Sdr);
    let (_, _, hdr) = gain_map_fixture(Rendition::Hdr);
    show(session, queue_state, &path, &sdr);
    let request = session.begin_neighbor_lookup().unwrap();
    session.handle_neighbor_paths(
        request.generation,
        &request.anchor_key,
        Ok(swap_neighbors()),
    );
    let first = queue_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .prefetches[0]
        .clone();
    assert!(sync_queues_swap(session, queue_state, Rendition::Hdr));
    let DecodeEffect::Install(install) = complete_demand(session, queue_state, Ok(hdr)) else {
        panic!("the swap should be ready to install");
    };
    session.commit_install(install, false);
    first
}

fn complete_prefetch(
    session: &mut ImageSession,
    prefetch: &QueuedPrefetch,
    result: xl_view::decode::DecodeResult,
) {
    session.handle_decode_completion(DecodeCompletion {
        decode_time: Duration::from_millis(10),
        key: prefetch.1.clone(),
        path: prefetch.0.clone(),
        purpose: DecodePurpose::Prefetch {
            prefetch_generation: prefetch.2,
            maximum_retained_bytes: prefetch.3,
        },
        result,
    });
}

#[test]
fn a_replaced_plans_prefetch_before_the_new_lookup_is_discarded() {
    let (_, _, neighbor) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(256 * 1024 * 1024, queue);
    let first = swap_after_first_prefetch(&mut session, &queue_state);

    complete_prefetch(&mut session, &first, Ok(neighbor));

    // The result belongs to the replaced plan: it neither ends the new plan
    // nor enters the cache.
    let request = session
        .begin_neighbor_lookup()
        .expect("the swap's plan should still look up its neighbors");
    assert!(!session.decoded_cache.contains(&first.1));
    session.handle_neighbor_paths(
        request.generation,
        &request.anchor_key,
        Ok(swap_neighbors()),
    );
    let state = queue_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // The selection, its installation, the display change and the installed
    // swap each cancel older work.
    assert_eq!(state.cancellations, 4);
    assert_eq!(state.prefetches.len(), 2);
    assert_eq!(state.prefetches[1].0, first.0);
    assert_eq!(state.prefetches[1].2, session.prefetch_generation);
}

#[test]
fn a_replaced_plans_running_prefetch_cannot_end_the_new_plan() {
    let (_, _, neighbor) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(256 * 1024 * 1024, queue);
    let first = swap_after_first_prefetch(&mut session, &queue_state);
    // The first prefetch is still running when the new lookup returns.
    queue_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contained
        .insert(first.1.clone());
    let request = session.begin_neighbor_lookup().unwrap();
    session.handle_neighbor_paths(
        request.generation,
        &request.anchor_key,
        Ok(swap_neighbors()),
    );
    let second = queue_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .prefetches[1]
        .clone();
    assert_ne!(second.0, first.0);

    complete_prefetch(&mut session, &first, Ok(Arc::clone(&neighbor)));
    complete_prefetch(&mut session, &second, Ok(neighbor));

    assert!(
        session.decoded_cache.contains(&second.1),
        "the new plan's own prefetch should be cached"
    );
    // Only the replaced plan's result is lost.
    assert!(!session.decoded_cache.contains(&first.1));
}

#[test]
fn a_rendition_change_prefetches_evicted_neighbors_again() {
    let (path, _, image) = decoded_fixture();
    let (neighbor_path, neighbor_key, sdr_neighbor) = gain_map_fixture(Rendition::Sdr);
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(256 * 1024 * 1024, queue);
    show(&mut session, &queue_state, &path, &image);
    assert!(session.decoded_cache.admit_inactive(
        neighbor_key.clone(),
        CachedDecodedImage::new(sdr_neighbor, Duration::from_millis(5)),
        &[],
    ));
    // Prefetching for the shown image has finished.
    session.prefetch_plan = None;

    // The shown image has no gain map, so nothing is swapped.
    assert!(!sync_queues_swap(
        &mut session,
        &queue_state,
        Rendition::Hdr
    ));

    assert!(!session.decoded_cache.contains(&neighbor_key));
    let request = session
        .begin_neighbor_lookup()
        .expect("the rendition change should start a new plan");
    session.handle_neighbor_paths(
        request.generation,
        &request.anchor_key,
        Ok(NeighborPaths {
            previous: None,
            next: Some(neighbor_path),
        }),
    );
    let state = queue_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(state.prefetches.len(), 1);
    assert_eq!(state.prefetches[0].1, neighbor_key);
}

#[test]
fn a_pending_swap_holds_back_the_neighbor_lookup() {
    let (path, _, sdr) = gain_map_fixture(Rendition::Sdr);
    let (_, _, hdr) = gain_map_fixture(Rendition::Hdr);
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(256 * 1024 * 1024, queue);
    show(&mut session, &queue_state, &path, &sdr);
    // Prefetching for the shown image has finished.
    session.prefetch_plan = None;

    // The display change starts a plan and queues the swap. A lookup now
    // would queue a prefetch that the decode thread starts as soon as the
    // swap is decoded, and whose result the swap's own plan discards.
    assert!(sync_queues_swap(&mut session, &queue_state, Rendition::Hdr));
    assert!(session.prefetch_plan.is_some());
    assert!(session.prefetch_deadline().is_none());
    assert!(session.begin_neighbor_lookup().is_none());

    let DecodeEffect::Install(install) = complete_demand(&mut session, &queue_state, Ok(hdr))
    else {
        panic!("the swap should be ready to install");
    };
    session.commit_install(install, false);
    let request = session
        .begin_neighbor_lookup()
        .expect("the installed swap should look up its neighbors");
    session.handle_neighbor_paths(
        request.generation,
        &request.anchor_key,
        Ok(swap_neighbors()),
    );
    let state = queue_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(state.prefetches.len(), 1);
    assert_eq!(state.prefetches[0].0, swap_neighbors().next.unwrap());
    assert_eq!(state.prefetches[0].2, session.prefetch_generation);
}

#[test]
fn a_failed_swap_lets_the_waiting_plan_look_up_its_neighbors() {
    let (path, _, sdr) = gain_map_fixture(Rendition::Sdr);
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(256 * 1024 * 1024, queue);
    show(&mut session, &queue_state, &path, &sdr);
    session.prefetch_plan = None;
    assert!(sync_queues_swap(&mut session, &queue_state, Rendition::Hdr));
    assert!(session.begin_neighbor_lookup().is_none());

    assert!(matches!(
        complete_demand(&mut session, &queue_state, Err(DecodeError::Canceled)),
        DecodeEffect::None
    ));

    assert!(session.prefetch_deadline().is_some());
    assert!(session.begin_neighbor_lookup().is_some());
}

#[test]
fn prefetch_failure_is_silent_and_queues_the_second_neighbor() {
    let (mut session, queue_state, _, preferred, secondary) = session_with_queued_neighbors();
    let first = queue_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .prefetches[0]
        .clone();

    assert!(matches!(
        session.handle_decode_completion(DecodeCompletion {
            decode_time: Duration::from_millis(10),
            key: first.1,
            path: first.0,
            purpose: DecodePurpose::Prefetch {
                prefetch_generation: first.2,
                maximum_retained_bytes: first.3,
            },
            result: Err(DecodeError::Canceled),
        }),
        DecodeEffect::None
    ));

    assert_eq!(session.take_notice(), None);
    let state = queue_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(state.prefetches.len(), 2);
    assert_eq!(state.prefetches[0].0, preferred);
    assert_eq!(state.prefetches[1].0, secondary);
}

#[test]
fn successful_neighbor_prefetches_are_admitted_sequentially() {
    let (mut session, queue_state, image, preferred, secondary) = session_with_queued_neighbors();
    let first = queue_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .prefetches[0]
        .clone();
    let preferred_key = first.1.clone();
    assert_eq!(first.0, preferred);

    session.handle_decode_completion(DecodeCompletion {
        decode_time: Duration::from_millis(10),
        key: first.1,
        path: first.0,
        purpose: DecodePurpose::Prefetch {
            prefetch_generation: first.2,
            maximum_retained_bytes: first.3,
        },
        result: Ok(Arc::clone(&image)),
    });

    assert!(session.decoded_cache.contains(&preferred_key));
    let second = queue_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .prefetches[1]
        .clone();
    assert_eq!(second.0, secondary);
    assert!(second.3 < first.3);
    let secondary_key = second.1.clone();
    session.handle_decode_completion(DecodeCompletion {
        decode_time: Duration::from_millis(10),
        key: second.1,
        path: second.0,
        purpose: DecodePurpose::Prefetch {
            prefetch_generation: second.2,
            maximum_retained_bytes: second.3,
        },
        result: Ok(image),
    });

    assert!(session.decoded_cache.contains(&preferred_key));
    assert!(session.decoded_cache.contains(&secondary_key));
    assert!(session.prefetch_plan.is_none());
}

#[test]
fn a_cached_neighbor_is_not_evicted_to_prefetch_the_other_one() {
    let (path, key, image) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    // The cache has room for the shown image and one neighbor.
    let cache_bytes = u64::try_from(image.memory_cost_bytes * 2).unwrap();
    let mut session = ImageSession::with_decode_queue(cache_bytes, queue);
    show(&mut session, &queue_state, &path, &image);
    let neighbors = swap_neighbors();
    let cached_key = ImageKey::from_path(neighbors.next.as_ref().unwrap()).unwrap();
    assert!(session.decoded_cache.admit_inactive(
        cached_key.clone(),
        CachedDecodedImage::new(image, Duration::from_millis(5)),
        &[],
    ));

    let request = session.begin_neighbor_lookup().unwrap();
    session.handle_neighbor_paths(request.generation, &key, Ok(neighbors));

    assert!(session.decoded_cache.contains(&cached_key));
    assert!(session.prefetch_plan.is_none());
    assert_eq!(
        queue_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .prefetches,
        []
    );
}

#[test]
fn demand_selection_preserves_prefetch_promotion() {
    let (path, key, _) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Promoted);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);

    assert!(
        session
            .select_path(path.clone(), Some(FolderDirection::Next))
            .is_none()
    );

    let state = queue_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(state.cancellations, 1);
    assert_eq!(state.demands.len(), 1);
    assert_eq!(state.demands[0].0, path);
    assert_eq!(state.demands[0].1, key);
    assert_eq!(state.demands[0].2, 1);
    assert_eq!(state.demand_disposition, DecodeQueueDisposition::Promoted);
}

#[test]
fn cached_selection_installs_shared_image_data() {
    let (path, key, image) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    session.decoded_cache.commit_current(
        key.clone(),
        CachedDecodedImage::new(Arc::clone(&image), Duration::from_millis(25)),
    );

    let Some(install) = session.select_path(path.clone(), None) else {
        panic!("the cached image should be ready to install");
    };
    assert!(Arc::ptr_eq(install.image(), &image));
    assert!(session.loaded_image().is_none());
    {
        let state = queue_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(state.demands, []);
        // An older selection that still waits is canceled here too.
        assert_eq!(state.cancellations, 1);
    }

    session.commit_install(install, true);

    assert_eq!(session.current_key.as_ref(), Some(&key));
    assert_eq!(session.current_path.as_deref(), Some(path.as_path()));
    assert!(
        session
            .decoded_image
            .as_ref()
            .is_some_and(|installed| Arc::ptr_eq(installed, &image))
    );
    assert!(!session.current_image_was_presented());
    let (presented_path, opening) = session
        .finish_presentation()
        .expect("the installed image is pending presentation");
    assert_eq!(presented_path, path);
    assert!(opening.cache_hit);
    assert!(session.current_image_was_presented());
    assert!(session.finish_presentation().is_none());

    session.shutdown();
    assert!(
        queue_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .shutdown
    );
}

#[test]
fn session_keeps_no_decoded_image_after_a_gpu_install() {
    let (path, key, image) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    session.decoded_cache.commit_current(
        key,
        CachedDecodedImage::new(Arc::clone(&image), Duration::from_millis(25)),
    );
    assert_eq!(Arc::strong_count(&image), 2);

    let Some(install) = session.select_path(path, None) else {
        panic!("the cached image should be ready to install");
    };
    assert_eq!(Arc::strong_count(&image), 3);

    session.commit_install(install, false);

    assert!(session.take_decoded_image().is_none());
    assert_eq!(Arc::strong_count(&image), 2);
    assert!(session.loaded_image().is_some());
}

#[test]
fn navigation_results_ignore_stale_work_and_report_end_or_failure() {
    let (path, _, _) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    assert!(session.begin_navigation(FolderDirection::Next).is_none());
    assert_eq!(
        session.take_notice(),
        Some(Notice::info("Open an image first"))
    );

    session.current_path = Some(path.clone());
    let request = session
        .begin_navigation(FolderDirection::Next)
        .expect("the current image enables navigation");
    let found = || FolderPosition {
        path: fixture_path("jxl/alpha.jxl"),
        index: 1,
        count: 2,
    };
    assert!(matches!(
        session.handle_navigation_result(
            request.generation.wrapping_sub(1),
            request.target,
            &request.source_path,
            Ok(Some(found())),
        ),
        NavigationEffect::None
    ));
    assert!(matches!(
        session.handle_navigation_result(
            request.generation,
            request.target,
            &request.source_path,
            Ok(Some(found())),
        ),
        NavigationEffect::Select {
            position,
            direction: FolderDirection::Next,
        } if position == found()
    ));

    let request = session.begin_navigation(FolderDirection::Previous).unwrap();
    assert!(matches!(
        session.handle_navigation_result(
            request.generation,
            request.target,
            &request.source_path,
            Ok(None),
        ),
        NavigationEffect::StatusChanged
    ));
    // The search is over, so the title no longer shows it.
    assert_eq!(session.status_message(), None);
    assert_eq!(
        session.take_notice(),
        Some(Notice::info("No previous image in this folder"))
    );

    let request = session.begin_navigation(FolderDirection::Next).unwrap();
    assert!(matches!(
        session.handle_navigation_result(
            request.generation,
            request.target,
            &request.source_path,
            Err(permission_denied()),
        ),
        NavigationEffect::StatusChanged
    ));
    assert_eq!(session.status_message(), None);
    assert_eq!(
        error_notice(&mut session).as_deref(),
        Some("Failed to inspect the image folder: permission denied")
    );
}

#[test]
fn a_jump_opens_the_image_unless_navigation_is_already_there() {
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    let shown = fixture_path("jxl/alpha.jxl");
    let other = fixture_path("jxl/grayscale.jxl");
    for (target, direction, title) in [
        (
            FolderTarget::First,
            FolderDirection::Previous,
            "Looking for the first image…",
        ),
        (
            FolderTarget::Last,
            FolderDirection::Next,
            "Looking for the last image…",
        ),
    ] {
        // Unlike the arrow keys, a jump without an image says nothing.
        session.current_path = None;
        assert!(session.begin_navigation(target).is_none());
        assert_eq!(session.take_notice(), None);

        session.current_path = Some(shown.clone());
        let mut jump = |found: Option<&PathBuf>| {
            let request = session.begin_navigation(target).unwrap();
            assert_eq!(session.status_message().as_deref(), Some(title));
            let position = found.map(|path| FolderPosition {
                path: path.clone(),
                index: 1,
                count: 2,
            });
            let effect = session.handle_navigation_result(
                request.generation,
                request.target,
                &request.source_path,
                Ok(position),
            );
            assert_eq!(session.status_message(), None);
            assert_eq!(session.take_notice(), None);
            effect
        };
        assert!(matches!(
            jump(Some(&other)),
            NavigationEffect::Select { position, direction: way }
                if position.path == other && way == direction
        ));
        assert!(matches!(
            jump(Some(&shown)),
            NavigationEffect::StatusChanged
        ));
        assert!(matches!(jump(None), NavigationEffect::StatusChanged));
    }
}

#[test]
fn a_reload_decodes_an_unchanged_file_again_and_keeps_its_neighbors() {
    let (path, key, image) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    assert_eq!(session.reload(), None);
    show(&mut session, &queue_state, &path, &image);
    let neighbor = ImageKey::from_path(&fixture_path("jxl/alpha.jxl")).unwrap();
    assert!(session.decoded_cache.admit_inactive(
        neighbor.clone(),
        CachedDecodedImage::new(Arc::clone(&image), Duration::from_millis(5)),
        &[],
    ));

    // The file is unchanged, and still it is not taken from the cache.
    assert_eq!(session.reload(), Some(path));
    assert_eq!(demand_count(&queue_state), 2);
    assert!(session.has_loaded_image());
    let DecodeEffect::Install(install) = complete_demand(&mut session, &queue_state, Ok(image))
    else {
        panic!("the reloaded image should be ready to install");
    };
    session.commit_install(install, false);
    assert!(session.decoded_cache.contains(&key));
    assert!(session.decoded_cache.contains(&neighbor));
    assert_eq!(session.take_notice(), None);
}

/// What the coordinator answers from now on. It promotes a demand for a file
/// that it is decoding already, whether for a demand, a preload or a swap.
fn set_disposition(queue_state: &Mutex<FakeDecodeState>, disposition: DecodeQueueDisposition) {
    queue_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .demand_disposition = disposition;
}

#[test]
fn a_decode_that_was_running_before_a_reload_is_not_its_result() {
    use DecodeQueueDisposition::{Promoted, Queued};
    let (path, key, sdr) = gain_map_fixture(Rendition::Sdr);
    let (_, _, fresh) = gain_map_fixture(Rendition::Sdr);
    // One reload during a rendition swap, and several during a reload.
    for (swap, reloads) in [(true, 1), (false, 1), (false, 3)] {
        for stale_result in [Ok(Arc::clone(&sdr)), Err(DecodeError::Canceled)] {
            let queue = FakeDecodeQueue::new(Queued);
            let queue_state = Arc::clone(&queue.state);
            let mut session = ImageSession::with_decode_queue(256 * 1024 * 1024, queue);
            show(&mut session, &queue_state, &path, &sdr);
            if swap {
                assert!(sync_queues_swap(&mut session, &queue_state, Rendition::Hdr));
                session.sync_rendition(Rendition::Sdr);
            } else {
                session.reload();
            }
            set_disposition(&queue_state, Promoted);
            for _ in 0..reloads {
                session.reload();
            }
            set_disposition(&queue_state, Queued);
            let demands = demand_count(&queue_state);

            // The running decode carries the last reload's generation.
            let effect = complete_demand(&mut session, &queue_state, stale_result);
            assert!(matches!(effect, DecodeEffect::None));
            assert!(!session.decoded_cache.contains(&key));
            assert_eq!(session.take_notice(), None);
            assert!(session.is_opening());

            // Exactly one new decode follows, and that one is shown.
            assert_eq!(demand_count(&queue_state), demands + 1);
            let DecodeEffect::Install(install) =
                complete_demand(&mut session, &queue_state, Ok(Arc::clone(&fresh)))
            else {
                panic!("the new decode should be ready to install");
            };
            assert!(Arc::ptr_eq(install.image(), &fresh));
            session.commit_install(install, false);
            assert_eq!(demand_count(&queue_state), demands + 1);
            assert!(!session.is_opening());
        }
    }
}

#[test]
fn a_decode_from_before_a_reload_is_not_cached_after_leaving_the_image() {
    use DecodeQueueDisposition::{Promoted, Queued};
    let (path, key, image) = decoded_fixture();
    let other = fixture_path("jxl/alpha.jxl");
    let next = Some(FolderDirection::Next);
    for back in [false, true] {
        let queue = FakeDecodeQueue::new(Queued);
        let queue_state = Arc::clone(&queue.state);
        let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
        show(&mut session, &queue_state, &path, &image);
        session.reload();
        set_disposition(&queue_state, Promoted);
        session.reload();
        let (_, _, reload_generation) = queue_state.lock().unwrap().demands.last().unwrap().clone();
        set_disposition(&queue_state, Queued);
        assert!(session.select_path(other.clone(), next).is_none());
        let mut adopted_generation = reload_generation;
        if back {
            // The decode is still running, so it takes over this demand too.
            set_disposition(&queue_state, Promoted);
            assert!(session.select_path(path.clone(), next).is_none());
            set_disposition(&queue_state, Queued);
            adopted_generation = session.selection_generation;
        }
        let demands = demand_count(&queue_state);
        let complete = |session: &mut ImageSession, selection_generation| {
            session.handle_decode_completion(DecodeCompletion {
                decode_time: Duration::from_millis(10),
                key: key.clone(),
                path: path.clone(),
                purpose: DecodePurpose::Demand {
                    selection_generation,
                },
                result: Ok(Arc::clone(&image)),
            })
        };
        // An even older one that waited in the event queue, then the adopted one.
        for generation in [reload_generation - 1, adopted_generation] {
            let effect = complete(&mut session, generation);
            assert!(matches!(effect, DecodeEffect::None));
            assert!(!session.decoded_cache.contains(&key), "{generation}");
        }
        assert_eq!(demand_count(&queue_state), demands + usize::from(back));
        assert!(session.reloads.is_empty());

        // Later decodes of the file are used again.
        let effect = complete(&mut session, adopted_generation);
        assert_eq!(matches!(effect, DecodeEffect::Install(_)), back);
        assert_eq!(session.decoded_cache.contains(&key), !back);
    }
}

#[test]
fn a_failed_reload_also_outdates_earlier_decodes() {
    use DecodeQueueDisposition::{Promoted, Queued};
    let (fixture, _, image) = decoded_fixture();
    let next = Some(FolderDirection::Next);
    // The earlier decode has ended and waits in the event queue, or it is
    // still running when the restored file is opened.
    for running in [false, true] {
        let folder = TestTempDir::new("candela-failed-reload");
        let path = folder.path().join("image.jxl");
        let away = folder.path().join("away");
        std::fs::copy(&fixture, &path).unwrap();
        let queue = FakeDecodeQueue::new(Queued);
        let queue_state = Arc::clone(&queue.state);
        let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
        show(&mut session, &queue_state, &path, &image);
        session.reload();
        let (_, key, mut generation) = queue_state.lock().unwrap().demands.last().unwrap().clone();
        if running {
            queue_state.lock().unwrap().contained.insert(key.clone());
        }

        std::fs::rename(&path, &away).unwrap();
        session.reload();
        assert_eq!(
            error_notice(&mut session).as_deref(),
            Some("Failed to open image.jxl: not found")
        );
        assert!(!session.is_opening());

        // A renamed file keeps its size and time, so the key is the same.
        std::fs::rename(&away, &path).unwrap();
        if running {
            set_disposition(&queue_state, Promoted);
            assert!(session.select_path(path.clone(), next).is_none());
            set_disposition(&queue_state, Queued);
            generation = session.selection_generation;
        }
        let demands = demand_count(&queue_state);
        let effect = session.handle_decode_completion(DecodeCompletion {
            decode_time: Duration::from_millis(10),
            key: key.clone(),
            path: path.clone(),
            purpose: DecodePurpose::Demand {
                selection_generation: generation,
            },
            result: Ok(Arc::clone(&image)),
        });
        assert!(matches!(effect, DecodeEffect::None));
        assert!(!session.decoded_cache.contains(&key));
        if !running {
            assert!(session.select_path(path, next).is_none());
        }
        // Either way, one new decode was queued, and that one is shown.
        assert_eq!(demand_count(&queue_state), demands + 1);
        assert!(matches!(
            complete_demand(&mut session, &queue_state, Ok(Arc::clone(&image))),
            DecodeEffect::Install(_)
        ));
    }
}

#[test]
fn a_running_preload_does_not_bring_back_a_deleted_neighbor() {
    let (mut session, queue_state, image, preferred, _) = session_with_queued_neighbors();
    let running = queue_state.lock().unwrap().prefetches[0].clone();
    assert_eq!(running.0, preferred);
    let shown = session.current_path().unwrap().to_path_buf();

    session.forget_deleted(&preferred, &running.1);
    complete_prefetch(&mut session, &running, Ok(image));

    assert!(!session.decoded_cache.contains(&running.1));
    assert_eq!(session.current_path(), Some(shown.as_path()));
    assert_eq!(session.leave_deleted_image(), None);
    // The neighbors are looked up again, because there is a new one.
    assert!(session.begin_neighbor_lookup().is_some());
}

#[test]
fn a_file_deleted_by_another_path_while_it_opens_is_not_decoded_forever() {
    let (fixture, _, image) = decoded_fixture();
    let other = fixture_path("jxl/alpha.jxl");
    for (running, gone) in [(false, false), (false, true), (true, false), (true, true)] {
        let folder = TestTempDir::new("candela-deleted-alias");
        let path = folder.path().join("image.jxl");
        std::fs::copy(&fixture, &path).unwrap();
        // Like `C:\a.jxl` and `\\?\C:\a.jxl`: other paths, but the same key.
        let name = folder.path().file_name().unwrap();
        let alias = folder.path().join("..").join(name).join("image.jxl");
        let key = ImageKey::from_path(&path).unwrap();
        assert_ne!(alias, path);
        assert_eq!(ImageKey::from_path(&alias).unwrap(), key);

        let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
        let queue_state = Arc::clone(&queue.state);
        let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
        show(&mut session, &queue_state, &path, &image);
        show(&mut session, &queue_state, &other, &image);
        assert!(session.select_path(alias, None).is_none());
        if running {
            queue_state.lock().unwrap().contained.insert(key.clone());
        }
        if gone {
            std::fs::remove_file(&path).unwrap();
        }
        session.forget_deleted(&path, &key);

        // The first result is from before the deletion. A decode that was
        // running then could have taken over the next demand too.
        let outdated = 1 + usize::from(running);
        let demands = demand_count(&queue_state);
        for _ in 0..outdated {
            let effect = complete_demand(&mut session, &queue_state, Ok(Arc::clone(&image)));
            assert!(matches!(effect, DecodeEffect::None));
            assert!(session.is_opening());
        }
        assert_eq!(demand_count(&queue_state), demands + outdated);

        // The next one counts, whether the file is still there or not.
        let result = if gone {
            Err(DecodeError::Canceled)
        } else {
            Ok(Arc::clone(&image))
        };
        let effect = complete_demand(&mut session, &queue_state, result);
        assert_eq!(matches!(effect, DecodeEffect::StatusChanged), gone);
        assert_eq!(matches!(effect, DecodeEffect::Install(_)), !gone);
        assert!(!session.is_opening());
        assert_eq!(demand_count(&queue_state), demands + outdated);
        assert!(session.reloads.is_empty());
    }
}

#[test]
fn a_deleted_image_is_left_once_and_closed_if_nothing_replaces_it() {
    let (path, key, image) = decoded_fixture();
    let other = fixture_path("jxl/alpha.jxl");
    let next = Some(FolderDirection::Next);
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    assert_eq!(session.deletable_file(), None);
    show(&mut session, &queue_state, &path, &image);
    assert_eq!(session.leave_deleted_image(), None);
    assert_eq!(session.deletable_file(), Some((path.clone(), key.clone())));

    // The user went on before the file was gone, but that image is broken.
    session.select_path(other.clone(), next);
    session.forget_deleted(&path, &key);
    assert_eq!(session.leave_deleted_image(), None);
    complete_demand(&mut session, &queue_state, Err(DecodeError::Canceled));
    assert_eq!(
        session.leave_deleted_image(),
        Some(LeaveDeleted::OpenSuccessor)
    );
    // It is gone already.
    assert_eq!(session.deletable_file(), None);
    // The successor takes the place of the deleted image, not of the broken
    // one, where other navigation continues.
    assert_eq!(
        session.navigation_path.as_deref(),
        Some(fixture_path("jxl/alpha.jxl").as_path())
    );
    let request = session.begin_navigation(FolderTarget::Successor).unwrap();
    assert_eq!(request.source_path, path);
    assert_eq!(session.leave_deleted_image(), None);
    session.handle_navigation_result(
        request.generation,
        request.target,
        &request.source_path,
        Ok(None),
    );
    assert_eq!(session.leave_deleted_image(), Some(LeaveDeleted::Close));
    session.close_image();
    assert_eq!(session.leave_deleted_image(), None);
    assert!(!session.has_loaded_image());

    show(&mut session, &queue_state, &other, &image);
    assert_eq!(session.leave_deleted_image(), None);
    assert!(session.deletable_file().is_some());
}

/// Shows an image, deletes its file and finds `successor` for it.
fn session_with_successor(successor: &Path) -> (ImageSession, Arc<Mutex<FakeDecodeState>>) {
    let (path, key, image) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    show(&mut session, &queue_state, &path, &image);
    session.forget_deleted(&path, &key);
    find_successor(&mut session, successor);
    (session, queue_state)
}

fn find_successor(session: &mut ImageSession, successor: &Path) {
    let step = session.leave_deleted_image();
    assert_eq!(step, Some(LeaveDeleted::OpenSuccessor));
    let request = session.begin_navigation(FolderTarget::Successor).unwrap();
    let effect = session.handle_navigation_result(
        request.generation,
        request.target,
        &request.source_path,
        Ok(Some(FolderPosition {
            path: successor.to_path_buf(),
            index: 1,
            count: 1,
        })),
    );
    let NavigationEffect::Select {
        position,
        direction,
    } = effect
    else {
        panic!("the successor should be opened");
    };
    session.select_path(position.path, Some(direction));
}

#[test]
fn only_a_failed_successor_closes_a_deleted_image() {
    let successor = fixture_path("jxl/alpha.jxl");
    let clicked = fixture_path("jxl/grayscale.jxl");
    let failed = || Err(DecodeError::Canceled);

    let (mut session, queue_state) = session_with_successor(&successor);
    complete_demand(&mut session, &queue_state, failed());
    assert_eq!(session.leave_deleted_image(), Some(LeaveDeleted::Close));

    // The successor is deleted as well, while it is being opened. A new file
    // may have its name already.
    let (mut session, _) = session_with_successor(&successor);
    let key = ImageKey::from_path(&successor).unwrap();
    session.forget_deleted(&successor, &key);
    find_successor(&mut session, &clicked);
    assert!(session.is_opening());

    // The user clicks another image meanwhile, which cannot be opened.
    let (mut session, queue_state) = session_with_successor(&successor);
    session.select_path(clicked, Some(FolderDirection::Next));
    complete_demand(&mut session, &queue_state, failed());
    find_successor(&mut session, &successor);
    complete_demand(&mut session, &queue_state, failed());
    assert_eq!(session.leave_deleted_image(), Some(LeaveDeleted::Close));
}

/// A folder on a broken mount, or without the permission to search it, lists files
/// whose metadata cannot be read. A missing file stands in for one here.
#[test]
fn a_listed_successor_that_is_never_there_closes_the_deleted_image() {
    let unreadable = fixture_path("missing.jxl");
    let look_up = |session: &mut ImageSession, found: &Path| {
        assert_eq!(
            session.leave_deleted_image(),
            Some(LeaveDeleted::OpenSuccessor)
        );
        let request = session.begin_navigation(FolderTarget::Successor).unwrap();
        session.handle_navigation_result(
            request.generation,
            request.target,
            &request.source_path,
            Ok(Some(FolderPosition {
                path: found.to_path_buf(),
                index: 1,
                count: 1,
            })),
        )
    };

    let (mut session, queue_state) = session_with_successor(&unreadable);
    assert!(!session.is_opening());
    let demands = demand_count(&queue_state);
    let effect = look_up(&mut session, &unreadable);
    assert!(matches!(effect, NavigationEffect::StatusChanged));
    assert_eq!(session.leave_deleted_image(), Some(LeaveDeleted::Close));
    assert_eq!(demand_count(&queue_state), demands);
    // Why the image is gone.
    assert_eq!(
        error_notice(&mut session).as_deref(),
        Some("Failed to open missing.jxl: not found")
    );
    session.close_image();
    assert_eq!(session.leave_deleted_image(), None);

    // Another file is opened, and its own failure counts anew.
    let (mut session, _) = session_with_successor(&unreadable);
    let other = fixture_path("also-missing.jxl");
    let NavigationEffect::Select { position, .. } = look_up(&mut session, &other) else {
        panic!("another successor should be opened");
    };
    session.select_path(position.path, Some(FolderDirection::Next));
    let effect = look_up(&mut session, &other);
    assert!(matches!(effect, NavigationEffect::StatusChanged));
    assert_eq!(session.leave_deleted_image(), Some(LeaveDeleted::Close));

    // The user opens an image in between, which fails too. That starts over.
    let (mut session, _) = session_with_successor(&unreadable);
    assert_eq!(
        session.leave_deleted_image(),
        Some(LeaveDeleted::OpenSuccessor)
    );
    session.select_path(other, Some(FolderDirection::Next));
    let effect = look_up(&mut session, &unreadable);
    assert!(matches!(effect, NavigationEffect::Select { .. }));
}

#[test]
fn a_search_without_a_result_keeps_the_pending_open_in_the_title() {
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    session.current_path = Some(fixture_path("jxl/alpha.jxl"));
    session.select_path(fixture_path("jxl/ramp-pq-1000.jxl"), None);
    let opening = Some("Opening ramp-pq-1000.jxl…".to_owned());
    assert_eq!(session.status_message(), opening);

    let request = session.begin_navigation(FolderDirection::Next).unwrap();
    assert_eq!(
        session.status_message().as_deref(),
        Some("Looking for the next image…")
    );
    let progress = session.progress().unwrap();
    assert_eq!(progress.text, "Still looking for the next image…");
    let open = session.pending_open.as_mut().unwrap();
    open.started = open.started.checked_sub(Duration::from_secs(10)).unwrap();
    session.handle_navigation_result(
        request.generation,
        request.target,
        &request.source_path,
        Ok(None),
    );
    assert_eq!(session.status_message(), opening);
    // The search does not start its time over.
    let progress = session.progress().unwrap();
    assert_eq!(progress.text, "Still opening ramp-pq-1000.jxl…");
    assert!(progress.age >= Duration::from_secs(10));
}

#[test]
fn navigation_continues_from_a_file_that_is_still_opening() {
    let (path, _, image) = decoded_fixture();
    let opening = fixture_path("jxl/alpha.jxl");
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    let start = |session: &mut ImageSession| {
        let request = session.begin_navigation(FolderDirection::Next).unwrap();
        request.source_path
    };
    // The first image is still opening.
    session.select_path(opening.clone(), None);
    assert_eq!(start(&mut session), opening);

    show(&mut session, &queue_state, &path, &image);
    session.select_path(opening.clone(), Some(FolderDirection::Next));
    assert_eq!(start(&mut session), opening);

    // A dropped file does not move navigation before it is shown.
    session.select_path(opening, None);
    assert_eq!(start(&mut session), path);
}

#[test]
fn navigation_continues_from_a_file_that_failed_to_open() {
    let (path, _, image) = decoded_fixture();
    let failed = fixture_path("jxl/alpha.jxl");
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    let start = |session: &mut ImageSession| {
        let request = session.begin_navigation(FolderDirection::Next).unwrap();
        request.source_path
    };
    let fail = |session: &mut ImageSession, direction| {
        session.select_path(failed.clone(), direction);
        complete_demand(session, &queue_state, Err(DecodeError::Canceled));
    };
    fail(&mut session, None);
    assert_eq!(start(&mut session), failed);

    show(&mut session, &queue_state, &path, &image);
    assert_eq!(start(&mut session), path);

    // A dropped file does not move navigation away from the shown image.
    fail(&mut session, None);
    assert_eq!(start(&mut session), path);

    fail(&mut session, Some(FolderDirection::Next));
    assert_eq!(start(&mut session), failed);

    // If the failed file was deleted, continue from the shown image.
    session.navigation_path = Some(fixture_path("missing.jxl"));
    assert_eq!(start(&mut session), path);
}

#[test]
fn a_selection_ends_only_when_another_image_is_shown() {
    let (path, _, image) = decoded_fixture();
    let other = fixture_path("jxl/alpha.jxl");
    let selection = FolderScope::of_images(&[path.clone(), fixture_path("jxl/icc.jxl")]);
    assert_ne!(selection, FolderScope::Folder);
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    let start = |session: &mut ImageSession| {
        let request = session.begin_navigation(FolderDirection::Next).unwrap();
        (request.source_path, request.scope)
    };
    let selected = (path.clone(), selection.clone());

    // Its first image is still opening, and then fails. Navigation goes on.
    session.select_in_scope(path.clone(), selection.clone());
    assert_eq!(start(&mut session), selected);
    complete_demand(&mut session, &queue_state, Err(DecodeError::Canceled));
    assert_eq!(start(&mut session), selected);

    // Steps and reloads stay in it.
    session.select_path(path.clone(), Some(FolderDirection::Next));
    let effect = complete_demand(&mut session, &queue_state, Ok(Arc::clone(&image)));
    let DecodeEffect::Install(install) = effect else {
        panic!("the image should be ready to install");
    };
    session.commit_install(install, false);
    assert_eq!(start(&mut session), selected);
    assert_eq!(session.reload(), Some(path.clone()));
    assert_eq!(start(&mut session), selected);
    session.schedule_neighbor_prefetch(ImageKey::from_path(&path).unwrap(), path.clone(), None);
    session.pending_open = None;
    assert_eq!(session.begin_neighbor_lookup().unwrap().scope, selection);

    // A dropped file ends it, but only once it is shown.
    session.select_path(other.clone(), None);
    assert_eq!(start(&mut session), selected);
    complete_demand(&mut session, &queue_state, Err(DecodeError::Canceled));
    assert_eq!(start(&mut session), selected);
    show(&mut session, &queue_state, &other, &image);
    assert_eq!(start(&mut session), (other, FolderScope::Folder));
}

#[test]
fn a_failed_open_keeps_a_selection_that_shows_nothing() {
    let (path, _, image) = decoded_fixture();
    let other = fixture_path("jxl/alpha.jxl");
    let selection = FolderScope::of_images(&[path.clone(), fixture_path("jxl/icc.jxl")]);
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    let start = |session: &mut ImageSession| {
        let request = session.begin_navigation(FolderDirection::Next).unwrap();
        (request.source_path, request.scope)
    };
    let selected = (path.clone(), selection.clone());
    session.select_in_scope(path, selection);
    complete_demand(&mut session, &queue_state, Err(DecodeError::Canceled));

    // It cannot be identified, is still opening, fails to decode, or is canceled.
    session.select_path(fixture_path("missing.jxl"), None);
    assert_eq!(start(&mut session), selected);
    session.select_path(other.clone(), None);
    assert_eq!(start(&mut session), selected);
    complete_demand(&mut session, &queue_state, Err(DecodeError::Canceled));
    assert_eq!(start(&mut session), selected);
    session.select_path(other.clone(), None);
    session.cancel_open();
    assert_eq!(start(&mut session), selected);

    show(&mut session, &queue_state, &other, &image);
    assert_eq!(start(&mut session), (other.clone(), FolderScope::Folder));

    // Without a file to go on from, the selection leads nowhere.
    let gone = FolderScope::Selection([fixture_path("missing.jxl"), other.clone()].into());
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    session.select_in_scope(fixture_path("missing.jxl"), gone);
    session.select_path(other.clone(), None);
    assert_eq!(start(&mut session), (other, FolderScope::Folder));
}

/// The key was pressed while a dropped file was still opening.
#[test]
fn a_search_in_a_selection_that_ended_opens_nothing() {
    let (path, _, image) = decoded_fixture();
    let next = fixture_path("jxl/icc.jxl");
    let other = fixture_path("jxl/alpha.jxl");
    let selection = FolderScope::of_images(&[path.clone(), next.clone()]);
    assert_ne!(selection, FolderScope::Folder);
    // In a folder, the key that was pressed last wins in either order.
    for (scope, shown_first, opens) in [
        (selection.clone(), true, false),
        (selection, false, true),
        (FolderScope::Folder, true, true),
        (FolderScope::Folder, false, true),
    ] {
        let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
        let queue_state = Arc::clone(&queue.state);
        let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
        session.select_in_scope(path.clone(), scope.clone());
        let install = |session: &mut ImageSession| {
            let effect = complete_demand(session, &queue_state, Ok(Arc::clone(&image)));
            let DecodeEffect::Install(install) = effect else {
                panic!("the image should be ready to install");
            };
            session.commit_install(install, false);
        };
        install(&mut session);

        session.select_path(other.clone(), None);
        let request = session.begin_navigation(FolderDirection::Next).unwrap();
        assert_eq!(request.scope, scope);
        if shown_first {
            install(&mut session);
            assert_eq!(session.search_target().is_some(), opens);
        }
        let position = FolderPosition {
            path: next.clone(),
            index: 2,
            count: 2,
        };
        let effect = session.handle_navigation_result(
            request.generation,
            request.target,
            &request.source_path,
            Ok(Some(position)),
        );
        let case = format!("{scope:?}, shown first: {shown_first}");
        assert_eq!(
            matches!(effect, NavigationEffect::Select { .. }),
            opens,
            "{case}"
        );
        assert_eq!(session.search_target(), None, "{case}");
    }
}

#[test]
fn the_end_of_a_selection_is_not_called_the_end_of_the_folder() {
    let (path, _, _) = decoded_fixture();
    let selection = FolderScope::of_images(&[path.clone(), fixture_path("jxl/icc.jxl")]);
    for (scope, notice) in [
        (FolderScope::Folder, "No next image in this folder"),
        (selection, "No next image in this selection"),
    ] {
        let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
        let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
        session.select_in_scope(path.clone(), scope);
        let request = session.begin_navigation(FolderDirection::Next).unwrap();
        session.handle_navigation_result(
            request.generation,
            request.target,
            &request.source_path,
            Ok(None),
        );
        assert_eq!(session.take_notice(), Some(Notice::info(notice)));
    }
}

#[test]
fn navigation_start_failure_only_updates_the_matching_request() {
    let (path, _, _) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    session.current_path = Some(path);
    let stale = session.begin_navigation(FolderDirection::Next).unwrap();
    let current = session.begin_navigation(FolderDirection::Previous).unwrap();
    let current_status = session.status_message();

    session.navigation_start_failed(&stale, &"stale thread failure");
    assert_eq!(session.status_message(), current_status);
    assert_eq!(session.take_notice(), None);

    session.navigation_start_failed(&current, &"thread unavailable");
    assert_eq!(session.status_message(), None);
    assert_eq!(
        error_notice(&mut session).as_deref(),
        Some("Failed to inspect the image folder")
    );
}

#[test]
fn rejected_install_shows_a_short_error() {
    let (path, key, image) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    session.decoded_cache.commit_current(
        key,
        CachedDecodedImage::new(image, Duration::from_millis(25)),
    );
    let Some(install) = session.select_path(path, None) else {
        panic!("the cached image should be ready to install");
    };

    session.reject_install(&install);

    assert_eq!(
        error_notice(&mut session).as_deref(),
        Some("Failed to display ramp-pq-1000.jxl")
    );
    assert!(matches!(
        &session.current_image_presentation,
        ImagePresentationState::Pending(None)
    ));
}

#[test]
fn presentation_cancellation_discards_only_the_pending_timing() {
    let (path, key, image) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    session.decoded_cache.commit_current(
        key,
        CachedDecodedImage::new(Arc::clone(&image), Duration::from_millis(5)),
    );
    let Some(install) = session.select_path(path, None) else {
        panic!("the cached image should be ready to install");
    };
    session.commit_install(install, true);

    session.cancel_pending_presentation();

    assert!(session.finish_presentation().is_none());
    assert!(!session.current_image_was_presented());
    assert!(session.has_loaded_image());
    assert!(
        session
            .take_decoded_image()
            .is_some_and(|current| Arc::ptr_eq(&current, &image))
    );
}

#[test]
fn prefetch_uses_navigation_direction_and_defaults_to_next() {
    let neighbors = || NeighborPaths {
        previous: Some(PathBuf::from("previous.jxl")),
        next: Some(PathBuf::from("next.jxl")),
    };
    assert_eq!(
        ordered_neighbor_paths(neighbors(), None),
        [
            Some(PathBuf::from("next.jxl")),
            Some(PathBuf::from("previous.jxl"))
        ]
    );
    assert_eq!(
        ordered_neighbor_paths(neighbors(), Some(FolderDirection::Previous)),
        [
            Some(PathBuf::from("previous.jxl")),
            Some(PathBuf::from("next.jxl"))
        ]
    );
    assert_eq!(
        ordered_neighbor_paths(neighbors(), Some(FolderDirection::Next)),
        [
            Some(PathBuf::from("next.jxl")),
            Some(PathBuf::from("previous.jxl"))
        ]
    );
}

fn gain_map_fixture(rendition: Rendition) -> (PathBuf, ImageKey, Arc<DecodedImage>) {
    let path = fixture_path("jxl/pattern-gain-map.jxl");
    let key = ImageKey::from_path(&path).unwrap();
    let image = xl_view::decode::decode_memory_with_rendition(
        &std::fs::read(&path).unwrap(),
        DecodeLimits::from_memory_ceiling_mib(256),
        rendition,
    )
    .unwrap();
    (path, key, image)
}

/// Completes the pending demand decode with `result`.
fn complete_demand(
    session: &mut ImageSession,
    queue_state: &Mutex<FakeDecodeState>,
    result: xl_view::decode::DecodeResult,
) -> DecodeEffect {
    let (path, key, selection_generation) = queue_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .demands
        .last()
        .expect("a demand decode was queued")
        .clone();
    session.handle_decode_completion(DecodeCompletion {
        decode_time: Duration::from_millis(10),
        key,
        path,
        purpose: DecodePurpose::Demand {
            selection_generation,
        },
        result,
    })
}

/// Opens `path` and installs `image` as its decode result.
fn show(
    session: &mut ImageSession,
    queue_state: &Mutex<FakeDecodeState>,
    path: &Path,
    image: &Arc<DecodedImage>,
) {
    assert!(session.select_path(path.to_owned(), None).is_none());
    let DecodeEffect::Install(install) =
        complete_demand(session, queue_state, Ok(Arc::clone(image)))
    else {
        panic!("the current demand should be ready to install");
    };
    assert!(!install.preserves_view());
    session.commit_install(install, false);
}

fn demand_count(queue_state: &Mutex<FakeDecodeState>) -> usize {
    queue_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .demands
        .len()
}

/// Calls `sync_rendition` and reports whether it queued a swap decode.
fn sync_queues_swap(
    session: &mut ImageSession,
    queue_state: &Mutex<FakeDecodeState>,
    rendition: Rendition,
) -> bool {
    let before = demand_count(queue_state);
    session.sync_rendition(rendition);
    demand_count(queue_state) > before
}

#[test]
fn an_hdr_display_swaps_in_the_hdr_image_and_keeps_the_view_and_neighbors() {
    let (path, key, sdr) = gain_map_fixture(Rendition::Sdr);
    let (_, _, hdr) = gain_map_fixture(Rendition::Hdr);
    let (_, neighbor_key, neighbor) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(256 * 1024 * 1024, queue);
    show(&mut session, &queue_state, &path, &sdr);
    assert!(session.decoded_cache.admit_inactive(
        neighbor_key.clone(),
        CachedDecodedImage::new(neighbor, Duration::from_millis(5)),
        &[],
    ));

    // A session starts with the SDR base image, which suits an SDR display.
    assert!(!sync_queues_swap(
        &mut session,
        &queue_state,
        Rendition::Sdr
    ));
    assert_eq!(demand_count(&queue_state), 1);

    assert!(sync_queues_swap(&mut session, &queue_state, Rendition::Hdr));
    {
        let state = queue_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(state.renditions, [Rendition::Hdr]);
        assert_eq!(state.demands.len(), 2);
        assert_eq!(state.demands[1].1, key);
    }
    // The shown image stays in place, without a status, while it is decoded again.
    assert!(session.status_message().is_none());
    assert!(!session.is_opening());
    assert!(session.has_loaded_image());
    // Repeated checks, as on every redraw, do not queue the swap again.
    assert!(!sync_queues_swap(
        &mut session,
        &queue_state,
        Rendition::Hdr
    ));
    assert_eq!(demand_count(&queue_state), 2);

    let DecodeEffect::Install(install) = complete_demand(&mut session, &queue_state, Ok(hdr))
    else {
        panic!("the swap should be ready to install");
    };
    assert!(install.preserves_view());
    session.commit_install(install, false);

    assert!(matches!(
        session.loaded_image().unwrap().gain_map,
        Some(xl_view::decode::GainMapStatus::Applied { .. })
    ));
    // Opening a file clears the cache. A swap must not.
    assert!(session.decoded_cache.contains(&neighbor_key));
    assert!(!sync_queues_swap(
        &mut session,
        &queue_state,
        Rendition::Hdr
    ));

    // Back on an SDR display, the HDR image is swapped for the base image.
    assert!(sync_queues_swap(&mut session, &queue_state, Rendition::Sdr));
    assert_eq!(demand_count(&queue_state), 3);
}

#[test]
fn images_without_a_gain_map_are_never_decoded_again() {
    let (path, _, image) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(64 * 1024 * 1024, queue);
    show(&mut session, &queue_state, &path, &image);

    assert!(!sync_queues_swap(
        &mut session,
        &queue_state,
        Rendition::Hdr
    ));
    assert!(!sync_queues_swap(
        &mut session,
        &queue_state,
        Rendition::Sdr
    ));

    assert_eq!(demand_count(&queue_state), 1);
}

#[test]
fn a_failed_swap_keeps_the_image_and_waits_for_the_next_display_change() {
    let (path, _, sdr) = gain_map_fixture(Rendition::Sdr);
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(256 * 1024 * 1024, queue);
    show(&mut session, &queue_state, &path, &sdr);
    assert!(sync_queues_swap(&mut session, &queue_state, Rendition::Hdr));

    assert!(matches!(
        complete_demand(&mut session, &queue_state, Err(DecodeError::Canceled)),
        DecodeEffect::None
    ));

    assert!(session.has_loaded_image());
    assert!(session.status_message().is_none());
    assert_eq!(
        error_notice(&mut session).as_deref(),
        Some("Failed to update pattern-gain-map.jxl for this display")
    );
    assert!(session.pending_open.is_none());
    // No retry on the following redraws.
    assert!(!sync_queues_swap(
        &mut session,
        &queue_state,
        Rendition::Hdr
    ));
    assert_eq!(demand_count(&queue_state), 2);
    // The display changing again allows another attempt.
    assert!(!sync_queues_swap(
        &mut session,
        &queue_state,
        Rendition::Sdr
    ));
    assert!(sync_queues_swap(&mut session, &queue_state, Rendition::Hdr));
    assert_eq!(demand_count(&queue_state), 3);
}

#[test]
fn a_rejected_swap_install_keeps_the_image_and_waits_for_the_next_display_change() {
    let (path, _, sdr) = gain_map_fixture(Rendition::Sdr);
    let (_, _, hdr) = gain_map_fixture(Rendition::Hdr);
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(256 * 1024 * 1024, queue);
    show(&mut session, &queue_state, &path, &sdr);
    assert!(sync_queues_swap(&mut session, &queue_state, Rendition::Hdr));
    let DecodeEffect::Install(install) = complete_demand(&mut session, &queue_state, Ok(hdr))
    else {
        panic!("the swap should be ready to install");
    };

    session.reject_install(&install);

    assert_eq!(
        error_notice(&mut session).as_deref(),
        Some("Failed to update pattern-gain-map.jxl for this display")
    );
    assert!(session.has_loaded_image());
    // No retry on the following redraws.
    assert!(!sync_queues_swap(
        &mut session,
        &queue_state,
        Rendition::Hdr
    ));
}

#[test]
fn a_pending_open_takes_precedence_over_a_swap() {
    let (path, _, sdr) = gain_map_fixture(Rendition::Sdr);
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(256 * 1024 * 1024, queue);
    show(&mut session, &queue_state, &path, &sdr);
    assert!(
        session
            .select_path(fixture_path("jxl/alpha.jxl"), None)
            .is_none()
    );

    assert!(!sync_queues_swap(
        &mut session,
        &queue_state,
        Rendition::Hdr
    ));

    assert_eq!(demand_count(&queue_state), 2);
    assert!(
        session
            .pending_open
            .as_ref()
            .is_some_and(|context| !context.rendition_swap)
    );
}

#[test]
fn cached_images_of_the_other_rendition_are_dropped_and_decoded_again() {
    let (path, key, sdr) = gain_map_fixture(Rendition::Sdr);
    let (_, ordinary_key, ordinary) = decoded_fixture();
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(256 * 1024 * 1024, queue);
    let cached = || CachedDecodedImage::new(Arc::clone(&sdr), Duration::from_millis(5));
    assert!(
        session
            .decoded_cache
            .admit_inactive(key.clone(), cached(), &[])
    );
    assert!(session.decoded_cache.admit_inactive(
        ordinary_key.clone(),
        CachedDecodedImage::new(ordinary, Duration::from_millis(5)),
        &[],
    ));

    // The display turns out to be HDR: the base image is not what it shows.
    session.sync_rendition(Rendition::Hdr);
    assert!(!session.decoded_cache.contains(&key));
    assert!(session.decoded_cache.contains(&ordinary_key));

    // One that is still cached, or arrives late, is not used either.
    assert!(
        session
            .decoded_cache
            .admit_inactive(key.clone(), cached(), &[])
    );
    assert!(
        session
            .select_path(path.clone(), Some(FolderDirection::Next))
            .is_none()
    );
    assert_eq!(demand_count(&queue_state), 1);

    let mut session = ImageSession::with_decode_queue(
        256 * 1024 * 1024,
        FakeDecodeQueue::new(DecodeQueueDisposition::Queued),
    );
    session.sync_rendition(Rendition::Hdr);
    session.handle_decode_completion(DecodeCompletion {
        decode_time: Duration::from_millis(10),
        key: key.clone(),
        path,
        purpose: DecodePurpose::Demand {
            selection_generation: 99,
        },
        result: Ok(sdr),
    });
    assert!(!session.decoded_cache.contains(&key));
}

#[test]
fn failed_navigation_and_rejected_install_preserve_committed_animation_summary() {
    let queue = FakeDecodeQueue::new(DecodeQueueDisposition::Queued);
    let queue_state = Arc::clone(&queue.state);
    let mut session = ImageSession::with_decode_queue(256 * 1024 * 1024, queue);
    let (path, key, image) = decoded_fixture();

    assert!(session.select_path(path.clone(), None).is_none());
    let generation = queue_state.lock().unwrap().demands[0].2;
    let DecodeEffect::Install(install) = session.handle_decode_completion(DecodeCompletion {
        decode_time: Duration::from_millis(5),
        key: key.clone(),
        path: path.clone(),
        purpose: DecodePurpose::Demand {
            selection_generation: generation,
        },
        result: Ok(Arc::clone(&image)),
    }) else {
        panic!("initial image should install");
    };
    session.commit_install(install, false);
    session.set_animation_info(Some("Frame 1 / 4 (50 ms) · Playing".to_owned()));

    let has_animation_row = |s: &ImageSession| {
        s.loaded_image().is_some_and(|loaded| {
            loaded
                .sections
                .iter()
                .flat_map(|section| section.rows.iter())
                .any(|row| {
                    matches!(
                        row,
                        crate::ui::InfoRow::Text(label, value)
                            if label == "Animation" && value.contains("Playing")
                    )
                })
        })
    };
    assert!(has_animation_row(&session));

    // 1. Navigating to a missing path fails ImageKey::from_path -> committed image & animation row survive.
    let missing = path.with_file_name("does-not-exist-candela.jxl");
    assert!(
        session
            .select_path(missing, Some(FolderDirection::Next))
            .is_none()
    );
    assert!(error_notice(&mut session).is_some());
    assert_eq!(session.current_key(), Some(&key));
    assert!(has_animation_row(&session));

    // 2. Navigating to an unreadable/corrupt file whose decode fails -> committed image & animation row survive.
    let other_path = fixture_path("jxl/pattern-srgb.jxl");
    let other_key = ImageKey::from_path(&other_path).unwrap();
    assert!(
        session
            .select_path(other_path.clone(), Some(FolderDirection::Next))
            .is_none()
    );
    let next_gen = queue_state.lock().unwrap().demands.last().unwrap().2;
    assert!(matches!(
        session.handle_decode_completion(DecodeCompletion {
            decode_time: Duration::from_millis(2),
            key: other_key.clone(),
            path: other_path.clone(),
            purpose: DecodePurpose::Demand {
                selection_generation: next_gen,
            },
            result: Err(DecodeError::InvalidDimensions {
                width: 0,
                height: 0,
            }),
        }),
        DecodeEffect::StatusChanged
    ));
    assert!(error_notice(&mut session).is_some());
    assert_eq!(session.current_key(), Some(&key));
    assert!(has_animation_row(&session));

    // 3. Rejecting a GPU install preserves the previously committed image & animation row.
    assert!(
        session
            .select_path(other_path.clone(), Some(FolderDirection::Next))
            .is_none()
    );
    let reject_gen = queue_state.lock().unwrap().demands.last().unwrap().2;
    let DecodeEffect::Install(bad_install) = session.handle_decode_completion(DecodeCompletion {
        decode_time: Duration::from_millis(2),
        key: other_key,
        path: other_path,
        purpose: DecodePurpose::Demand {
            selection_generation: reject_gen,
        },
        result: Ok(image),
    }) else {
        panic!("expected install ready for rejection test");
    };
    session.reject_install(&bad_install);
    assert_eq!(session.current_key(), Some(&key));
    assert!(has_animation_row(&session));
}

/// The text of the error notice waiting for the UI.
fn error_notice(session: &mut ImageSession) -> Option<String> {
    session
        .take_notice()
        .filter(|notice| notice.level == NoticeLevel::Error)
        .map(|notice| notice.text)
}
