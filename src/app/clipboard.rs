//! Copies the shown image and its path to the clipboard, and pastes images from
//! it. Images are read, encoded and decoded on threads of their own.

use std::fmt;
use std::io::{self, BufRead};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use winit::data_transfer::{
    DataTransferId, DataTransferSend, DataTransferSendBuilder, SendData, TransferType, TypeHint,
    TypedData,
};
use winit::event_loop::AsyncRequestSerial;
use xl_view::decode::{
    DecodeError, DecodeLimits, DecodedImage, ImageKey, Rendition, SUPPORTED_EXTENSIONS,
    decode_file_with_rendition, decode_memory_with_rendition,
};
use xl_view::units::{mib_to_usize_bytes, u64_from_usize};

use crate::diagnostics::panic_payload_message;

use super::files::{dropped_file_path, is_selectable_image_path, open_failure};
use super::session::decode_failure_reason;

mod encode;

pub(super) use self::encode::CopySource;

const MAX_IMAGE_BYTES: usize = mib_to_usize_bytes(256);
/// Limit the file list because a paste opens only the first usable image.
const MAX_URI_LIST_BYTES: usize = mib_to_usize_bytes(1);
const MAX_URIS: usize = 1024;
pub(super) const UNREADABLE_CLIPBOARD: &str = "Failed to paste: the clipboard could not be read";
pub(super) const NO_SUPPORTED_IMAGE: &str = "Failed to open the files: no supported image";
const PNG: TypeHint = TypeHint::Image {
    extension_hint: Some("png"),
};

/// Numbers the copies of all windows, which share one clipboard.
///
/// INVARIANT: only the copy that was requested last, in any window, may write to the clipboard.
/// The generation of a [`BackgroundTask`] knows only the copies of its own window
/// (`a_late_image_never_replaces_a_path_copied_in_another_window`,
/// `a_late_image_never_replaces_an_image_copied_in_another_window`).
#[derive(Clone, Debug, Default)]
pub(super) struct CopyOrder(Arc<AtomicU64>);

impl CopyOrder {
    /// Makes a new copy the last one and returns its number.
    fn next(&self) -> u64 {
        self.0.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn is_last(&self, number: u64) -> bool {
        self.0.load(Ordering::Relaxed) == number
    }
}

pub(super) struct Clipboard {
    pub(super) copy: BackgroundTask,
    copy_order: CopyOrder,
    /// Of the last copy in this window.
    copy_number: u64,
    pub(super) paste: BackgroundTask,
    pub(super) pending_paste: Option<PendingPaste>,
    pub(super) decode_limits: DecodeLimits,
}

impl Clipboard {
    pub(super) fn new(decode_limits: DecodeLimits, copy_order: CopyOrder) -> Self {
        Self {
            copy: BackgroundTask::new("candela-copy"),
            copy_order,
            copy_number: 0,
            paste: BackgroundTask::new("candela-paste"),
            pending_paste: None,
            decode_limits,
        }
    }

    /// Supersedes the pending copies of all other windows. A copy that fails at once must not
    /// call this, because it leaves the clipboard to them.
    pub(super) fn note_copy(&mut self) {
        self.copy_number = self.copy_order.next();
    }

    /// Whether the result of a copied image may still be used.
    #[must_use]
    pub(super) fn finish_copy(&mut self, generation: u64) -> bool {
        self.copy.finish(generation) && self.copy_order.is_last(self.copy_number)
    }

    /// Returns whether the caller must also cancel a pending file open.
    #[must_use]
    pub(super) fn cancel_paste(&mut self) -> bool {
        self.paste.cancel();
        let paste = self.pending_paste.take();
        paste.is_some_and(|paste| paste.is_opening_file())
    }
}

/// INVARIANT: A paste owns every step from file search to image fallback, so cancellation
/// covers them all (`a_search_among_pasted_files_ends_with_its_paste`).
#[derive(Debug, Eq, PartialEq)]
pub(super) struct PendingPaste {
    pub(super) id: DataTransferId,
    pub(super) stage: PasteStage,
    /// Report the file error only if the clipboard image also fails.
    pub(super) failure: Option<String>,
}

#[derive(Debug, Eq, PartialEq)]
pub(super) enum PasteStage {
    FetchingFiles(AsyncRequestSerial),
    /// Retry the remaining paths after an open fails.
    SearchingFiles,
    OpeningFile {
        path: PathBuf,
        rest: Vec<PathBuf>,
    },
    FetchingImage(AsyncRequestSerial),
}

impl PendingPaste {
    pub(super) fn is_opening_file(&self) -> bool {
        matches!(self.stage, PasteStage::OpeningFile { .. })
    }
}

#[derive(Debug, thiserror::Error)]
pub(super) enum ClipboardError {
    #[error("canceled")]
    Canceled,
    #[error("the image is too large")]
    TooLarge,
    #[error("out of memory")]
    OutOfMemory,
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Encode(#[from] png::EncodingError),
    #[error(transparent)]
    Decode(#[from] DecodeError),
}

impl ClipboardError {
    /// Keep the full error in the log and show only a short reason in the toast.
    pub(super) fn reason(&self) -> Option<String> {
        match self {
            Self::TooLarge | Self::OutOfMemory => Some(self.to_string()),
            Self::Decode(error) => Some(decode_failure_reason(error)),
            Self::Canceled | Self::Io(_) | Self::Encode(_) => None,
        }
    }

    /// Whether the data is still on its way. Winit reports it once more then.
    pub(super) fn is_not_ready(&self) -> bool {
        matches!(self, Self::Io(error) if is_not_ready(error))
    }
}

pub(super) fn is_not_ready(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::Deadlock
    )
}

/// Tells running work that nobody needs its result any more.
#[derive(Clone, Debug, Default)]
pub(super) struct Canceled(Arc<AtomicBool>);

impl Canceled {
    pub(super) fn set(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub(super) fn is_set(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    fn check(&self) -> Result<(), ClipboardError> {
        if self.is_set() {
            Err(ClipboardError::Canceled)
        } else {
            Ok(())
        }
    }
}

type Job = Box<dyn FnOnce() + Send>;

#[derive(Default)]
struct JobQueue {
    next: Option<Job>,
    has_thread: bool,
}

/// INVARIANT: Each job can hold an image through an uninterruptible codec call.
/// Allow one running job and one pending job (`only_the_latest_work_runs_and_delivers`).
pub(super) struct BackgroundTask {
    thread_name: &'static str,
    queue: Arc<Mutex<JobQueue>>,
    generation: u64,
    current: Option<Canceled>,
}

impl BackgroundTask {
    pub(super) fn new(thread_name: &'static str) -> Self {
        Self {
            thread_name,
            queue: Arc::default(),
            generation: 0,
            current: None,
        }
    }

    /// Supersede earlier jobs. Call [`Self::finish`] for every delivered result,
    /// including `None` after a panic, which is logged here. The caller tells the user
    /// (`a_paste_that_crashes_is_reported_and_the_next_one_works`, `a_failed_copy_is_reported`).
    pub(super) fn start<T>(
        &mut self,
        work: impl FnOnce(&Canceled) -> T + Send + 'static,
        deliver: impl FnOnce(u64, Option<T>) + Send + 'static,
    ) -> io::Result<()> {
        self.cancel();
        let generation = self.generation;
        let canceled = Canceled::default();
        let thread_name = self.thread_name;
        self.current = Some(canceled.clone());
        let job = Box::new(move || {
            if canceled.is_set() {
                return;
            }
            let result = match panic::catch_unwind(AssertUnwindSafe(|| work(&canceled))) {
                Ok(result) => Some(result),
                Err(payload) => {
                    let message = panic_payload_message(&*payload);
                    tracing::error!(task = thread_name, panic_message = %message, "background work crashed");
                    None
                }
            };
            if !canceled.is_set() {
                deliver(generation, result);
            }
        });
        let mut queue = lock(&self.queue);
        queue.next = Some(job);
        if !queue.has_thread {
            let shared = Arc::clone(&self.queue);
            let spawned = std::thread::Builder::new()
                .name(self.thread_name.to_owned())
                .spawn(move || run_jobs(&shared));
            if let Err(error) = spawned {
                drop(queue);
                self.cancel();
                return Err(error);
            }
            queue.has_thread = true;
        }
        Ok(())
    }

    /// Check the generation even after delivery because cancellation can race with it.
    pub(super) fn finish(&mut self, generation: u64) -> bool {
        generation == self.generation && self.current.take().is_some()
    }

    pub(super) fn cancel(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if let Some(canceled) = self.current.take() {
            canceled.set();
        }
        lock(&self.queue).next = None;
    }

    pub(super) const fn is_running(&self) -> bool {
        self.current.is_some()
    }
}

impl Drop for BackgroundTask {
    /// Does not wait for running work, like the decode coordinator.
    fn drop(&mut self) {
        self.cancel();
    }
}

fn lock(queue: &Mutex<JobQueue>) -> MutexGuard<'_, JobQueue> {
    queue.lock().unwrap_or_else(PoisonError::into_inner)
}

fn run_jobs(queue: &Mutex<JobQueue>) {
    loop {
        let job = {
            let mut queue = lock(queue);
            let Some(job) = queue.next.take() else {
                queue.has_thread = false;
                return;
            };
            job
        };
        job();
    }
}

pub(super) struct CopyJob {
    /// The shown file, unless the image was pasted.
    pub(super) file: Option<(String, ImageKey)>,
    pub(super) source: CopySource,
    /// Set if `source` is the HDR image of a gain map file. Then the file is decoded
    /// again within these limits, because a copy shows its SDR image.
    pub(super) sdr_limits: Option<DecodeLimits>,
}

impl CopyJob {
    pub(super) fn run(mut self, canceled: &Canceled) -> Result<CopiedImage, ClipboardError> {
        let mut png = None;
        let still_file = self.file.as_ref().filter(|_| self.source.is_still());
        if let (Some((_, key)), Some(limits)) = (still_file, self.sdr_limits) {
            match decode_sdr(key, limits, canceled) {
                Ok(source) => self.source = source,
                Err(ClipboardError::Canceled) => return Err(ClipboardError::Canceled),
                Err(error) => {
                    // The HDR pixels are still in memory, and are tone mapped.
                    tracing::debug!(%error, "failed to decode the SDR image of the copied file");
                }
            }
        } else if let Some((_, key)) = still_file {
            png = match encode::read_plain_png(key, MAX_IMAGE_BYTES, canceled) {
                Ok(png) => png,
                Err(ClipboardError::Canceled) => return Err(ClipboardError::Canceled),
                Err(error) => {
                    // The pixels are still in memory.
                    tracing::debug!(%error, "failed to read the copied file");
                    None
                }
            };
        }
        let png = match png {
            Some(png) => png,
            None => encode::encode_png(&self.source, MAX_IMAGE_BYTES, canceled)?,
        };
        Ok(CopiedImage {
            uri: self.file.map(|(uri, _)| uri),
            png: png.into_boxed_slice(),
        })
    }
}

/// Decodes the SDR image of the file that `key` identifies. This blocks.
///
/// INVARIANT: a file that was overwritten is another image, which must not be copied
/// instead of the shown one (`a_gain_map_file_is_copied_as_its_sdr_image`).
fn decode_sdr(
    key: &ImageKey,
    limits: DecodeLimits,
    canceled: &Canceled,
) -> Result<CopySource, ClipboardError> {
    let path = &key.normalized_path;
    let check = || {
        canceled.check()?;
        if ImageKey::from_path(path)? != *key {
            return Err(DecodeError::SourceChanged { path: path.clone() }.into());
        }
        Ok::<_, ClipboardError>(())
    };
    check()?;
    let image = decode_file_with_rendition(path, limits, Rendition::Sdr)?;
    check()?;
    Ok(CopySource::from_image(&image))
}

/// The `file:` URI of `path`, which has to be absolute.
pub(super) fn file_uri(path: &Path) -> Option<String> {
    url::Url::from_file_path(path).ok().map(String::from)
}

pub(super) struct CopiedImage {
    uri: Option<String>,
    /// Without the spare capacity that encoding leaves.
    png: Box<[u8]>,
}

impl fmt::Debug for CopiedImage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CopiedImage")
            .field("uri", &self.uri)
            .field("png_bytes", &self.png.len())
            .finish()
    }
}

impl CopiedImage {
    /// INVARIANT: Winit owns one bounded PNG copy per request. Wayland keeps it until the reader
    /// finishes or disconnects (`each_request_for_a_copied_png_makes_one_exact_copy`).
    pub(super) fn into_transfer(self) -> Box<dyn DataTransferSend> {
        let has_file = self.uri.is_some();
        let mut transfer = DataTransferSendBuilder::new(self);
        if has_file {
            transfer.add_type(TypeHint::UriList, |image: &Self, _| {
                image.uri.clone().map(|uri| SendData::Uris(vec![uri]))
            });
        }
        transfer.add_type(PNG, |image: &Self, _| {
            let mut png = Vec::new();
            png.try_reserve_exact(image.png.len()).ok()?;
            png.extend_from_slice(&image.png);
            Some(png)
        });
        transfer.build()
    }
}

pub(super) fn text_transfer(text: String) -> Box<dyn DataTransferSend> {
    DataTransferSendBuilder::new(text)
        .with_type(TypeHint::Plaintext, |text: &String, _| Some(text.clone()))
        .build()
}

pub(super) fn file_list_type<'a>(types: &[&'a dyn TransferType]) -> Option<&'a dyn TransferType> {
    types
        .iter()
        .copied()
        .find(|transfer_type| transfer_type.hint() == Some(TypeHint::UriList))
}

/// Prefer PNG, then known formats, then unnamed images. Request the exact offered type.
/// INVARIANT: Wayland hints can match unnamed images (`a_png_is_requested_by_its_own_type`).
pub(super) fn image_type<'a>(types: &[&'a dyn TransferType]) -> Option<&'a dyn TransferType> {
    let rank = |transfer_type: &dyn TransferType| match transfer_type.hint()? {
        PNG => Some(0),
        TypeHint::Image {
            extension_hint: Some(extension),
        } => SUPPORTED_EXTENSIONS.contains(&extension).then_some(1),
        TypeHint::Image {
            extension_hint: None,
        } => Some(2),
        _ => None,
    };
    types
        .iter()
        .filter_map(|transfer_type| Some((rank(*transfer_type)?, *transfer_type)))
        .min_by_key(|(rank, _)| *rank)
        .map(|(_, transfer_type)| transfer_type)
}

#[derive(Debug)]
pub(super) struct PastedImage {
    pub(super) image: Arc<DecodedImage>,
    pub(super) encoded_bytes: u64,
    pub(super) decode_time: Duration,
}

/// INVARIANT: Cap reads through the reader. Winit's own copies can exceed this limit
/// (`pasted_data_is_read_only_up_to_its_limit`).
fn open_data(data: Arc<dyn TypedData>) -> Result<Box<dyn BufRead>, ClipboardError> {
    let Some(reader) = data.try_read() else {
        // `try_as_bytes` exposes the error without copying on failure.
        let error = data.try_as_bytes().err();
        return Err(error
            .unwrap_or_else(|| io::Error::other("the data has no bytes"))
            .into());
    };
    drop(data);
    Ok(reader)
}

#[derive(Debug)]
pub(super) struct FoundFile {
    pub(super) path: PathBuf,
    /// The files after it.
    pub(super) rest: Vec<PathBuf>,
}

#[derive(Debug)]
pub(super) struct FileSearch {
    pub(super) found: Option<FoundFile>,
    pub(super) failure: Option<String>,
}

impl FileSearch {
    pub(super) fn unreadable() -> Self {
        Self {
            found: None,
            failure: Some(UNREADABLE_CLIPBOARD.to_owned()),
        }
    }
}

/// Finds the first image in a list of files from the clipboard. This blocks.
pub(super) fn search_pasted(
    data: Arc<dyn TypedData>,
    canceled: &Canceled,
) -> Result<FileSearch, ClipboardError> {
    // Windows and macOS provide native file lists.
    let paths = if cfg!(any(target_os = "windows", target_os = "macos")) {
        let uris = data.try_as_uris()?;
        drop(data);
        native_uri_list(&uris)
    } else {
        read_uri_list(open_data(data)?, canceled)?
    };
    search_files(paths, canceled)
}

/// The paths at the start of a list that winit has made already.
fn native_uri_list(uris: &[String]) -> Vec<PathBuf> {
    let mut bytes = 0_usize;
    file_paths(uris.iter().map(String::as_str).take_while(|uri| {
        bytes = bytes.saturating_add(uri.len());
        bytes <= MAX_URI_LIST_BYTES
    }))
}

/// Reads the start of a `text/uri-list` of any length.
fn read_uri_list(
    reader: impl BufRead,
    canceled: &Canceled,
) -> Result<Vec<PathBuf>, ClipboardError> {
    // One more byte tells whether the list goes on.
    let limit = MAX_URI_LIST_BYTES + 1;
    let mut list = encode::read_bounded(reader.take(u64_from_usize(limit)), limit, canceled)?;
    if list.len() > MAX_URI_LIST_BYTES {
        // The last line may be cut off.
        list.truncate(MAX_URI_LIST_BYTES);
        let end = list.iter().rposition(|byte| *byte == b'\n').unwrap_or(0);
        list.truncate(end);
    }
    Ok(file_paths(
        list.split(|byte| *byte == b'\n')
            .filter_map(|line| std::str::from_utf8(line).ok())
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#')),
    ))
}

fn file_paths<'a>(uris: impl Iterator<Item = &'a str>) -> Vec<PathBuf> {
    uris.take(MAX_URIS).filter_map(dropped_file_path).collect()
}

/// Finds the first file in `paths` that is there and is an image. This blocks.
pub(super) fn search_files(
    paths: Vec<PathBuf>,
    canceled: &Canceled,
) -> Result<FileSearch, ClipboardError> {
    let failure = match paths.first() {
        Some(first) if !first.exists() => Some(open_failure(first, "not found")),
        Some(_) => Some(NO_SUPPORTED_IMAGE.to_owned()),
        None => None,
    };
    let mut paths = paths.into_iter();
    while let Some(path) = paths.next() {
        canceled.check()?;
        if path.is_file() && is_selectable_image_path(&path) {
            return Ok(FileSearch {
                found: Some(FoundFile {
                    path,
                    rest: paths.collect(),
                }),
                failure: None,
            });
        }
    }
    Ok(FileSearch {
        found: None,
        failure,
    })
}

/// This blocks. Count encoded bytes against `limits` while decoding.
pub(super) fn decode_pasted(
    data: Arc<dyn TypedData>,
    limits: DecodeLimits,
    rendition: Rendition,
    canceled: &Canceled,
) -> Result<PastedImage, ClipboardError> {
    decode_pasted_within(data, limits, rendition, canceled, MAX_IMAGE_BYTES)
}

fn decode_pasted_within(
    data: Arc<dyn TypedData>,
    limits: DecodeLimits,
    rendition: Rendition,
    canceled: &Canceled,
    max_bytes: usize,
) -> Result<PastedImage, ClipboardError> {
    let bytes = encode::read_bounded(open_data(data)?, max_bytes, canceled)?;
    let limits = DecodeLimits {
        memory_ceiling_bytes: limits
            .memory_ceiling_bytes
            .checked_sub(bytes.len())
            .ok_or(ClipboardError::TooLarge)?,
    };
    let started = Instant::now();
    let image = decode_memory_with_rendition(&bytes, limits, rendition)?;
    Ok(PastedImage {
        image,
        encoded_bytes: u64_from_usize(bytes.len()),
        decode_time: started.elapsed(),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use super::*;
    use crate::test_utils::{TestTempDir, fixture_path};

    const TIMEOUT: Duration = Duration::from_secs(10);

    #[test]
    fn only_the_latest_work_runs_and_delivers() {
        let mut task = BackgroundTask::new("test");
        let (started_sender, started) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let (result_sender, results) = mpsc::channel();
        let deliver = |sender: &mpsc::Sender<(u64, Option<u32>)>| {
            let sender = sender.clone();
            move |generation, result| sender.send((generation, result)).unwrap()
        };
        let first_started = started_sender.clone();
        task.start(
            move |canceled| {
                first_started.send(1).unwrap();
                released.recv().unwrap();
                assert!(canceled.is_set());
                1
            },
            deliver(&result_sender),
        )
        .unwrap();
        assert_eq!(started.recv_timeout(TIMEOUT).unwrap(), 1);
        for number in 2..=4 {
            let started_sender = started_sender.clone();
            task.start(
                move |_| {
                    started_sender.send(number).unwrap();
                    number
                },
                deliver(&result_sender),
            )
            .unwrap();
        }
        // The first one still runs, so nothing else does.
        assert!(started.try_recv().is_err());
        assert!(task.is_running());
        release.send(()).unwrap();
        let (generation, result) = results.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(result, Some(4));
        assert_eq!(started.try_iter().collect::<Vec<_>>(), [4]);
        assert!(!task.finish(generation - 1));
        assert!(task.finish(generation));
        assert!(!task.finish(generation));
        assert!(!task.is_running());
        assert!(results.try_recv().is_err());
    }

    #[test]
    fn crashed_work_is_reported_and_a_late_result_is_recognized() {
        let mut task = BackgroundTask::new("test");
        let (sender, results) = mpsc::channel();
        let crash_sender = sender.clone();
        task.start(
            |_| panic!("a codec bug"),
            move |generation, result: Option<()>| crash_sender.send((generation, result)).unwrap(),
        )
        .unwrap();
        let (generation, result) = results.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(result, None);
        assert!(task.finish(generation));

        task.start(
            |_| (),
            move |generation, result| sender.send((generation, result)).unwrap(),
        )
        .unwrap();
        let (generation, _) = results.recv_timeout(TIMEOUT).unwrap();
        task.cancel();
        assert!(!task.finish(generation));
    }

    fn image(extension_hint: Option<&'static str>) -> TypeHint {
        TypeHint::Image { extension_hint }
    }

    #[test]
    fn png_is_preferred_and_unusable_types_are_ignored() {
        let choose = |hints: &[TypeHint]| {
            let types: Vec<_> = hints.iter().map(|hint| hint as &dyn TransferType).collect();
            image_type(&types).and_then(TransferType::hint)
        };
        let (webp, jpeg, raw) = (image(Some("webp")), image(Some("jpg")), image(Some("raw")));
        let unnamed = image(None);
        assert_eq!(choose(&[unnamed, jpeg, PNG]), Some(PNG));
        assert_eq!(choose(&[unnamed, webp, jpeg]), Some(webp));
        assert_eq!(choose(&[raw, TypeHint::Html, unnamed]), Some(unnamed));
        assert_eq!(choose(&[raw, TypeHint::Plaintext, TypeHint::UriList]), None);
        assert_eq!(choose(&[]), None);
        // Every other format that winit names can be decoded.
        for extension in ["bmp", "gif", "ico", "jpg", "svg", "tiff", "webp"] {
            assert!(choose(&[image(Some(extension))]).is_some(), "{extension}");
        }
    }

    #[derive(Debug)]
    struct Bytes(Vec<u8>);

    impl TypedData for Bytes {
        fn type_(&self) -> &dyn TransferType {
            &PNG
        }

        fn try_read(&self) -> Option<Box<dyn io::BufRead>> {
            Some(Box::new(io::Cursor::new(self.0.clone())))
        }

        fn try_as_uris(&self) -> io::Result<Vec<String>> {
            Err(io::ErrorKind::InvalidData.into())
        }

        fn try_as_string(&self) -> io::Result<String> {
            Err(io::ErrorKind::InvalidData.into())
        }
    }

    #[test]
    fn a_pasted_image_has_limits_and_follows_the_rendition() {
        let bytes = std::fs::read(fixture_path("jxl/pattern-gain-map.jxl")).unwrap();
        let size = bytes.len();
        let paste = |ceiling, max_bytes, rendition| {
            decode_pasted_within(
                Arc::new(Bytes(bytes.clone())),
                DecodeLimits {
                    memory_ceiling_bytes: ceiling,
                },
                rendition,
                &Canceled::default(),
                max_bytes,
            )
        };
        let ceiling = mib_to_usize_bytes(256);
        for (rendition, hdr) in [(Rendition::Hdr, true), (Rendition::Sdr, false)] {
            let pasted = paste(ceiling, size, rendition).unwrap();
            assert_eq!(pasted.image.hdr_source, hdr);
            assert_eq!(pasted.encoded_bytes, u64_from_usize(size));
        }
        let error = |result: Result<PastedImage, _>| result.unwrap_err();
        for (ceiling, max_bytes) in [(ceiling, size - 1), (size - 1, size)] {
            let error = error(paste(ceiling, max_bytes, Rendition::Sdr));
            assert!(matches!(error, ClipboardError::TooLarge));
        }
        // Its bytes leave nothing for the pixels.
        let error = error(paste(size, size, Rendition::Sdr));
        assert!(matches!(error, ClipboardError::Decode(_)), "{error}");
    }

    #[test]
    fn a_gain_map_file_is_copied_as_its_sdr_image() {
        let limits = DecodeLimits::from_memory_ceiling_mib(256);
        let folder = TestTempDir::new("candela-copy-gain-map");
        let path = folder.path().join("image.jxl");
        std::fs::copy(fixture_path("jxl/pattern-gain-map.jxl"), &path).unwrap();
        let key = ImageKey::from_path(&path).unwrap();
        let source = |rendition| {
            let image = decode_file_with_rendition(&path, limits, rendition).unwrap();
            assert_eq!(image.hdr_source, rendition == Rendition::Hdr);
            CopySource::from_image(&image)
        };
        let (hdr, sdr) = (source(Rendition::Hdr), source(Rendition::Sdr));
        let encode = |source: &CopySource| {
            encode::encode_png(source, MAX_IMAGE_BYTES, &Canceled::default()).unwrap()
        };
        let (tone_mapped, sdr) = (encode(&hdr), encode(&sdr));
        assert_ne!(tone_mapped, sdr);

        let copy = |file, sdr_limits, canceled: &Canceled| {
            let job = CopyJob {
                file,
                source: hdr.clone(),
                sdr_limits,
            };
            job.run(canceled).map(|image| image.png.into_vec())
        };
        let file = || Some((String::new(), key.clone()));
        let run = |file, sdr_limits| copy(file, sdr_limits, &Canceled::default()).unwrap();
        assert_eq!(run(file(), Some(limits)), sdr);
        // Nothing is left of a pasted image but the pixels.
        assert_eq!(run(None, Some(limits)), tone_mapped);
        // The SDR image does not fit into the memory.
        let tiny = DecodeLimits {
            memory_ceiling_bytes: 1,
        };
        assert_eq!(run(file(), Some(tiny)), tone_mapped);

        let canceled = Canceled::default();
        canceled.set();
        let result = copy(file(), Some(limits), &canceled);
        assert!(matches!(result, Err(ClipboardError::Canceled)));

        // Another image that took the name, and no file at all.
        std::fs::copy(fixture_path("jxl/alpha.jxl"), &path).unwrap();
        let changed = decode_sdr(&key, limits, &Canceled::default());
        assert!(matches!(
            changed,
            Err(ClipboardError::Decode(DecodeError::SourceChanged { .. }))
        ));
        assert_eq!(run(file(), Some(limits)), tone_mapped);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(run(file(), Some(limits)), tone_mapped);
    }

    /// Endless data that must never be asked for as a whole.
    #[derive(Debug)]
    struct Endless {
        line: &'static [u8],
        read: Arc<std::sync::atomic::AtomicUsize>,
    }

    struct EndlessReader {
        line: &'static [u8],
        read: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl io::Read for EndlessReader {
        fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
            let start = self.read.fetch_add(output.len(), Ordering::Relaxed);
            for (index, byte) in output.iter_mut().enumerate() {
                *byte = self.line[(start + index) % self.line.len()];
            }
            Ok(output.len())
        }
    }

    impl TypedData for Endless {
        fn type_(&self) -> &dyn TransferType {
            &PNG
        }

        fn try_read(&self) -> Option<Box<dyn BufRead>> {
            Some(Box::new(io::BufReader::new(EndlessReader {
                line: self.line,
                read: Arc::clone(&self.read),
            })))
        }

        fn try_as_bytes(&self) -> io::Result<Vec<u8>> {
            panic!("the whole data was requested")
        }

        fn try_as_uris(&self) -> io::Result<Vec<String>> {
            panic!("the whole list was requested")
        }

        fn try_as_string(&self) -> io::Result<String> {
            panic!("the whole text was requested")
        }
    }

    #[test]
    fn pasted_data_is_read_only_up_to_its_limit() {
        const LIMIT: usize = 100_000;
        let read = Arc::<std::sync::atomic::AtomicUsize>::default();
        let data = Arc::new(Endless {
            line: b"\x89PNG",
            read: Arc::clone(&read),
        });
        let result = decode_pasted_within(
            data,
            DecodeLimits::from_memory_ceiling_mib(64),
            Rendition::Sdr,
            &Canceled::default(),
            LIMIT,
        );
        assert!(matches!(result, Err(ClipboardError::TooLarge)));
        assert!((LIMIT..LIMIT + 10_000).contains(&read.load(Ordering::Relaxed)));
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    #[test]
    fn an_endless_list_of_files_is_read_only_up_to_its_limit() {
        // Many lines, and one that never ends.
        for line in [b"file:///candela-none/a.png\r\n".as_slice(), b"file:///a"] {
            let read = Arc::<std::sync::atomic::AtomicUsize>::default();
            let data = Arc::new(Endless {
                line,
                read: Arc::clone(&read),
            });
            let search = search_pasted(data, &Canceled::default()).unwrap();
            assert!(search.found.is_none());
            assert_eq!(search.failure.is_some(), line.ends_with(b"\n"));
            let read = read.load(Ordering::Relaxed);
            let limit = MAX_URI_LIST_BYTES;
            assert!((limit..limit + 10_000).contains(&read), "{read}");
        }
    }

    #[test]
    fn a_long_list_of_files_is_cut_after_a_whole_entry() {
        let read = |list: &[u8]| read_uri_list(list, &Canceled::default()).unwrap();
        let line = |index: usize| {
            let path = std::env::temp_dir().join(format!("{index:05}.png"));
            format!("{}\r\n", file_uri(&path).unwrap())
        };
        // Comments, empty lines, web addresses and broken text give no path.
        let mixed = format!("# a comment\r\n\r\n{}https://a.b/c\n", line(1));
        let mut mixed = mixed.into_bytes();
        mixed.extend(b"file:///\xff\n");
        mixed.extend(line(2).trim_end().bytes());
        assert_eq!(read(&mixed).len(), 2);

        let many: String = (0..MAX_URIS + 10).map(line).collect();
        assert!(many.len() < MAX_URI_LIST_BYTES);
        let paths = read(many.as_bytes());
        assert_eq!(paths.len(), MAX_URIS);
        assert!(paths[MAX_URIS - 1].ends_with(format!("{:05}.png", MAX_URIS - 1)));

        // The second entry ends exactly at the limit, or one byte after it.
        for (extra, count) in [(0, 2), (1, 1)] {
            let end = line(2);
            let filler = MAX_URI_LIST_BYTES + extra - line(1).len() - end.len() - 2;
            let list = format!("{}#{}\n{end}{}", line(1), "x".repeat(filler), line(3));
            assert_eq!(read(list.as_bytes()).len(), count, "{extra}");
        }
    }

    #[test]
    fn a_native_list_of_files_is_cut_at_its_size() {
        const URI_BYTES: usize = 4096;
        let path = std::env::temp_dir().join("a");
        let mut uri = file_uri(&path).unwrap();
        uri.extend(std::iter::repeat_n('a', URI_BYTES - uri.len()));
        let fitting = MAX_URI_LIST_BYTES / URI_BYTES;
        // Few enough entries that only their size matters.
        let mut uris = vec![uri; fitting + 10];
        assert!(uris.len() < MAX_URIS);
        assert_eq!(native_uri_list(&uris).len(), fitting);
        uris[0].push('a');
        assert_eq!(native_uri_list(&uris).len(), fitting - 1);
    }

    #[test]
    fn each_request_for_a_copied_png_makes_one_exact_copy() {
        let mut png = Vec::with_capacity(1000);
        png.extend([1, 2, 3]);
        let image = CopiedImage {
            uri: None,
            png: png.into_boxed_slice(),
        };
        let transfer = image.into_transfer();
        // Programs may read at the same time, and in any number.
        let copies: Vec<_> = (0..3)
            .map(|_| match transfer.data_for_type(&PNG) {
                Some(SendData::Bytes(copy)) => copy,
                other => panic!("{other:?}"),
            })
            .collect();
        for copy in &copies {
            assert_eq!((copy.as_slice(), copy.capacity()), (&[1, 2, 3][..], 3));
        }
        assert!(transfer.data_for_type(&TypeHint::UriList).is_none());
    }

    #[test]
    fn file_uris_escape_names() {
        #[cfg(target_os = "windows")]
        let (path, uri) = (
            r"C:\Pictures\a b#1%.png",
            "file:///C:/Pictures/a%20b%231%25.png",
        );
        #[cfg(not(target_os = "windows"))]
        let (path, uri) = ("/tmp/a b#1%.png", "file:///tmp/a%20b%231%25.png");
        assert_eq!(file_uri(Path::new(path)).as_deref(), Some(uri));
        assert_eq!(file_uri(Path::new("relative.png")), None);
    }
}
