//! Copying and pasting, with a clipboard that belongs to the test's thread.

use std::cell::RefCell;
use std::io;
use std::ops::ControlFlow;

use winit::data_transfer::SendData;
use winit::error::NotSupportedError;

use super::*;
use crate::test_utils::fixture_path;
use crate::ui::NoticeLevel;

const PNG: TypeHint = TypeHint::Image {
    extension_hint: Some("png"),
};
const URI_LIST: FakeType = FakeType("text/uri-list", Some(TypeHint::UriList));
pub(super) const IMAGE_PNG: FakeType = FakeType("image/png", Some(PNG));
const IMAGE_JPEG: FakeType = FakeType(
    "image/jpeg",
    Some(TypeHint::Image {
        extension_hint: Some("jpg"),
    }),
);
const TEXT: FakeType = FakeType("text/plain", Some(TypeHint::Plaintext));
/// Winit has no name for it, as for AVIF.
const UNNAMED_IMAGE: FakeType = FakeType(
    "image/x-other",
    Some(TypeHint::Image {
        extension_hint: None,
    }),
);

/// A MIME type that matches hints like winit's on Wayland does.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct FakeType(&'static str, Option<TypeHint>);

impl TransferType for FakeType {
    fn hint(&self) -> Option<TypeHint> {
        self.1
    }

    fn matches(&self, other: &dyn TransferType) -> bool {
        match other.cast_ref::<Self>() {
            Some(other) => self == other,
            None => self.1.is_some() && self.1 == other.hint(),
        }
    }
}

/// What the clipboard holds in one of its types.
#[derive(Clone, Debug)]
pub(super) struct FakeData {
    data_type: FakeType,
    content: Result<Vec<u8>, io::ErrorKind>,
}

/// Reading data with this error panics.
const CRASH: io::ErrorKind = io::ErrorKind::Other;

/// Data of any size, or of a program that hangs, must not block the UI.
fn assert_not_on_the_ui_thread() {
    assert_eq!(std::thread::current().name(), Some("candela-paste"));
}

impl TypedData for FakeData {
    fn type_(&self) -> &dyn TransferType {
        &self.data_type
    }

    fn try_read(&self) -> Option<Box<dyn io::BufRead>> {
        assert_not_on_the_ui_thread();
        assert_ne!(self.content, Err(CRASH), "a bug while reading");
        let content = self.content.clone().ok()?;
        Some(Box::new(io::Cursor::new(content)))
    }

    fn try_as_bytes(&self) -> io::Result<Vec<u8>> {
        assert_not_on_the_ui_thread();
        assert_ne!(self.content, Err(CRASH), "a bug while reading");
        self.content.clone().map_err(io::Error::from)
    }

    fn try_as_uris(&self) -> io::Result<Vec<String>> {
        let text = self.try_as_string()?;
        Ok(text.lines().map(str::to_owned).collect())
    }

    fn try_as_string(&self) -> io::Result<String> {
        String::from_utf8(self.try_as_bytes()?).map_err(io::Error::other)
    }
}

#[derive(Debug)]
struct FakeOffer(Vec<FakeType>);

impl DataTransfer for FakeOffer {
    fn for_each_available_type<'this>(
        &'this self,
        visit: &'_ mut dyn FnMut(&'this dyn TransferType) -> ControlFlow<()>,
    ) {
        let _ = self.0.iter().try_for_each(|data_type| visit(data_type));
    }
}

pub(super) type Fetch = (DataTransferId, AsyncRequestSerial, FakeData);

#[derive(Default)]
pub(super) struct FakeClipboard {
    /// Changes with the content.
    id: i64,
    content: Vec<FakeData>,
    /// Requests whose data the test has not delivered yet.
    fetches: Vec<Fetch>,
    /// What the application has copied.
    copied: Option<Box<dyn DataTransferSend>>,
    /// Every access fails.
    broken: bool,
    /// Requests for this type fail.
    broken_type: Option<FakeType>,
}

thread_local! {
    static CLIPBOARD: RefCell<FakeClipboard> = RefCell::default();
}

impl FakeClipboard {
    pub(super) fn with<T>(access: impl FnOnce(&mut Self) -> T) -> T {
        CLIPBOARD.with_borrow_mut(access)
    }

    fn check(&self) -> Result<(), TransferError> {
        if self.broken {
            return Err(NotSupportedError::new("broken in this test").into());
        }
        Ok(())
    }

    pub(super) fn id(&self) -> Result<Option<DataTransferId>, TransferError> {
        self.check()?;
        Ok((!self.content.is_empty()).then_some(DataTransferId::from_raw(self.id)))
    }

    pub(super) fn offer(
        &self,
        id: DataTransferId,
    ) -> Result<Box<dyn DataTransfer>, UnknownTransfer> {
        if id.into_raw() != self.id {
            return Err(UnknownTransfer(id));
        }
        let types = self.content.iter().map(|data| data.data_type).collect();
        Ok(Box::new(FakeOffer(types)))
    }

    /// Like winit on Wayland, takes its own types as they are, and the first
    /// one that matches a hint.
    pub(super) fn fetch(
        &mut self,
        id: DataTransferId,
        transfer_type: &dyn TransferType,
    ) -> Result<AsyncRequestSerial, FetchError> {
        self.offer(id)?;
        let own_type = transfer_type.cast_ref::<FakeType>();
        let data = self.content.iter().find(|data| match own_type {
            Some(own_type) => data.data_type == *own_type,
            None => transfer_type
                .hint()
                .zip(data.data_type.1)
                .is_some_and(|(wanted, offered)| offered.matches(&wanted)),
        });
        let data = data
            .filter(|data| Some(data.data_type) != self.broken_type)
            .ok_or(FetchError::TransferType)?;
        let serial = AsyncRequestSerial::get();
        self.fetches.push((id, serial, data.clone()));
        Ok(serial)
    }

    pub(super) fn set(&mut self, transfer: Box<dyn DataTransferSend>) -> Result<(), TransferError> {
        self.check()?;
        self.copied = Some(transfer);
        Ok(())
    }
}

/// Puts `content` on the clipboard, as another program would.
pub(super) fn offer(content: &[(FakeType, &[u8])]) {
    FakeClipboard::with(|clipboard| {
        clipboard.id += 1;
        clipboard.content = content
            .iter()
            .map(|(data_type, bytes)| FakeData {
                data_type: *data_type,
                content: Ok(bytes.to_vec()),
            })
            .collect();
    });
}

pub(super) fn copied_anything() -> bool {
    FakeClipboard::with(|clipboard| clipboard.copied.is_some())
}

/// What the application has copied: its types, and the content of each.
pub(super) fn take_copied() -> Vec<(TypeHint, SendData)> {
    let copied = FakeClipboard::with(|clipboard| clipboard.copied.take()).expect("a copy");
    let hints = copied
        .available_types()
        .into_iter()
        .filter_map(TransferType::hint);
    hints
        .map(|hint| (hint, copied.data_for_type(&hint).unwrap()))
        .collect()
}

/// A gray PNG of the given width.
pub(super) fn gray_png(width: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, width, 2);
    encoder.set_color(png::ColorType::Rgb);
    let mut writer = encoder.write_header().unwrap();
    let samples = vec![90; usize::try_from(width).unwrap() * 2 * 3];
    writer.write_image_data(&samples).unwrap();
    writer.finish().unwrap();
    bytes
}

fn png_pixels(png: &[u8]) -> ((u32, u32), Vec<u8>) {
    let mut reader = png::Decoder::new(io::Cursor::new(png)).read_info().unwrap();
    let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut pixels).unwrap();
    ((info.width, info.height), pixels)
}

fn uri(path: &Path) -> String {
    url::Url::from_file_path(path).unwrap().into()
}

/// The path that a pasted `file:` URI produces. On Windows, `file:` URIs drop
/// the `\\?\` verbatim prefix that `canonicalize` adds.
fn uri_path(path: &Path) -> PathBuf {
    url::Url::from_file_path(path)
        .unwrap()
        .to_file_path()
        .unwrap()
}

impl Headless {
    fn shortcut(&mut self, code: KeyCode, shift: bool) {
        self.app.modifiers = if cfg!(target_os = "macos") {
            ModifiersState::META
        } else {
            ModifiersState::CONTROL
        };
        if shift {
            self.app.modifiers |= ModifiersState::SHIFT;
        }
        self.press_key(code, false);
        self.app.modifiers = ModifiersState::empty();
    }

    fn copy_image(&mut self) {
        self.shortcut(KeyCode::KeyC, false);
    }

    fn copy_path(&mut self) {
        self.shortcut(KeyCode::KeyC, true);
    }

    fn paste(&mut self) {
        self.shortcut(KeyCode::KeyV, false);
    }

    /// Handles events, without a UI pass that would take the notice.
    pub(super) fn handle_until(&mut self, done: impl Fn(&Self) -> bool) {
        let deadline = Instant::now() + TIMEOUT;
        while !done(self) {
            let event = self.next_event(deadline);
            self.app.handle_user_event(&HeadlessLoop, event);
        }
    }

    pub(super) fn take_fetch() -> Fetch {
        FakeClipboard::with(|clipboard| {
            assert_eq!(clipboard.fetches.len(), 1);
            clipboard.fetches.remove(0)
        })
    }

    fn deliver(&mut self, (id, serial, data): Fetch) {
        self.event(WindowEvent::DataTransferReceived {
            id,
            serial,
            value: Arc::new(data),
        });
    }

    /// Delivers the data that was requested, and returns its type.
    pub(super) fn deliver_fetch(&mut self) -> FakeType {
        let fetch = Self::take_fetch();
        let data_type = fetch.2.data_type;
        self.deliver(fetch);
        data_type
    }

    /// Waits until the application requests something else, and delivers it.
    fn deliver_next_fetch(&mut self) -> FakeType {
        self.handle_until(|_| FakeClipboard::with(|clipboard| !clipboard.fetches.is_empty()));
        self.deliver_fetch()
    }

    /// Waits until the paste has shown something or failed.
    pub(super) fn finish_paste(&mut self) {
        self.handle_until(|headless| headless.app.clipboard.pending_paste.is_none());
    }

    /// Pastes an image and waits until it shows or failed.
    fn paste_image(&mut self) {
        self.paste();
        self.deliver_fetch();
        self.finish_paste();
    }

    fn dimensions(&self) -> (u32, u32) {
        self.app.session.loaded_image().unwrap().dimensions
    }

    fn shows_pasted(&self, width: u32) -> bool {
        self.app.session.current_path().is_none() && self.dimensions() == (width, 2)
    }

    fn error(&mut self) -> String {
        let notice = self.app.session.take_notice().expect("a notice");
        assert_eq!(notice.level, NoticeLevel::Error);
        notice.text
    }

    fn assert_no_notice(&mut self) {
        assert_eq!(self.app.session.take_notice(), None);
    }
}

#[test]
fn copying_a_file_offers_the_file_and_its_picture() {
    let mut headless = Headless::open_folder(2, ToolbarMode::Pinned);
    headless.settle(&headless.paths[0].clone());
    headless.copy_image();
    assert!(!copied_anything());
    headless.handle_until(|_| copied_anything());
    headless.assert_no_notice();
    let copied = take_copied();
    let [
        (TypeHint::UriList, SendData::Uris(uris)),
        (PNG, SendData::Bytes(png)),
    ] = &copied[..]
    else {
        panic!("{copied:?}");
    };
    assert_eq!(uris, &[uri(&headless.paths[0])]);
    assert_eq!(png_pixels(png), ((4, 4), vec![128; 4 * 4 * 3]));

    // A plain PNG is copied as it is.
    let path = headless.paths[0].with_file_name("plain.png");
    std::fs::write(&path, gray_png(3)).unwrap();
    headless.app.select_path(path.clone(), None);
    headless.settle(&path);
    headless.copy_image();
    headless.handle_until(|_| copied_anything());
    assert!(matches!(&take_copied()[1], (PNG, SendData::Bytes(png)) if *png == gray_png(3)));
    headless.assert_no_notice();
}

#[test]
fn a_gain_map_image_shown_in_hdr_is_copied_in_sdr() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    let path = headless.paths[0].with_file_name("gain-map.jxl");
    std::fs::copy(fixture_path("jxl/pattern-gain-map.jxl"), &path).unwrap();
    let copy = |headless: &mut Headless| {
        headless.copy_image();
        headless.handle_until(|_| copied_anything());
        headless.assert_no_notice();
        let copied = take_copied();
        let [
            (TypeHint::UriList, SendData::Uris(uris)),
            (PNG, SendData::Bytes(png)),
        ] = &copied[..]
        else {
            panic!("{copied:?}");
        };
        assert_eq!(uris, &[uri(&path)]);
        png_pixels(png)
    };
    headless.app.select_path(path.clone(), None);
    headless.settle(&path);
    assert!(!headless.app.session.shows_hdr_rendition());
    let sdr = copy(&mut headless);

    // Without a GPU, nothing else tells the session about the display.
    headless.app.session.sync_rendition(Rendition::Hdr);
    headless.run_until("the HDR image", |headless| {
        headless.app.session.shows_hdr_rendition() && !headless.app.session.is_decode_busy()
    });
    assert_eq!(copy(&mut headless), sdr);

    // The shown pixels are all that is left of a deleted file.
    std::fs::remove_file(&path).unwrap();
    let tone_mapped = copy(&mut headless);
    assert_eq!(tone_mapped.0, sdr.0);
    assert_ne!(tone_mapped.1, sdr.1);
}

#[test]
fn copying_the_path_gives_text() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    // It goes before an image that is not ready yet.
    headless.hold_clipboard = true;
    headless.copy_image();
    headless.copy_path();
    headless.release_held();
    headless.assert_no_notice();
    let path = headless.paths[0].to_str().unwrap().to_owned();
    let copied = take_copied();
    assert!(
        matches!(&copied[..], [(TypeHint::Plaintext, SendData::String(text))] if *text == path)
    );
    std::thread::sleep(Duration::from_millis(50));
    headless.step();
    assert!(!copied_anything());
}

impl Application<'_> {
    fn show(&mut self, index: usize, path: &Path) {
        self.viewers[index].select_path(path.to_path_buf(), None);
        self.handle_events_until("the image", |application| {
            application.viewers[index].session.current_path() == Some(path)
        });
    }

    fn copy(&mut self, index: usize, action: KeyboardAction) {
        self.viewers[index].handle_keyboard_action(&HeadlessLoop, action);
    }

    /// Copies the image of a window and holds back the result, as if encoding was slow.
    fn copy_and_hold(&mut self, index: usize) -> UserEvent {
        self.copy(index, KeyboardAction::CopyImage);
        let viewer = &mut self.viewers[index];
        loop {
            let event = viewer.event_receiver.recv_timeout(TIMEOUT).unwrap();
            if matches!(event, UserEvent::ImageCopied { .. }) {
                return event;
            }
            viewer.handle_user_event(&HeadlessLoop, event);
        }
    }

    fn finish_copy(&mut self, index: usize, held: UserEvent) {
        let viewer = &mut self.viewers[index];
        viewer.handle_user_event(&HeadlessLoop, held);
        assert!(!viewer.clipboard.copy.is_running());
        assert_eq!(viewer.session.take_notice(), None);
    }
}

fn assert_copied_image(path: &Path) {
    let copied = take_copied();
    let [(TypeHint::UriList, SendData::Uris(uris)), (PNG, _)] = &copied[..] else {
        panic!("{copied:?}");
    };
    assert_eq!(uris, &[uri(path)]);
}

#[test]
fn a_late_image_never_replaces_a_path_copied_in_another_window() {
    let folder = Headless::beside_folder(2, ToolbarMode::Pinned);
    let cli = cli(ToolbarMode::Pinned);
    let mut application = application(&cli);
    application.add_headless();
    application.show(0, &folder.paths[0]);

    // A window without an image copies nothing, so it leaves the clipboard to the other one.
    let held = application.copy_and_hold(0);
    application.copy(1, KeyboardAction::CopyPath);
    application.copy(1, KeyboardAction::CopyImage);
    assert!(!copied_anything());
    application.finish_copy(0, held);
    assert_copied_image(&folder.paths[0]);

    application.show(1, &folder.paths[1]);
    let held = application.copy_and_hold(0);
    application.copy(1, KeyboardAction::CopyPath);
    let path = folder.paths[1].to_str().unwrap();
    let copied = take_copied();
    assert!(
        matches!(&copied[..], [(TypeHint::Plaintext, SendData::String(text))] if text == path),
        "{copied:?}"
    );
    application.finish_copy(0, held);
    assert!(!copied_anything());
}

#[test]
fn a_rejected_path_leaves_the_clipboard_to_the_image_of_another_window() {
    let folder = Headless::beside_folder(2, ToolbarMode::Pinned);
    let cli = cli(ToolbarMode::Pinned);
    let mut application = application(&cli);
    application.add_headless();
    application.show(0, &folder.paths[0]);
    application.show(1, &folder.paths[1]);

    let held = application.copy_and_hold(0);
    FakeClipboard::with(|clipboard| clipboard.broken = true);
    application.copy(1, KeyboardAction::CopyPath);
    FakeClipboard::with(|clipboard| clipboard.broken = false);
    assert_eq!(
        application.viewers[1].session.take_notice(),
        Some(Notice::error("Failed to copy to the clipboard"))
    );
    assert!(!copied_anything());
    application.finish_copy(0, held);
    assert_copied_image(&folder.paths[0]);
}

#[test]
fn a_path_that_is_not_copied_leaves_the_pending_image_of_its_window() {
    let folder = Headless::beside_folder(1, ToolbarMode::Pinned);
    let cli = cli(ToolbarMode::Pinned);
    let mut application = application(&cli);
    let path = &folder.paths[0];
    application.show(0, path);
    let held = application.copy_and_hold(0);
    FakeClipboard::with(|clipboard| clipboard.broken = true);
    application.copy(0, KeyboardAction::CopyPath);
    FakeClipboard::with(|clipboard| clipboard.broken = false);
    assert_eq!(
        application.viewers[0].session.take_notice(),
        Some(Notice::error("Failed to copy to the clipboard"))
    );
    assert!(!copied_anything());
    application.finish_copy(0, held);
    assert_copied_image(path);

    // Other systems have no such names.
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::ffi::OsStrExt;

        let unnamed = path.with_file_name(OsStr::from_bytes(b"\xff.ppm"));
        std::fs::copy(path, &unnamed).unwrap();
        application.show(0, &unnamed);
        let held = application.copy_and_hold(0);
        application.copy(0, KeyboardAction::CopyPath);
        assert_eq!(
            application.viewers[0].session.take_notice(),
            Some(Notice::error(
                "Failed to copy the path: it is not valid Unicode"
            ))
        );
        assert!(!copied_anything());
        application.finish_copy(0, held);
        assert_copied_image(&unnamed);
    }
}

#[test]
fn a_late_image_never_replaces_an_image_copied_in_another_window() {
    let folder = Headless::beside_folder(2, ToolbarMode::Pinned);
    let cli = cli(ToolbarMode::Pinned);
    let mut application = application(&cli);
    application.add_headless();
    application.show(0, &folder.paths[0]);
    application.show(1, &folder.paths[1]);

    // Whichever window copies last wins, and whichever encoder ends first.
    for (older, newer) in [(0, 1), (1, 0)] {
        for older_ends_first in [true, false] {
            let old = application.copy_and_hold(older);
            let new = application.copy_and_hold(newer);
            assert!(!copied_anything());
            if older_ends_first {
                application.finish_copy(older, old);
                assert!(!copied_anything());
                application.finish_copy(newer, new);
                assert_copied_image(&folder.paths[newer]);
            } else {
                application.finish_copy(newer, new);
                assert_copied_image(&folder.paths[newer]);
                application.finish_copy(older, old);
                assert!(!copied_anything());
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn a_path_that_is_not_unicode_is_not_copied_with_another_name() {
    use std::os::unix::ffi::OsStrExt;

    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    let path = headless.paths[0].with_file_name(OsStr::from_bytes(b"\xff.ppm"));
    std::fs::copy(&headless.paths[0], &path).unwrap();
    headless.app.select_path(path.clone(), None);
    headless.settle(&path);
    headless.copy_path();
    assert_eq!(
        headless.error(),
        "Failed to copy the path: it is not valid Unicode"
    );
    assert!(!copied_anything());
    headless.copy_image();
    headless.handle_until(|_| copied_anything());
    assert!(matches!(&take_copied()[0].1, SendData::Uris(uris) if uris[0].ends_with("%FF.ppm")));
}

#[test]
fn nothing_is_copied_without_an_image_or_for_held_keys() {
    let mut app = viewer(ToolbarMode::Pinned);
    for action in [KeyboardAction::CopyImage, KeyboardAction::CopyPath] {
        app.handle_keyboard_action(&HeadlessLoop, action);
        assert!(!app.clipboard.copy.is_running());
        assert_eq!(app.session.take_notice(), None);
    }
    assert!(!copied_anything());

    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    offer(&[(IMAGE_PNG, &gray_png(5))]);
    for shift in [ModifiersState::empty(), ModifiersState::SHIFT] {
        let primary = if cfg!(target_os = "macos") {
            ModifiersState::META
        } else {
            ModifiersState::CONTROL
        };
        headless.app.modifiers = primary | shift;
        for key in [KeyCode::KeyC, KeyCode::KeyV] {
            headless.key_event(key, true, false);
            headless.key_event(key, false, true);
        }
    }
    assert!(!headless.app.clipboard.copy.is_running());
    assert_eq!(headless.app.clipboard.pending_paste, None);
    assert!(!copied_anything());
}

#[test]
fn a_copy_that_is_ready_too_late_is_dropped() {
    type Leave = fn(&mut Headless);
    let leave: [Leave; 4] = [
        // Another image, another paste, no image, and a newer copy.
        |headless| headless.show(1),
        |headless| {
            offer(&[(IMAGE_PNG, &gray_png(5))]);
            headless.app.clipboard.pending_paste = None;
            let pasted = gray_png(5);
            let limits = headless.app.clipboard.decode_limits;
            let image = xl_view::decode::decode_memory(&pasted, limits).unwrap();
            headless.app.show_pasted_image(&PastedImage {
                image,
                encoded_bytes: 1,
                decode_time: Duration::ZERO,
            });
        },
        |headless| headless.app.close_image(),
        Headless::copy_path,
    ];
    for (index, leave) in leave.into_iter().enumerate() {
        let mut headless = Headless::open_folder(2, ToolbarMode::Pinned);
        headless.hold_clipboard = true;
        headless.copy_image();
        headless.run_until("the copy", |headless| !headless.held.is_empty());
        leave(&mut headless);
        let newer = FakeClipboard::with(|clipboard| clipboard.copied.take());
        assert_eq!(newer.is_some(), index == 3);
        headless.release_held();
        assert!(!copied_anything(), "{index}");
        headless.assert_no_notice();
    }
}

#[test]
fn a_failed_copy_is_reported() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    FakeClipboard::with(|clipboard| clipboard.broken = true);
    headless.copy_path();
    assert_eq!(headless.error(), "Failed to copy to the clipboard");
    headless.copy_image();
    headless.handle_until(|headless| !headless.app.clipboard.copy.is_running());
    assert_eq!(headless.error(), "Failed to copy to the clipboard");

    for (result, expected) in [
        (
            Some(Err(ClipboardError::TooLarge)),
            "Failed to copy the image: the image is too large",
        ),
        (None, "Failed to copy to the clipboard"),
    ] {
        headless.hold_clipboard = true;
        headless.copy_image();
        headless.run_until("the copy", |headless| !headless.held.is_empty());
        let Some(UserEvent::ImageCopied { generation, .. }) = headless.held.pop() else {
            panic!("the copy ended");
        };
        let failed = UserEvent::ImageCopied { generation, result };
        headless.app.handle_user_event(&HeadlessLoop, failed);
        assert_eq!(headless.error(), expected);
    }
}

#[test]
fn a_shown_animation_frame_is_copied_instead_of_the_first_one() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    let mut gif_bytes = Vec::new();
    let mut encoder = gif::Encoder::new(&mut gif_bytes, 2, 2, &[]).unwrap();
    for gray in [0, 255] {
        let palette = vec![gray, gray, gray, 0, 0, 0];
        let frame = gif::Frame::from_palette_pixels(2, 2, vec![0; 4], palette, None);
        encoder.write_frame(&frame).unwrap();
    }
    drop(encoder);
    headless.app.animation.start_for_memory(gif_bytes);
    let deadline = Instant::now() + TIMEOUT;
    for index in 0..2 {
        loop {
            let tick = headless.app.animation.poll(Instant::now());
            if let Some((generation, info)) = tick.needs_gpu_target {
                headless.app.animation.confirm_gpu_target(
                    generation,
                    info.source_width,
                    info.source_height,
                );
            }
            let frame = headless.app.animation.current_frame();
            if frame.is_some_and(|frame| frame.index == index) {
                break;
            }
            if frame.is_some() && !headless.app.animation.is_waiting_for_step() {
                let _ = headless.app.animation.step_forward();
            }
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    headless.copy_image();
    headless.handle_until(|_| copied_anything());
    let copied = take_copied();
    assert!(
        matches!(&copied[1].1, SendData::Bytes(png) if png_pixels(png) == ((2, 2), vec![255; 16]))
    );
}

#[test]
fn a_pasted_image_has_no_file_and_no_folder() {
    let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
    headless.press_key(KeyCode::KeyG, false);
    headless.settle(&headless.paths[0].clone());
    offer(&[(IMAGE_PNG, &gray_png(5))]);
    headless.paste_image();
    headless.assert_no_notice();
    assert!(headless.shows_pasted(5));
    headless.step();
    assert!(headless.app.gallery.visible);
    assert!(!headless.strip_shows());
    // The info panel and the toolbar show it.
    headless.press_key(KeyCode::KeyI, false);
    headless.step();
    headless.step();
    let image = headless.app.session.loaded_image().unwrap();
    assert_eq!(image.file_name, "Pasted image");
    assert!(!format!("{:?}", image.sections).contains("000.ppm"));
    assert!(headless.app.gallery.listing.is_none());
    assert_eq!(headless.app.current_folder_position(), None);
    assert!(!headless.app.session.is_decode_busy());

    // Everything that needs a file does nothing.
    let opened = headless.app.open_generation;
    for key in [
        KeyCode::Delete,
        KeyCode::F5,
        KeyCode::Home,
        KeyCode::End,
        KeyCode::ArrowLeft,
        KeyCode::ArrowRight,
    ] {
        headless.press_key(key, false);
        headless.assert_no_notice();
        assert!(!headless.app.session.is_opening(), "{key:?}");
        assert!(!headless.app.trash.is_busy());
    }
    headless.copy_path();
    headless.assert_no_notice();
    assert!(!copied_anything());
    assert_eq!(headless.app.open_generation, opened);
    // Without a GPU these only have to be accepted.
    for key in [
        KeyCode::Equal,
        KeyCode::Minus,
        KeyCode::KeyF,
        KeyCode::Digit1,
        KeyCode::KeyA,
        KeyCode::BracketRight,
        KeyCode::Space,
    ] {
        headless.press_key(key, false);
    }
    headless.step();
    assert!(headless.shows_pasted(5));

    headless.copy_image();
    headless.handle_until(|_| copied_anything());
    let copied = take_copied();
    let [(PNG, SendData::Bytes(png))] = &copied[..] else {
        panic!("{copied:?}");
    };
    assert_eq!(png_pixels(png), ((5, 2), vec![90; 5 * 2 * 3]));

    // A file that fails to open does not become a place to navigate from.
    let missing = headless.paths[0].with_file_name("missing.ppm");
    headless.app.select_path(missing, None);
    assert_eq!(headless.error(), "Failed to open missing.ppm: not found");
    headless.press_key(KeyCode::ArrowRight, false);
    assert!(!headless.app.session.is_opening());
    assert!(headless.shows_pasted(5));

    // Opening a file brings back its folder.
    headless.show(1);
    headless.run_until("the folder", |headless| {
        headless.app.current_folder_position() == Some((2, 3))
    });
    assert_eq!(headless.dimensions(), (4, 4));
}

#[test]
fn pasted_files_open_like_dropped_ones() {
    let mut headless = Headless::open_folder(2, ToolbarMode::Pinned);
    let second = headless.paths[1].clone();
    // Files are preferred to the picture that comes with them.
    let uris = format!("{}\r\n", uri(&second));
    offer(&[(IMAGE_PNG, &gray_png(5)), (URI_LIST, uris.as_bytes())]);
    headless.paste();
    assert_eq!(headless.deliver_fetch(), URI_LIST);
    headless.finish_paste();
    headless.assert_no_notice();
    headless.settle(&uri_path(&second));
    // The picture is not needed any more.
    assert!(FakeClipboard::with(|clipboard| clipboard
        .fetches
        .is_empty()));

    // Only the content of this file tells that it is an image.
    let unnamed = second.with_file_name("unnamed");
    std::fs::copy(&second, &unnamed).unwrap();
    let uris = format!(
        "{}\r\n{}",
        uri(&second.with_file_name("none")),
        uri(&unnamed)
    );
    offer(&[(URI_LIST, uris.as_bytes())]);
    headless.paste();
    headless.deliver_fetch();
    assert!(headless.app.has_incoming_files());
    headless.settle(&uri_path(&unnamed));
}

#[test]
fn a_picture_is_pasted_if_the_files_cannot_be() {
    let png = gray_png(5);
    let web = b"https://example.com/image.png".as_slice();
    for (uris, broken_type) in [
        (Ok(web.to_vec()), None),
        (Err(io::ErrorKind::BrokenPipe), None),
        (Ok(web.to_vec()), Some(URI_LIST)),
    ] {
        let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
        offer(&[(URI_LIST, web), (IMAGE_PNG, &png)]);
        FakeClipboard::with(|clipboard| {
            clipboard.content[0].content = uris;
            clipboard.broken_type = broken_type;
        });
        headless.paste();
        if broken_type.is_none() {
            assert_eq!(headless.deliver_fetch(), URI_LIST);
        }
        assert_eq!(headless.deliver_next_fetch(), IMAGE_PNG);
        headless.finish_paste();
        assert!(headless.shows_pasted(5));
        headless.assert_no_notice();
        FakeClipboard::with(|clipboard| clipboard.broken_type = None);
    }

    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    offer(&[(URI_LIST, web), (TEXT, web)]);
    headless.paste();
    headless.deliver_fetch();
    headless.finish_paste();
    assert_eq!(headless.error(), NOTHING_TO_PASTE);
    assert!(!headless.app.has_incoming_files());

    // The clipboard changed before the picture was requested.
    offer(&[(URI_LIST, web), (IMAGE_PNG, &png)]);
    headless.paste();
    offer(&[(TEXT, web)]);
    headless.deliver_fetch();
    headless.finish_paste();
    assert_eq!(headless.error(), UNREADABLE_CLIPBOARD);
}

/// Files that cannot be opened, each with the reason why.
fn unusable_files(folder: &Path) -> [(PathBuf, &'static str); 4] {
    let file = |name: &str, content: Option<&[u8]>| {
        let path = folder.join(name);
        if let Some(content) = content {
            std::fs::write(&path, content).unwrap();
        }
        path
    };
    let unsupported = "Failed to open the files: no supported image";
    [
        (
            file("missing.png", None),
            "Failed to open missing.png: not found",
        ),
        (file("notes.txt", Some(b"text")), unsupported),
        // Its content has to be looked at.
        (file("unnamed", Some(b"text")), unsupported),
        (
            file("corrupt.png", Some(b"\x89PNG\r\n\x1a\nbroken")),
            "Failed to open corrupt.png: ",
        ),
    ]
}

fn uri_list<'a>(paths: impl IntoIterator<Item = &'a PathBuf>) -> Vec<u8> {
    let uris: Vec<_> = paths.into_iter().map(|path| uri(path)).collect();
    uris.join("\r\n").into_bytes()
}

#[test]
fn a_picture_is_pasted_if_the_files_fail_to_open() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    let first = headless.paths[0].clone();
    let files = unusable_files(first.parent().unwrap());
    let all = files.iter().map(|(path, _)| path);
    let mut lists: Vec<_> = files
        .iter()
        .map(|(path, reason)| (uri_list([path]), *reason))
        .collect();
    // The only one that looks like an image tells the most.
    lists.push((uri_list(all.clone()), files[3].1));
    lists.push((uri_list(all.rev()), files[3].1));
    for (list, reason) in lists {
        // Without a picture, the reason shows and the image stays.
        headless.app.select_path(first.clone(), None);
        headless.settle(&first);
        let assert_failed = |headless: &mut Headless| {
            headless.finish_paste();
            let error = headless.error();
            assert!(error.starts_with(reason), "{error} instead of {reason}");
            assert_eq!(headless.shown(), first);
            assert!(!headless.app.has_incoming_files());
        };
        offer(&[(URI_LIST, &list)]);
        headless.paste();
        headless.deliver_fetch();
        assert_failed(&mut headless);

        // Also if the picture does not work either.
        offer(&[(URI_LIST, &list), (IMAGE_PNG, b"broken")]);
        headless.paste();
        headless.deliver_fetch();
        assert_eq!(headless.deliver_next_fetch(), IMAGE_PNG);
        assert_failed(&mut headless);

        // With one, nothing tells about the files.
        offer(&[(URI_LIST, &list), (IMAGE_PNG, &gray_png(5))]);
        headless.paste();
        headless.deliver_fetch();
        assert_eq!(headless.deliver_next_fetch(), IMAGE_PNG);
        headless.finish_paste();
        headless.assert_no_notice();
        assert!(headless.shows_pasted(5), "{reason}");
        assert!(!headless.app.session.is_opening());
    }
}

#[test]
fn the_next_pasted_file_opens_if_one_fails() {
    let mut headless = Headless::open_folder(2, ToolbarMode::Pinned);
    headless.settle(&headless.paths[0].clone());
    let files = unusable_files(headless.paths[0].parent().unwrap());
    let good = headless.paths[1].clone();
    // The corrupt file is only found out when it is decoded.
    let list = uri_list(files.iter().map(|(path, _)| path).chain([&good]));
    offer(&[(URI_LIST, &list), (IMAGE_PNG, &gray_png(5))]);
    headless.paste();
    headless.deliver_fetch();
    headless.finish_paste();
    headless.assert_no_notice();
    assert_eq!(headless.shown(), uri_path(&good));
    assert!(FakeClipboard::with(|clipboard| clipboard
        .fetches
        .is_empty()));
}

#[test]
fn a_pasted_file_that_is_deleted_while_it_opens_gives_way_to_the_picture() {
    delete_a_pasted_file_while_it_opens(Path::to_path_buf);
}

/// On Windows, the test above does this as well: the folder's paths start with
/// `\\?\`, which their URIs lose.
#[cfg(unix)]
#[test]
fn a_file_that_is_pasted_by_another_path_and_deleted_gives_way_to_the_picture() {
    delete_a_pasted_file_while_it_opens(|path| {
        let folder = path.parent().unwrap();
        let link = folder.join("link");
        std::os::unix::fs::symlink(folder, &link).unwrap();
        link.join(path.file_name().unwrap())
    });
}

/// `pasted_path` names the deleted file for the clipboard.
fn delete_a_pasted_file_while_it_opens(pasted_path: impl FnOnce(&Path) -> PathBuf) {
    let mut headless = Headless::open_folder(5, ToolbarMode::Pinned);
    let deleted = headless.paths[0].clone();
    let pasted = pasted_path(&deleted);
    headless.settle(&deleted);
    headless.start_delete();
    // Not a neighbor, so the deleted image is not in memory any more.
    let other = headless.paths[3].clone();
    headless.app.select_path(other.clone(), None);
    headless.settle(&other);
    headless.hold_decodes = true;
    offer(&[(URI_LIST, &uri_list([&pasted])), (IMAGE_PNG, &gray_png(5))]);
    headless.paste();
    headless.deliver_fetch();
    headless.run_until("the slow decode", |headless| !headless.held.is_empty());
    headless.finish_delete(Ok(()));
    headless.release_held();
    assert_eq!(headless.deliver_next_fetch(), IMAGE_PNG);
    headless.finish_paste();
    assert!(headless.shows_pasted(5));
}

/// Pastes a file that is only an image by its content, and holds back the end of
/// the search that finds it.
fn paste_and_hold_search(headless: &mut Headless) -> PathBuf {
    let path = headless.paths[0].with_file_name("found");
    std::fs::copy(&headless.paths[0], &path).unwrap();
    offer(&[(URI_LIST, &uri_list([&path])), (IMAGE_PNG, &gray_png(9))]);
    headless.hold_clipboard = true;
    headless.paste();
    headless.deliver_fetch();
    headless.run_until("the search", |headless| !headless.held.is_empty());
    assert!(matches!(
        headless.held[..],
        [UserEvent::PastedFilesSearched { .. }]
    ));
    path
}

#[test]
fn a_search_among_pasted_files_ends_with_its_paste() {
    // Navigation goes on, although the search ends first.
    let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
    headless.settle(&headless.paths[0].clone());
    paste_and_hold_search(&mut headless);
    headless.press_key(KeyCode::ArrowRight, false);
    let target = headless.app.session.search_target();
    assert!(target.is_some());
    headless.release_held();
    assert_eq!(headless.app.session.search_target(), target);
    assert!(!headless.app.has_incoming_files());
    let next = headless.paths[1].clone();
    headless.settle(&next);

    // So does a newer paste, whether of an image or of a file.
    for is_file in [false, true] {
        let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
        headless.settle(&headless.paths[0].clone());
        let shown = headless.paths[0].clone();
        paste_and_hold_search(&mut headless);
        let newer = headless.paths[2].clone();
        if is_file {
            offer(&[(URI_LIST, &uri_list([&newer]))]);
        } else {
            offer(&[(IMAGE_PNG, &gray_png(5))]);
        }
        headless.paste();
        headless.release_held();
        assert_eq!(headless.shown(), shown);
        assert!(!headless.app.session.is_opening());
        assert!(headless.app.has_incoming_files());
        headless.deliver_fetch();
        headless.finish_paste();
        headless.assert_no_notice();
        if is_file {
            headless.settle(&uri_path(&newer));
        } else {
            assert!(headless.shows_pasted(5));
        }
    }

    // And a paste goes on if nothing else happens.
    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    let found = paste_and_hold_search(&mut headless);
    headless.release_held();
    headless.settle(&uri_path(&found));
}

#[test]
fn files_that_were_dropped_earlier_do_not_replace_a_pasted_one() {
    let mut headless = Headless::open_folder(2, ToolbarMode::Pinned);
    let first = headless.paths[0].clone();
    headless.settle(&first);
    let dropped = first.with_file_name("dropped");
    std::fs::copy(&first, &dropped).unwrap();
    headless.hold_probes = true;
    headless.app.open_paths(vec![dropped]);
    headless.run_until("the check of the file", |headless| {
        !headless.held.is_empty()
    });
    // The paths of another drop have not arrived yet.
    headless.app.pending_drop = Some(PendingDrop {
        id: DataTransferId::from_raw(-1),
        fetch_serial: AsyncRequestSerial::get(),
        dropped: true,
        data: None,
    });
    let pasted = headless.paths[1].clone();
    offer(&[(URI_LIST, &uri_list([&pasted]))]);
    headless.paste();
    headless.deliver_fetch();
    headless.finish_paste();
    headless.release_held();
    assert!(headless.app.pending_drop.is_none());
    assert!(!headless.app.session.is_opening());
    headless.settle(&uri_path(&pasted));
}

#[test]
fn a_pasted_file_that_opens_too_late_is_not_shown() {
    type Replace = fn(&mut Headless);
    let replace: [(&str, Replace); 4] = [
        // None of these shows another image in the end.
        ("an image that fails", |headless| {
            offer(&[(IMAGE_PNG, b"broken")]);
            headless.paste();
        }),
        ("an empty clipboard", |headless| {
            offer(&[]);
            headless.paste();
        }),
        ("no previous image", |headless| {
            headless.press_key(KeyCode::ArrowLeft, false);
        }),
        ("a reload", |headless| {
            headless.press_key(KeyCode::F5, false);
            assert!(headless.app.session.is_opening());
        }),
    ];
    for (name, replace) in replace {
        let mut headless = Headless::open_folder(5, ToolbarMode::Pinned);
        let first = headless.paths[0].clone();
        headless.settle(&first);
        // Not a neighbor, so it has to be decoded.
        let pasted = headless.paths[3].clone();
        offer(&[(URI_LIST, &uri_list([&pasted]))]);
        headless.hold_decodes = true;
        headless.paste();
        headless.deliver_fetch();
        headless.run_until("the slow decode", |headless| !headless.held.is_empty());
        replace(&mut headless);
        // The decode has worked, and ends before the replacement does.
        headless.release_held();
        assert_eq!(headless.shown(), first, "{name}");
        if FakeClipboard::with(|clipboard| !clipboard.fetches.is_empty()) {
            headless.deliver_fetch();
        }
        headless.run_until("the replacement to end", |headless| {
            assert_eq!(headless.shown(), first, "{name}");
            !headless.app.session.is_opening() && !headless.app.has_incoming_files()
        });
        assert_eq!(headless.shown(), first, "{name}");
    }
}

#[test]
fn navigation_while_a_pasted_file_opens_gives_up_the_picture() {
    let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
    headless.settle(&headless.paths[0].clone());
    let corrupt = unusable_files(headless.paths[0].parent().unwrap())[3]
        .0
        .clone();
    offer(&[(URI_LIST, &uri_list([&corrupt])), (IMAGE_PNG, &gray_png(5))]);
    headless.hold_decodes = true;
    headless.paste();
    headless.deliver_fetch();
    headless.run_until("the slow decode", |headless| !headless.held.is_empty());
    // Until then, nothing is deleted.
    headless.press_key(KeyCode::Delete, false);
    assert!(!headless.app.trash.is_busy());
    headless.press_key(KeyCode::ArrowRight, false);
    assert_eq!(headless.app.clipboard.pending_paste, None);
    headless.release_held();
    let next = headless.paths[1].clone();
    headless.settle(&next);
    assert!(FakeClipboard::with(|clipboard| clipboard
        .fetches
        .is_empty()));
}

#[test]
fn a_png_is_requested_by_its_own_type() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    let png = gray_png(5);
    offer(&[
        (UNNAMED_IMAGE, b"other"),
        (IMAGE_JPEG, b"other"),
        (IMAGE_PNG, &png),
    ]);
    headless.paste();
    assert_eq!(headless.deliver_fetch(), IMAGE_PNG);
    headless.handle_until(|headless| headless.shows_pasted(5));

    // A format without a name is decoded by its content.
    offer(&[(TEXT, b"text"), (UNNAMED_IMAGE, &gray_png(6))]);
    headless.paste_image();
    assert!(headless.shows_pasted(6));
}

#[test]
fn a_failed_paste_keeps_the_image() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    let first = headless.paths[0].clone();
    let assert_kept = |headless: &Headless| {
        assert_eq!(headless.shown(), first);
        assert!(!headless.app.has_incoming_files());
        assert!(!headless.app.clipboard.paste.is_running());
    };
    // Empty, and without anything usable.
    for content in [&[][..], &[(TEXT, b"text".as_slice())]] {
        offer(content);
        headless.paste();
        assert_eq!(headless.error(), NOTHING_TO_PASTE);
        assert_kept(&headless);
    }
    let mut broken = gray_png(5);
    broken.truncate(40);
    for content in [&broken[..], b"not an image", b""] {
        offer(&[(IMAGE_PNG, content)]);
        headless.paste_image();
        let error = headless.error();
        assert!(error.starts_with("Failed to paste the image: "), "{error}");
        assert_kept(&headless);
    }
    // The other program gave up, or the request fails at once.
    FakeClipboard::with(|clipboard| {
        clipboard.content[0].content = Err(io::ErrorKind::BrokenPipe);
    });
    headless.paste_image();
    assert_eq!(headless.error(), UNREADABLE_CLIPBOARD);
    assert_kept(&headless);
    FakeClipboard::with(|clipboard| clipboard.broken_type = Some(IMAGE_PNG));
    headless.paste();
    assert_eq!(headless.error(), UNREADABLE_CLIPBOARD);
    assert_kept(&headless);
    FakeClipboard::with(|clipboard| clipboard.broken = true);
    headless.paste();
    assert_eq!(headless.error(), UNREADABLE_CLIPBOARD);
    assert_kept(&headless);
    // The image can still be deleted.
    assert_eq!(headless.start_delete(), first);
}

#[test]
fn a_paste_that_crashes_is_reported_and_the_next_one_works() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    let first = headless.paths[0].clone();
    for (data_type, expected) in [
        (IMAGE_PNG, "Failed to paste the image: the decoder crashed"),
        (URI_LIST, UNREADABLE_CLIPBOARD),
    ] {
        offer(&[(data_type, b"")]);
        FakeClipboard::with(|clipboard| clipboard.content[0].content = Err(CRASH));
        headless.paste_image();
        assert_eq!(headless.error(), expected);
        assert_eq!(headless.shown(), first);
        assert!(!headless.app.clipboard.paste.is_running());
    }
    offer(&[(IMAGE_PNG, &gray_png(5))]);
    headless.paste_image();
    assert!(headless.shows_pasted(5));
}

#[test]
fn data_that_is_not_ready_is_read_when_it_is_reported_again() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    let not_ready = |fetch: &Fetch| {
        let mut fetch = fetch.clone();
        fetch.2.content = Err(io::ErrorKind::WouldBlock);
        fetch
    };
    offer(&[(URI_LIST, b"none"), (IMAGE_PNG, &gray_png(5))]);
    headless.paste();
    let files = Headless::take_fetch();
    headless.deliver(not_ready(&files));
    headless.handle_until(|headless| !headless.app.clipboard.paste.is_running());
    headless.assert_no_notice();
    assert!(headless.app.has_incoming_files());
    headless.deliver(files);
    headless.handle_until(|_| FakeClipboard::with(|clipboard| !clipboard.fetches.is_empty()));
    let image = Headless::take_fetch();
    headless.deliver(not_ready(&image));
    headless.handle_until(|headless| !headless.app.clipboard.paste.is_running());
    headless.assert_no_notice();
    assert!(headless.app.has_incoming_files());
    headless.deliver(image);
    headless.handle_until(|headless| headless.shows_pasted(5));
}

#[test]
fn nothing_is_deleted_while_an_image_is_being_pasted() {
    let mut headless = Headless::open_folder(2, ToolbarMode::Pinned);
    let first = headless.paths[0].clone();
    headless.settle(&first);
    offer(&[(IMAGE_PNG, &gray_png(5))]);
    let refuses_to_delete = |headless: &mut Headless| {
        headless.press_key(KeyCode::Delete, false);
        assert!(!headless.app.trash.is_busy());
    };
    headless.hold_clipboard = true;
    headless.paste();
    refuses_to_delete(&mut headless);
    headless.deliver_fetch();
    refuses_to_delete(&mut headless);
    headless.run_until("the slow decode", |headless| !headless.held.is_empty());
    refuses_to_delete(&mut headless);
    assert_eq!(headless.shown(), first);
    headless.release_held();
    assert!(headless.shows_pasted(5));
    refuses_to_delete(&mut headless);
    assert!(first.exists());
}

#[test]
fn a_paste_goes_before_the_successor_of_a_deleted_image() {
    for is_image in [true, false] {
        let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
        let first = headless.paths[0].clone();
        headless.settle(&first);
        delete_and_search(&mut headless);
        let png = gray_png(5);
        offer(&[(IMAGE_PNG, if is_image { &png } else { b"broken" })]);
        headless.paste();
        // The lookup of the successor ends before the data arrives.
        for _ in 0..20 {
            headless.step();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(headless.shown(), first);
        headless.deliver_fetch();
        if is_image {
            headless.run_until("the pasted image", |headless| headless.shows_pasted(5));
            for _ in 0..5 {
                headless.step();
            }
            assert!(headless.shows_pasted(5));
        } else {
            let next = headless.paths[1].clone();
            headless.settle(&next);
        }
    }
}

#[test]
fn whatever_the_user_opens_later_replaces_a_paste() {
    type Open = fn(&mut Headless);
    let open: [(&str, usize, Open); 5] = [
        ("navigation", 1, |headless| {
            headless.press_key(KeyCode::ArrowRight, false);
        }),
        ("a reload", 0, |headless| {
            headless.press_key(KeyCode::F5, false);
        }),
        ("the file picker", 2, |headless| {
            let path = headless.paths[2].clone();
            headless
                .app
                .handle_file_picker_result(FilePickerResult::Selected(path));
        }),
        ("a tile", 2, |headless| {
            headless.app.handle_ui_action(Action::SelectImage(2));
        }),
        ("a drop", 2, |headless| {
            let id = DataTransferId::from_raw(-1);
            headless.app.pending_drop = Some(PendingDrop {
                id,
                fetch_serial: AsyncRequestSerial::get(),
                dropped: false,
                data: Some(PendingDropData::Paths(vec![headless.paths[2].clone()])),
            });
            headless.app.handle_file_dropped(id);
        }),
    ];
    for (name, shown, open) in open {
        // While the data is on its way, and while it is decoded.
        for decoding in [false, true] {
            let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
            headless.settle(&headless.paths[0].clone());
            offer(&[(IMAGE_PNG, &gray_png(5))]);
            headless.hold_clipboard = true;
            headless.paste();
            let fetch = Headless::take_fetch();
            if decoding {
                headless.deliver(fetch.clone());
                headless.run_until("the decode", |headless| !headless.held.is_empty());
            }
            open(&mut headless);
            assert_eq!(headless.app.clipboard.pending_paste, None, "{name}");
            headless.deliver(fetch);
            assert!(!headless.app.clipboard.paste.is_running(), "{name}");
            headless.release_held();
            let shown = headless.paths[shown].clone();
            headless.settle(&shown);
        }
    }
}

#[test]
fn a_paste_replaces_whatever_was_opened_before_it() {
    let mut headless = Headless::open_folder(6, ToolbarMode::Pinned);
    headless.settle(&headless.paths[0].clone());
    // One image is still decoded, files are checked, and a folder is searched.
    headless.hold_decodes = true;
    headless.hold_probes = true;
    let slow = headless.paths[4].clone();
    headless.app.select_path(slow, Some(FolderDirection::Next));
    headless.run_until("the slow decode", |headless| !headless.held.is_empty());
    let unnamed = headless.paths[0].with_file_name("unnamed");
    std::fs::copy(&headless.paths[0], &unnamed).unwrap();
    headless.app.open_paths(vec![unnamed]);
    headless.run_until("the check of the file", |headless| headless.held.len() == 2);
    headless.press_key(KeyCode::End, false);

    offer(&[(IMAGE_PNG, &gray_png(5))]);
    headless.paste();
    // An older paste does not count any more.
    let old = Headless::take_fetch();
    offer(&[(IMAGE_PNG, &gray_png(6))]);
    headless.paste();
    headless.deliver(old);
    assert!(!headless.app.clipboard.paste.is_running());
    headless.deliver_fetch();
    headless.run_until("the pasted image", |headless| {
        headless.app.session.current_path().is_none()
    });
    headless.release_held();
    for _ in 0..20 {
        headless.step();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(headless.shows_pasted(6));
    assert!(!headless.app.session.is_opening());
}

#[test]
fn a_deletion_that_ends_late_leaves_the_pasted_image() {
    let mut headless = Headless::open_folder(2, ToolbarMode::Pinned);
    headless.settle(&headless.paths[0].clone());
    headless.start_delete();
    offer(&[(IMAGE_PNG, &gray_png(5))]);
    headless.paste_image();
    headless.finish_delete(Ok(()));
    for _ in 0..5 {
        headless.step();
    }
    assert!(headless.shows_pasted(5));
    assert!(!headless.app.session.is_opening());
}
