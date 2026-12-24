use std::ffi::OsStr;
use std::fs::DirEntry;
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use rfd::FileDialog;
use winit::data_transfer::TypedData;
use winit::window::Window;
use xl_view::decode::ImageKey;

pub(super) fn dropped_file_paths(value: &dyn TypedData) -> std::io::Result<Vec<PathBuf>> {
    // Preserve transfer errors so the caller can retry an unfinished drop.
    let uris = value.try_as_uris()?;
    Ok(uris
        .into_iter()
        .filter_map(|uri| dropped_file_path(&uri))
        .collect())
}

/// Converts a `file:` URI to a path without consulting the file system.
fn dropped_file_path(uri: &str) -> Option<PathBuf> {
    let url = url::Url::parse(uri).ok()?;
    if url.scheme() != "file" {
        return None;
    }
    let path = url.to_file_path().ok()?;
    if path.as_os_str().as_encoded_bytes().contains(&0) {
        return None;
    }
    Some(path)
}

#[derive(Debug)]
pub(super) enum FilePickerResult {
    Selected(PathBuf),
    Canceled,
    Unsupported(PathBuf),
}

/// The folder holding the current image could not be listed.
#[derive(Debug, thiserror::Error)]
#[error("failed to read {}: {source}", .folder.display())]
pub(super) struct FolderReadError {
    folder: PathBuf,
    source: io::Error,
}

impl FolderReadError {
    pub(super) fn new(folder: &Path, source: io::Error) -> Self {
        Self {
            folder: folder.to_path_buf(),
            source,
        }
    }

    /// A short reason for a toast. The log keeps the full error.
    pub(super) fn reason(&self) -> &'static str {
        io_failure_reason(&self.source)
    }
}

/// A short reason why a file or folder could not be read, for a toast. It
/// leaves out the path and the system's error code.
pub(super) fn io_failure_reason(error: &io::Error) -> &'static str {
    match error.kind() {
        io::ErrorKind::NotFound => "not found",
        io::ErrorKind::PermissionDenied => "permission denied",
        _ => "could not be read",
    }
}

/// The toast for a file that failed to open, such as
/// "Failed to open image.jxl: not found".
pub(super) fn open_failure(path: &Path, reason: &str) -> String {
    format!("Failed to open {}: {reason}", file_name(path))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FolderDirection {
    Previous,
    Next,
}

/// Where an image lies among those that folder navigation visits.
#[derive(Debug, Eq, PartialEq)]
pub(super) struct FolderPosition {
    pub(super) path: PathBuf,
    /// One-based.
    pub(super) index: usize,
    pub(super) count: usize,
}

/// An image file as it was when it was listed or decoded. Once the file has
/// changed, it is no longer equal to this one.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) struct ImageFile {
    pub(super) path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
}

impl ImageFile {
    /// `None` when `path` is not a file or cannot be inspected.
    fn inspect(path: PathBuf) -> Option<Self> {
        let metadata = path.metadata().ok()?;
        metadata.is_file().then(|| Self {
            path,
            len: metadata.len(),
            modified: metadata.modified().ok(),
        })
    }

    /// The file at `path` that was decoded as `key`.
    pub(super) fn from_key(path: &Path, key: &ImageKey) -> Self {
        Self {
            path: path.to_path_buf(),
            len: key.source_len,
            modified: Some(key.source_modified),
        }
    }

    /// The key that decoding this file uses, if its path has no symbolic
    /// links.
    pub(super) fn key(&self) -> Option<ImageKey> {
        Some(ImageKey {
            normalized_path: self.path.clone(),
            source_len: self.len,
            source_modified: self.modified?,
        })
    }

    #[cfg(test)]
    pub(super) fn for_test(path: impl Into<PathBuf>, len: u64) -> Self {
        Self {
            path: path.into(),
            len,
            modified: Some(SystemTime::UNIX_EPOCH),
        }
    }
}

/// Ordered navigable images in the current folder and the current image's
/// zero-based index within them.
#[derive(Debug, Eq, PartialEq)]
pub(super) struct FolderListing {
    pub(super) files: Vec<ImageFile>,
    pub(super) current_index: Option<usize>,
}

#[derive(Debug)]
pub(super) struct NeighborPaths {
    pub(super) previous: Option<PathBuf>,
    pub(super) next: Option<PathBuf>,
}

impl FolderDirection {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Previous => "previous",
            Self::Next => "next",
        }
    }
}

pub(super) fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

pub(super) fn is_supported_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(OsStr::to_str)
        .is_some_and(|extension| {
            xl_view::decode::SUPPORTED_EXTENSIONS
                .iter()
                .any(|supported| extension.eq_ignore_ascii_case(supported))
        })
}

fn is_hidden_path(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name.as_encoded_bytes().starts_with(b"."))
        || has_hidden_file_attribute(path)
}

#[cfg(target_os = "windows")]
fn has_hidden_file_attribute(path: &Path) -> bool {
    use std::os::windows::fs::MetadataExt;

    const FILE_ATTRIBUTE_HIDDEN: u32 = 0x2;
    path.metadata()
        .is_ok_and(|metadata| metadata.file_attributes() & FILE_ATTRIBUTE_HIDDEN != 0)
}

#[cfg(not(target_os = "windows"))]
const fn has_hidden_file_attribute(_path: &Path) -> bool {
    false
}

/// Makes a path from the command line absolute. Symbolic links are kept, so
/// the image stays in the folder it was opened from.
///
/// A bare file name has an empty parent, which can neither be listed for
/// folder navigation nor given to the file picker.
///
/// Under Linux `AppImage`, `AppRun` changes the working directory into the
/// mounted `AppDir` before launching `candela`, so relative arguments are
/// resolved against `OWD` (the original working directory) when both
/// `APPIMAGE` and `OWD` are set.
pub(super) fn absolute_path(path: &Path) -> PathBuf {
    #[cfg(target_os = "linux")]
    {
        absolute_path_with_appimage(
            path,
            std::env::var_os("APPIMAGE").as_deref(),
            std::env::var_os("OWD").as_deref(),
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        // A path that cannot be made absolute is left to fail when it is opened.
        std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
    }
}

#[cfg(target_os = "linux")]
fn absolute_path_with_appimage(
    path: &Path,
    appimage: Option<&OsStr>,
    owd: Option<&OsStr>,
) -> PathBuf {
    let resolved = if path.is_relative()
        && appimage.is_some_and(|value| !value.is_empty())
        && let Some(owd) = owd.map(Path::new).filter(|dir| dir.is_absolute())
    {
        owd.join(path)
    } else {
        path.to_path_buf()
    };

    // A path that cannot be made absolute is left to fail when it is opened.
    std::path::absolute(&resolved).unwrap_or(resolved)
}

/// Checks whether an explicitly selected or dropped path is a supported image,
/// accepting both recognized extensions and extensionless/misnamed files whose
/// magic bytes match a supported decoder. Folder navigation keeps extension-only
/// filtering via [`is_supported_image_path`].
fn is_selectable_image_path(path: &Path) -> bool {
    is_supported_image_path(path) || xl_view::decode::is_supported_image_file(path)
}

pub(super) fn first_image_path(paths: &[PathBuf]) -> Option<PathBuf> {
    paths
        .iter()
        .find(|path| is_selectable_image_path(path))
        .cloned()
}

pub(super) fn select_image_file(
    window: &dyn Window,
    current_folder: Option<PathBuf>,
) -> FilePickerResult {
    let chooser = FileDialog::new()
        .set_parent(window)
        .set_title("Open image")
        .add_filter("Images", xl_view::decode::SUPPORTED_EXTENSIONS)
        .add_filter("All files", &["*"]);
    let chooser = if let Some(folder) = current_folder {
        chooser.set_directory(folder)
    } else {
        chooser
    };

    classify_picked_file(chooser.pick_file())
}

fn classify_picked_file(picked: Option<PathBuf>) -> FilePickerResult {
    match picked {
        Some(path) if is_selectable_image_path(&path) => FilePickerResult::Selected(path),
        Some(path) => FilePickerResult::Unsupported(path),
        None => FilePickerResult::Canceled,
    }
}

/// The image before or after `current_path`, with its place in the folder
/// like `folder_listing` finds it.
pub(super) fn adjacent_image_path(
    current_path: &Path,
    direction: FolderDirection,
) -> Result<Option<FolderPosition>, FolderReadError> {
    let mut paths = sorted_folder_images(current_path)?;
    let Some(adjacent) = choose_adjacent_path(&paths, current_path, direction) else {
        return Ok(None);
    };
    // A hidden image is only listed while it is the one shown.
    if is_hidden_path(current_path) {
        paths.retain(|path| path.file_name() != current_path.file_name());
    }
    Ok(paths
        .iter()
        .position(|path| *path == adjacent)
        .map(|index| FolderPosition {
            path: adjacent,
            index: index + 1,
            count: paths.len(),
        }))
}

pub(super) fn neighboring_image_paths(
    current_path: &Path,
) -> Result<NeighborPaths, FolderReadError> {
    let paths = sorted_folder_images(current_path)?;
    Ok(NeighborPaths {
        previous: choose_adjacent_path(&paths, current_path, FolderDirection::Previous),
        next: choose_adjacent_path(&paths, current_path, FolderDirection::Next),
    })
}

/// The navigable images in `current_path`'s folder, in navigation order,
/// along with `current_path`'s zero-based index.
pub(super) fn folder_listing(current_path: &Path) -> Result<FolderListing, FolderReadError> {
    let files = sorted_folder_files(current_path)?;
    let current_name = current_path.file_name();
    let current_index = files
        .iter()
        .position(|file| file.path.file_name() == current_name);
    Ok(FolderListing {
        files,
        current_index,
    })
}

/// The images that folder navigation visits from `current_path`, in order.
/// Reading every file's metadata would take most of the scan, so only links
/// are inspected.
fn sorted_folder_images(current_path: &Path) -> Result<Vec<PathBuf>, FolderReadError> {
    let mut paths = folder_candidates(current_path)?
        .filter(|(entry, path)| match entry.file_type() {
            Ok(file_type) if !file_type.is_symlink() => file_type.is_file(),
            _ => path.is_file(),
        })
        .map(|(_, path)| path)
        .collect::<Vec<_>>();
    sort_by_name(&mut paths, PathBuf::as_path);
    Ok(paths)
}

fn sorted_folder_files(current_path: &Path) -> Result<Vec<ImageFile>, FolderReadError> {
    let mut files = folder_candidates(current_path)?
        .filter_map(|(_, path)| ImageFile::inspect(path))
        .collect::<Vec<_>>();
    sort_by_name(&mut files, |file| file.path.as_path());
    Ok(files)
}

/// Everything in `current_path`'s folder that is named like a navigable
/// image. It may still be a folder or a broken link.
fn folder_candidates(
    current_path: &Path,
) -> Result<impl Iterator<Item = (DirEntry, PathBuf)>, FolderReadError> {
    let parent = current_path.parent().unwrap_or_else(|| Path::new("."));
    let current_name = current_path.file_name();
    let entries =
        std::fs::read_dir(parent).map_err(|source| FolderReadError::new(parent, source))?;
    // Once the directory is open, scan it best-effort: one entry may disappear
    // or become unreadable without hiding the other navigable images.
    Ok(entries
        .filter_map(Result::ok)
        .map(|entry| {
            let path = entry.path();
            (entry, path)
        })
        .filter(move |(_, path)| {
            is_supported_image_path(path)
                && (path.file_name() == current_name || !is_hidden_path(path))
        }))
}

fn sort_by_name<T>(items: &mut [T], path: impl Fn(&T) -> &Path) {
    // The exact name orders names that differ only in case, which the
    // directory may list in any order.
    items.sort_by_cached_key(|item| {
        let name = file_name(path(item));
        (name.to_lowercase(), name)
    });
}

fn choose_adjacent_path(
    sorted_paths: &[PathBuf],
    current_path: &Path,
    direction: FolderDirection,
) -> Option<PathBuf> {
    let current_name = current_path.file_name()?;
    let index = sorted_paths
        .iter()
        .position(|path| path.file_name() == Some(current_name))?;
    let adjacent = match direction {
        FolderDirection::Previous => index.checked_sub(1),
        FolderDirection::Next => index
            .checked_add(1)
            .filter(|index| *index < sorted_paths.len()),
    }?;
    Some(sorted_paths[adjacent].clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::TestTempDir;

    #[test]
    fn dropped_file_urls_decode_names_and_reject_unusable_entries() {
        #[cfg(target_os = "windows")]
        let (uri, path) = (
            "file:///C:/Pictures/space%20%E9%9B%AA%23%25+.jxl",
            r"C:\Pictures\space 雪#%+.jxl",
        );
        #[cfg(not(target_os = "windows"))]
        let (uri, path) = (
            "file:///tmp/space%20%E9%9B%AA%23%25+.jxl",
            "/tmp/space 雪#%+.jxl",
        );
        assert_eq!(dropped_file_path(uri), Some(PathBuf::from(path)));
        for invalid in ["https://localhost/tmp/image.jxl", "not a URI"] {
            assert_eq!(dropped_file_path(invalid), None);
        }
        assert_eq!(dropped_file_path(&format!("{uri}%00")), None);
    }

    #[test]
    fn a_listing_tells_when_a_file_was_overwritten() {
        let directory = TestTempDir::new("xl-view-overwritten-file");
        let path = directory.path().join("a.jxl");
        std::fs::write(&path, [1]).unwrap();
        let before = folder_listing(&path).unwrap();
        assert_eq!(folder_listing(&path).unwrap(), before);
        let key = ImageKey::from_path(&path).unwrap();
        assert_eq!(ImageFile::from_key(&path, &key), before.files[0]);
        // The length differs, so the test does not depend on the clock.
        std::fs::write(&path, [1, 2]).unwrap();
        assert_ne!(folder_listing(&path).unwrap(), before);
    }

    #[test]
    fn dot_prefixed_names_are_hidden_on_every_platform() {
        assert!(is_hidden_path(Path::new(".image.jxl")));
        assert!(is_hidden_path(Path::new("folder/._image.jxl")));
        assert!(!is_hidden_path(Path::new("folder/image.jxl")));
    }

    #[test]
    fn folder_neighbors_exclude_hidden_images_but_retain_a_hidden_anchor() {
        let directory = TestTempDir::new("xl-view-hidden-navigation");
        let hidden = directory.path().join("._sidecar.jxl");
        let first = directory.path().join("a.jxl");
        let second = directory.path().join("b.jxl");
        for path in [&hidden, &first, &second] {
            std::fs::write(path, []).unwrap();
        }

        let visible_neighbors = neighboring_image_paths(&first).unwrap();
        assert_eq!(visible_neighbors.previous, None);
        assert_eq!(visible_neighbors.next, Some(second.clone()));

        let hidden_neighbors = neighboring_image_paths(&hidden).unwrap();
        assert_eq!(hidden_neighbors.previous, None);
        assert_eq!(hidden_neighbors.next, Some(first.clone()));

        // The position counts what navigation visits, so a hidden image
        // counts only while it is the one shown.
        let position = |path: &Path| {
            let listing = folder_listing(path).unwrap();
            (listing.current_index, listing.files.len())
        };
        assert_eq!(position(&first), (Some(0), 2));
        assert_eq!(position(&second), (Some(1), 2));
        assert_eq!(position(&hidden), (Some(0), 3));
        assert_eq!(position(&directory.path().join("missing.jxl")), (None, 2));
        // Navigation finds the same place for the image it opens.
        let next = |path: &Path| adjacent_image_path(path, FolderDirection::Next).unwrap();
        let place = |path: &Path, index| FolderPosition {
            path: path.to_path_buf(),
            index,
            count: 2,
        };
        assert_eq!(next(&first), Some(place(&second, 2)));
        assert_eq!(next(&hidden), Some(place(&first, 1)));
    }

    #[cfg(unix)]
    #[test]
    fn navigation_follows_links_to_images_and_skips_folders_and_broken_links() {
        use std::os::unix::fs::symlink;

        let directory = TestTempDir::new("candela-linked-navigation");
        let path = |name| directory.path().join(name);
        std::fs::write(path("a.jxl"), []).unwrap();
        std::fs::create_dir(path("b.jxl")).unwrap();
        symlink("missing.jxl", path("c.jxl")).unwrap();
        symlink("b.jxl", path("d.jxl")).unwrap();
        symlink("a.jxl", path("e.jxl")).unwrap();

        // Both scans agree, although only the listing reads every file's
        // metadata.
        let listing = folder_listing(&path("a.jxl")).unwrap();
        let listed: Vec<_> = listing.files.into_iter().map(|file| file.path).collect();
        assert_eq!(listed, [path("a.jxl"), path("e.jxl")]);
        assert_eq!(sorted_folder_images(&path("a.jxl")).unwrap(), listed);
        assert_eq!(
            adjacent_image_path(&path("a.jxl"), FolderDirection::Next).unwrap(),
            Some(FolderPosition {
                path: path("e.jxl"),
                index: 2,
                count: 2,
            })
        );
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_hidden_attribute_is_recognized() {
        use std::os::windows::fs::OpenOptionsExt;

        const FILE_ATTRIBUTE_HIDDEN: u32 = 0x2;
        let directory = TestTempDir::new("xl-view-hidden-attribute");
        let path = directory.path().join("image.jxl");
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .attributes(FILE_ATTRIBUTE_HIDDEN)
            .open(&path)
            .unwrap();
        assert!(is_hidden_path(&path));
    }

    #[test]
    fn displayed_file_name_does_not_expose_parent_directories() {
        assert_eq!(
            file_name(Path::new("/home/user/private/photo.jxl")),
            "photo.jxl"
        );
    }

    #[test]
    fn bare_file_name_gets_a_folder_that_can_be_listed() {
        let path = absolute_path(Path::new("image.jxl"));
        assert!(path.is_absolute());
        assert_eq!(path.file_name(), Some(OsStr::new("image.jxl")));
        // The empty parent of the bare name cannot be read.
        assert!(neighboring_image_paths(&path).is_ok());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn appimage_resolves_relative_cli_paths_against_owd() {
        let appimage = Some(OsStr::new("/opt/candela.AppImage"));
        let owd = Some(OsStr::new("/home/user/pictures"));

        assert_eq!(
            absolute_path_with_appimage(Path::new("photo.jxl"), appimage, owd),
            PathBuf::from("/home/user/pictures/photo.jxl")
        );
        assert_eq!(
            absolute_path_with_appimage(Path::new("./nested/photo.avif"), appimage, owd),
            PathBuf::from("/home/user/pictures/nested/photo.avif")
        );
        // Absolute arguments stay untouched even under AppImage.
        assert_eq!(
            absolute_path_with_appimage(Path::new("/tmp/other.png"), appimage, owd),
            PathBuf::from("/tmp/other.png")
        );

        let expected_from_cwd =
            std::path::absolute(Path::new("photo.jxl")).expect("current directory is readable");
        // Without APPIMAGE, or without a usable OWD, fall back to the current directory.
        assert_eq!(
            absolute_path_with_appimage(Path::new("photo.jxl"), None, owd),
            expected_from_cwd
        );
        assert_eq!(
            absolute_path_with_appimage(Path::new("photo.jxl"), Some(OsStr::new("")), owd),
            expected_from_cwd
        );
        assert_eq!(
            absolute_path_with_appimage(Path::new("photo.jxl"), appimage, None),
            expected_from_cwd
        );
        assert_eq!(
            absolute_path_with_appimage(
                Path::new("photo.jxl"),
                appimage,
                Some(OsStr::new("relative/owd"))
            ),
            expected_from_cwd
        );
    }

    #[test]
    fn dropped_paths_choose_the_first_image() {
        let paths = [
            PathBuf::from("notes.txt"),
            PathBuf::from("first.JXL"),
            PathBuf::from("second.jxl"),
        ];
        assert_eq!(first_image_path(&paths), Some(PathBuf::from("first.JXL")));
        assert_eq!(first_image_path(&[PathBuf::from("notes.txt")]), None);
    }

    #[test]
    fn explicit_selection_accepts_extensionless_and_misnamed_images() {
        let dir = TestTempDir::new("xl-view-magic-selection");
        let plain_txt = dir.path().join("notes.txt");
        let extensionless_png = dir.path().join("photo_no_ext");
        let misnamed_gif = dir.path().join("image.bin");
        let regular_jxl = dir.path().join("known.jxl");

        std::fs::write(&plain_txt, b"plain text file, not an image").unwrap();
        std::fs::write(
            &extensionless_png,
            [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        )
        .unwrap();
        std::fs::write(&misnamed_gif, b"GIF89a\x01\x00\x01\x00").unwrap();
        std::fs::write(&regular_jxl, []).unwrap();

        // Drag-and-drop / open-document skips plain text and accepts magic-detected images.
        assert_eq!(
            first_image_path(&[plain_txt.clone(), extensionless_png.clone()]),
            Some(extensionless_png.clone())
        );
        assert_eq!(
            first_image_path(&[plain_txt.clone(), misnamed_gif.clone()]),
            Some(misnamed_gif.clone())
        );
        assert_eq!(first_image_path(std::slice::from_ref(&plain_txt)), None);

        // File picker classification accepts magic-detected images and rejects plain text.
        assert!(matches!(
            classify_picked_file(Some(extensionless_png.clone())),
            FilePickerResult::Selected(path) if path == extensionless_png
        ));
        assert!(matches!(
            classify_picked_file(Some(misnamed_gif.clone())),
            FilePickerResult::Selected(path) if path == misnamed_gif
        ));
        assert!(matches!(
            classify_picked_file(Some(plain_txt.clone())),
            FilePickerResult::Unsupported(path) if path == plain_txt
        ));

        // Folder navigation retains extension-only filtering.
        let neighbors = neighboring_image_paths(&regular_jxl).unwrap();
        assert_eq!(neighbors.previous, None);
        assert_eq!(neighbors.next, None);
    }

    #[test]
    fn folder_navigation_chooses_neighbors_without_wrapping() {
        let paths = ["a.jxl", "b.jxl", "c.jxl"].map(PathBuf::from);
        assert_eq!(
            choose_adjacent_path(&paths, Path::new("b.jxl"), FolderDirection::Previous),
            Some(PathBuf::from("a.jxl"))
        );
        assert_eq!(
            choose_adjacent_path(&paths, Path::new("b.jxl"), FolderDirection::Next),
            Some(PathBuf::from("c.jxl"))
        );
        assert_eq!(
            choose_adjacent_path(&paths, Path::new("a.jxl"), FolderDirection::Previous),
            None
        );
        assert_eq!(
            choose_adjacent_path(&paths, Path::new("c.jxl"), FolderDirection::Next),
            None
        );
    }
}
