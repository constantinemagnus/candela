//! File names, dropped files and the file picker.

use std::ffi::OsStr;
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use rfd::FileDialog;
use winit::data_transfer::TypedData;
use winit::window::Window;
use xl_view::decode::{ImageKey, SUPPORTED_EXTENSIONS, is_supported_image_file};

use super::folder::FolderScope;

pub(super) fn dropped_file_paths(value: &dyn TypedData) -> io::Result<Vec<PathBuf>> {
    // Return transfer errors, so the caller can wait for a drop that is not
    // finished yet.
    let uris = value.try_as_uris()?;
    Ok(uris
        .into_iter()
        .filter_map(|uri| dropped_file_path(&uri))
        .collect())
}

/// Converts a `file:` URI to a path without checking that the file exists.
pub(super) fn dropped_file_path(uri: &str) -> Option<PathBuf> {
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
    pub(super) fn inspect(path: PathBuf) -> Option<Self> {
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

pub(super) fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

pub(super) fn is_supported_image(path: &Path) -> bool {
    let Some(extension) = path.extension().and_then(OsStr::to_str) else {
        return false;
    };
    SUPPORTED_EXTENSIONS
        .iter()
        .any(|supported| extension.eq_ignore_ascii_case(supported))
}

/// Makes a path from the command line absolute. Symbolic links are kept, so
/// the image stays in the folder it was opened from.
///
/// A name without a folder, such as `image.jxl`, would leave navigation and
/// the file picker without a folder to use.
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
        // If this fails, the path stays as it is, and opening it reports the error.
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

    // If this fails, the path stays as it is, and opening it reports the error.
    std::path::absolute(&resolved).unwrap_or(resolved)
}

/// Checks whether an explicitly selected or dropped path is a supported image,
/// accepting both recognized extensions and extensionless/misnamed files whose
/// magic bytes match a supported decoder. Folder navigation keeps extension-only
/// filtering via [`is_supported_image`].
pub(super) fn is_selectable_image_path(path: &Path) -> bool {
    is_supported_image(path) || is_supported_image_file(path)
}

pub(super) fn first_image_path(paths: &[PathBuf]) -> Option<PathBuf> {
    paths
        .iter()
        .find(|path| is_selectable_image_path(path))
        .cloned()
}

/// What to open for two or more paths from the command line: the first image, and
/// all of them to go through if they are in one folder. Without any image, it is
/// the first path that is a file or missing, whose error then tells why. Reads the
/// disk.
pub(super) fn choose_images(paths: Vec<PathBuf>) -> Option<(PathBuf, FolderScope)> {
    // INVARIANT: opening a pipe can block the only decoder, so nothing that is known not
    // to be a regular file is chosen (`arguments_never_open_a_special_file`).
    let is_special = |path: &PathBuf| path.metadata().is_ok_and(|metadata| !metadata.is_file());
    let fallback = paths.iter().find(|path| !is_special(path)).cloned();
    let mut images = paths;
    // Unlike a dropped file, one that was typed may not exist.
    images.retain(|path| path.is_file() && is_selectable_image_path(path));
    let scope = FolderScope::of_images(&images);
    Some((images.into_iter().next().or(fallback)?, scope))
}

#[derive(Debug)]
pub(super) enum FilePickerResult {
    Selected(PathBuf),
    Canceled,
    Unsupported(PathBuf),
}

pub(super) fn select_image_file(
    window: &dyn Window,
    current_folder: Option<PathBuf>,
) -> FilePickerResult {
    let mut dialog = FileDialog::new()
        .set_parent(window)
        .set_title("Open image")
        .add_filter("Images", SUPPORTED_EXTENSIONS)
        .add_filter("All files", &["*"]);
    if let Some(folder) = current_folder {
        dialog = dialog.set_directory(folder);
    }

    classify_picked_file(dialog.pick_file())
}

fn classify_picked_file(picked: Option<PathBuf>) -> FilePickerResult {
    match picked {
        Some(path) if is_selectable_image_path(&path) => FilePickerResult::Selected(path),
        Some(path) => FilePickerResult::Unsupported(path),
        None => FilePickerResult::Canceled,
    }
}

#[cfg(test)]
mod tests {
    use super::super::folder;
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
        // Without `absolute_path`, the parent would be empty and could not be
        // read.
        assert!(std::fs::read_dir(path.parent().unwrap()).is_ok());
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
            PathBuf::from("first.PNG"),
            PathBuf::from("second.jxl"),
        ];
        assert_eq!(first_image_path(&paths), Some(PathBuf::from("first.PNG")));
        assert_eq!(first_image_path(&[PathBuf::from("notes.txt")]), None);
    }

    #[test]
    fn several_arguments_open_the_first_image_and_go_through_one_folder() {
        let dir = TestTempDir::new("candela-arguments");
        std::fs::create_dir(dir.path().join("other")).unwrap();
        let file = |name: &str, bytes: &[u8]| {
            let path = dir.path().join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        };
        let notes = file("notes.txt", b"plain text file, not an image");
        let missing = dir.path().join("missing.jxl");
        let b = file("b.jxl", &[]);
        let unnamed = file("photo_no_ext", b"GIF89a\x01\x00\x01\x00");
        let other = file("other/a.jxl", &[]);
        let choose = |paths: &[&PathBuf]| {
            let paths = paths.iter().map(|&path| path.clone()).collect();
            choose_images(paths).unwrap()
        };

        let images = [b.clone(), unnamed.clone()];
        let selection = FolderScope::Selection(images.into());
        assert_eq!(
            choose(&[&notes, &missing, &b, &unnamed, &b]),
            (b.clone(), selection)
        );
        // Different folders, or a single image.
        let folder = FolderScope::Folder;
        assert_eq!(
            choose(&[&missing, &other, &b, &unnamed]),
            (other, folder.clone())
        );
        assert_eq!(choose(&[&notes, &b]), (b, folder.clone()));
        // Opening it reports the error.
        assert_eq!(choose(&[&missing, &notes]), (missing, folder));
        assert_eq!(choose_images(Vec::new()), None);
    }

    #[cfg(unix)]
    #[test]
    fn arguments_never_open_a_special_file() {
        let dir = TestTempDir::new("candela-special-arguments");
        // Its extension is that of an image.
        let pipe = dir.path().join("pipe.jxl");
        let made = std::process::Command::new("mkfifo").arg(&pipe).status();
        assert!(made.unwrap().success());
        let link = dir.path().join("link.jxl");
        std::os::unix::fs::symlink(&pipe, &link).unwrap();
        let folder = dir.path().to_path_buf();
        let notes = dir.path().join("notes.txt");
        std::fs::write(&notes, b"plain text file, not an image").unwrap();
        let missing = dir.path().join("missing.jxl");

        for special in [&pipe, &link, &folder] {
            assert_eq!(choose_images(vec![special.clone(), special.clone()]), None);
            for other in [&notes, &missing] {
                assert_eq!(
                    choose_images(vec![special.clone(), other.clone()]),
                    Some((other.clone(), FolderScope::Folder))
                );
            }
        }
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
        let neighbors = folder::neighbors(&regular_jxl, &FolderScope::Folder).unwrap();
        assert_eq!(neighbors.previous, None);
        assert_eq!(neighbors.next, None);
    }
}
