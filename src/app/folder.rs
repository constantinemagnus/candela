//! Folder navigation: the images in the folder of the shown image, their
//! order, and the ones before and after it.

use std::ffi::OsString;
use std::fs::DirEntry;
use std::io;
use std::path::{Path, PathBuf};

use super::files::{ImageFile, io_failure_reason, is_supported_image};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FolderDirection {
    Previous,
    Next,
}

impl FolderDirection {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Previous => "previous",
            Self::Next => "next",
        }
    }
}

/// The image that folder navigation looks for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FolderTarget {
    Adjacent(FolderDirection),
    First,
    Last,
    /// The next image, or the previous one after the last. It replaces an
    /// image that was deleted.
    Successor,
}

impl FolderTarget {
    /// The way to the image, which its opening and preloading follow.
    pub(super) const fn direction(self) -> FolderDirection {
        match self {
            Self::Adjacent(direction) => direction,
            Self::First => FolderDirection::Previous,
            Self::Last | Self::Successor => FolderDirection::Next,
        }
    }

    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Adjacent(direction) => direction.as_str(),
            Self::First => "first",
            Self::Last => "last",
            Self::Successor => "next",
        }
    }
}

impl From<FolderDirection> for FolderTarget {
    fn from(direction: FolderDirection) -> Self {
        Self::Adjacent(direction)
    }
}

/// The place of an image in its folder, such as 3 of 12.
#[derive(Debug, Eq, PartialEq)]
pub(super) struct FolderPosition {
    pub(super) path: PathBuf,
    /// Starts at 1.
    pub(super) index: usize,
    pub(super) count: usize,
}

impl FolderPosition {
    /// `index` is the place in `paths` and starts at 0.
    fn new(paths: &[PathBuf], index: usize) -> Self {
        Self {
            path: paths[index].clone(),
            index: index + 1,
            count: paths.len(),
        }
    }
}

/// The images in the folder of the shown image, in navigation's order. The
/// thumbnail strip shows them, and the toolbar shows the image's place.
#[derive(Debug, Eq, PartialEq)]
pub(super) struct FolderListing {
    pub(super) files: Vec<ImageFile>,
    /// Starts at 0.
    pub(super) current_index: Option<usize>,
}

impl FolderListing {
    /// The place of the image that the folder was listed for.
    pub(super) fn position(&self) -> Option<FolderPosition> {
        let index = self.current_index?;
        Some(FolderPosition {
            path: self.files.get(index)?.path.clone(),
            index: index + 1,
            count: self.files.len(),
        })
    }

    /// Takes out a deleted file. Returns the place it had.
    pub(super) fn remove(&mut self, path: &Path) -> Option<usize> {
        let removed = self.files.iter().position(|file| file.path == path)?;
        self.files.remove(removed);
        self.current_index = match self.current_index {
            Some(current) if current == removed => None,
            Some(current) if current > removed => Some(current - 1),
            unchanged => unchanged,
        };
        Some(removed)
    }
}

#[derive(Debug)]
pub(super) struct NeighborPaths {
    pub(super) previous: Option<PathBuf>,
    pub(super) next: Option<PathBuf>,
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

/// The `target` image in the folder of `current`, with its place there.
pub(super) fn find_image(
    current: &Path,
    target: FolderTarget,
) -> Result<Option<FolderPosition>, FolderReadError> {
    let paths = visible_images(current)?;
    let index = match target {
        FolderTarget::Adjacent(direction) => adjacent_index(&paths, current, direction),
        FolderTarget::First => (!paths.is_empty()).then_some(0),
        FolderTarget::Last => paths.len().checked_sub(1),
        FolderTarget::Successor => adjacent_index(&paths, current, FolderDirection::Next)
            .or_else(|| adjacent_index(&paths, current, FolderDirection::Previous)),
    };
    Ok(index.map(|index| FolderPosition::new(&paths, index)))
}

/// The images before and after `current`.
pub(super) fn neighbors(current: &Path) -> Result<NeighborPaths, FolderReadError> {
    let paths = visible_images(current)?;
    let neighbor =
        |direction| adjacent_index(&paths, current, direction).map(|index| paths[index].clone());
    Ok(NeighborPaths {
        previous: neighbor(FolderDirection::Previous),
        next: neighbor(FolderDirection::Next),
    })
}

/// The images in the folder of `current`, and its place among them.
pub(super) fn listing(current: &Path) -> Result<FolderListing, FolderReadError> {
    let is_current = |path: &Path| path.file_name() == current.file_name();
    // Hidden images are left out, except the one that is shown.
    let mut files = image_candidates(current, |path| is_current(path) || !is_hidden(path))?
        .filter_map(|(_, path)| ImageFile::inspect(path))
        .collect::<Vec<_>>();
    files.sort_by_cached_key(|file| sort_key(&file.path));
    let current_index = files.iter().position(|file| is_current(&file.path));
    Ok(FolderListing {
        files,
        current_index,
    })
}

/// The images that navigation visits in the folder of `current`, in order.
/// Reading every file's metadata would take most of the scan, so only links
/// are inspected.
fn visible_images(current: &Path) -> Result<Vec<PathBuf>, FolderReadError> {
    let mut paths = image_candidates(current, |path| !is_hidden(path))?
        .filter(|(entry, path)| match entry.file_type() {
            Ok(file_type) if !file_type.is_symlink() => file_type.is_file(),
            _ => path.is_file(),
        })
        .map(|(_, path)| path)
        .collect::<Vec<_>>();
    paths.sort_by_cached_key(|path| sort_key(path));
    Ok(paths)
}

/// Everything in the folder of `current` that is named like an image and that
/// `is_listed` accepts. It may still be a folder or a broken link.
fn image_candidates(
    current: &Path,
    is_listed: impl Fn(&Path) -> bool,
) -> Result<impl Iterator<Item = (DirEntry, PathBuf)>, FolderReadError> {
    let folder = current.parent().unwrap_or_else(|| Path::new("."));
    let entries =
        std::fs::read_dir(folder).map_err(|source| FolderReadError::new(folder, source))?;
    // Skip entries that cannot be read, such as a file deleted during the
    // scan. The other images are still listed.
    Ok(entries
        .filter_map(Result::ok)
        .map(|entry| {
            let path = entry.path();
            (entry, path)
        })
        .filter(move |(_, path)| is_supported_image(path) && is_listed(path)))
}

/// Images are sorted by name, ignoring case. If two names differ only in
/// case, the exact names decide, so the order is always the same.
fn sort_key(path: &Path) -> (String, OsString) {
    let name = path.file_name().unwrap_or_default();
    (name.to_string_lossy().to_lowercase(), name.to_owned())
}

/// Finds the image whose name comes just before or after `current`. `current`
/// may be missing from `paths`, for example if it is hidden or was deleted.
fn adjacent_index(paths: &[PathBuf], current: &Path, direction: FolderDirection) -> Option<usize> {
    let current = sort_key(current);
    match direction {
        FolderDirection::Previous => paths.iter().rposition(|path| sort_key(path) < current),
        FolderDirection::Next => paths.iter().position(|path| sort_key(path) > current),
    }
}

fn is_hidden(path: &Path) -> bool {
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

#[cfg(test)]
mod tests {
    use xl_view::decode::{ImageKey, SUPPORTED_EXTENSIONS};

    use super::FolderDirection::{Next, Previous};
    use super::*;
    use crate::test_utils::TestTempDir;

    /// A folder of empty files.
    struct TestFolder(TestTempDir);

    impl TestFolder {
        fn new(names: &[impl AsRef<Path>]) -> Self {
            let directory = TestTempDir::new("xl-view-folder");
            for name in names {
                std::fs::write(directory.path().join(name), []).unwrap();
            }
            Self(directory)
        }

        fn path(&self, name: &str) -> PathBuf {
            self.0.path().join(name)
        }

        /// The expected result for `name`.
        fn place(&self, name: &str, index: usize, count: usize) -> FolderPosition {
            FolderPosition {
                path: self.path(name),
                index,
                count,
            }
        }

        fn adjacent(&self, name: &str, direction: FolderDirection) -> Option<FolderPosition> {
            find_image(&self.path(name), direction.into()).unwrap()
        }

        fn position(&self, name: &str) -> Option<FolderPosition> {
            listing(&self.path(name)).unwrap().position()
        }
    }

    #[test]
    fn navigation_finds_both_neighbors_and_stops_at_the_folder_ends() {
        let folder = TestFolder::new(&["a.jxl", "b.jxl", "c.jxl"]);
        assert_eq!(
            folder.adjacent("b.jxl", Previous),
            Some(folder.place("a.jxl", 1, 3))
        );
        assert_eq!(
            folder.adjacent("b.jxl", Next),
            Some(folder.place("c.jxl", 3, 3))
        );
        assert_eq!(folder.adjacent("a.jxl", Previous), None);
        assert_eq!(folder.adjacent("c.jxl", Next), None);

        let prefetched = neighbors(&folder.path("b.jxl")).unwrap();
        assert_eq!(prefetched.previous, Some(folder.path("a.jxl")));
        assert_eq!(prefetched.next, Some(folder.path("c.jxl")));
    }

    #[test]
    fn jumps_find_the_ends_of_the_folder_from_any_image() {
        let folder = TestFolder::new(&["._sidecar.jxl", "a.jxl", "b.jxl", "c.jxl"]);
        let find = |name, target| find_image(&folder.path(name), target).unwrap();
        // The last two are a hidden image and one that was deleted.
        for name in ["a.jxl", "b.jxl", "c.jxl", "._sidecar.jxl", "missing.jxl"] {
            let first = Some(folder.place("a.jxl", 1, 3));
            assert_eq!(find(name, FolderTarget::First), first, "{name}");
            let last = Some(folder.place("c.jxl", 3, 3));
            assert_eq!(find(name, FolderTarget::Last), last, "{name}");
        }
        let empty = TestFolder::new(&["notes.txt"]);
        for target in [FolderTarget::First, FolderTarget::Last] {
            assert_eq!(find_image(&empty.path("a.jxl"), target).unwrap(), None);
        }
    }

    #[test]
    fn navigation_continues_from_a_deleted_image() {
        // The capital B checks that case is ignored.
        let folder = TestFolder::new(&["a.jxl", "b.jxl", "B2.jxl", "c.jxl"]);
        std::fs::remove_file(folder.path("B2.jxl")).unwrap();
        assert_eq!(
            folder.adjacent("B2.jxl", Previous),
            Some(folder.place("b.jxl", 2, 3))
        );
        assert_eq!(
            folder.adjacent("B2.jxl", Next),
            Some(folder.place("c.jxl", 3, 3))
        );
    }

    #[test]
    fn the_successor_of_a_deleted_image_is_the_next_or_else_the_previous() {
        let folder = TestFolder::new(&["a.jxl", "b.jxl", "c.jxl"]);
        let delete = |name| {
            std::fs::remove_file(folder.path(name)).unwrap();
            find_image(&folder.path(name), FolderTarget::Successor).unwrap()
        };
        assert_eq!(delete("b.jxl"), Some(folder.place("c.jxl", 2, 2)));
        assert_eq!(delete("c.jxl"), Some(folder.place("a.jxl", 1, 1)));
        assert_eq!(delete("a.jxl"), None);
    }

    #[test]
    fn removing_a_file_from_the_listing_keeps_the_current_one() {
        let folder = TestFolder::new(&["a.jxl", "b.jxl", "c.jxl"]);
        for (removed, current) in [("a.jxl", Some(0)), ("b.jxl", None), ("c.jxl", Some(1))] {
            let mut listing = listing(&folder.path("b.jxl")).unwrap();
            assert!(listing.remove(&folder.path(removed)).is_some());
            assert_eq!(listing.files.len(), 2);
            assert_eq!(listing.current_index, current, "{removed}");
            assert_eq!(listing.remove(&folder.path(removed)), None);
        }
    }

    #[test]
    fn navigation_skips_hidden_images() {
        let folder = TestFolder::new(&["._sidecar.jxl", "a.jxl", "b.jxl"]);
        assert_eq!(folder.adjacent("a.jxl", Previous), None);
        assert_eq!(
            folder.adjacent("a.jxl", Next),
            Some(folder.place("b.jxl", 2, 2))
        );
        assert_eq!(neighbors(&folder.path("a.jxl")).unwrap().previous, None);
    }

    #[test]
    fn navigation_continues_from_a_hidden_image() {
        let folder = TestFolder::new(&["._sidecar.jxl", "a.jxl", "b.jxl"]);
        assert_eq!(folder.adjacent("._sidecar.jxl", Previous), None);
        assert_eq!(
            folder.adjacent("._sidecar.jxl", Next),
            Some(folder.place("a.jxl", 1, 2))
        );
    }

    #[test]
    fn navigation_visits_every_supported_format_and_no_other_files() {
        // Numbered, so each step goes from one format to the next.
        let mut names: Vec<_> = SUPPORTED_EXTENSIONS
            .iter()
            .enumerate()
            .map(|(index, extension)| format!("{index:02}.{extension}"))
            .collect();
        let count = names.len();
        names.push("notes.txt".to_owned());
        let folder = TestFolder::new(&names);
        for index in 1..count {
            assert_eq!(
                folder.adjacent(&names[index - 1], Next),
                Some(folder.place(&names[index], index + 1, count))
            );
        }
        assert_eq!(folder.adjacent(&names[count - 1], Next), None);
    }

    #[test]
    fn position_counts_visible_images() {
        let folder = TestFolder::new(&["._sidecar.jxl", "a.jxl", "b.jxl"]);
        assert_eq!(folder.position("a.jxl"), Some(folder.place("a.jxl", 1, 2)));
        assert_eq!(folder.position("b.jxl"), Some(folder.place("b.jxl", 2, 2)));
        assert_eq!(folder.position("missing.jxl"), None);
    }

    #[test]
    fn position_includes_a_hidden_image_while_it_is_shown() {
        let folder = TestFolder::new(&["._sidecar.jxl", "a.jxl", "b.jxl"]);
        assert_eq!(
            folder.position("._sidecar.jxl"),
            Some(folder.place("._sidecar.jxl", 1, 3))
        );
    }

    #[test]
    fn a_listing_tells_when_a_file_was_overwritten() {
        let folder = TestFolder::new(&["a.jxl"]);
        let path = folder.path("a.jxl");
        let before = listing(&path).unwrap();
        assert_eq!(listing(&path).unwrap(), before);
        let key = ImageKey::from_path(&path).unwrap();
        assert_eq!(ImageFile::from_key(&path, &key), before.files[0]);
        // The length differs, so the test does not depend on the clock.
        std::fs::write(&path, [1]).unwrap();
        assert_ne!(listing(&path).unwrap(), before);
    }

    #[cfg(unix)]
    #[test]
    fn navigation_follows_links_to_images_and_skips_folders_and_broken_links() {
        use std::os::unix::fs::symlink;

        let folder = TestFolder::new(&["a.jxl"]);
        std::fs::create_dir(folder.path("b.jxl")).unwrap();
        symlink("missing.jxl", folder.path("c.jxl")).unwrap();
        symlink("b.jxl", folder.path("d.jxl")).unwrap();
        symlink("a.jxl", folder.path("e.jxl")).unwrap();

        // Both scans agree, although only the listing reads every file's
        // metadata.
        let listing = listing(&folder.path("a.jxl")).unwrap();
        let listed: Vec<_> = listing.files.into_iter().map(|file| file.path).collect();
        assert_eq!(listed, [folder.path("a.jxl"), folder.path("e.jxl")]);
        assert_eq!(visible_images(&folder.path("a.jxl")).unwrap(), listed);
        assert_eq!(
            folder.adjacent("a.jxl", Next),
            Some(folder.place("e.jxl", 2, 2))
        );
    }

    #[test]
    fn dot_prefixed_names_are_hidden_on_every_platform() {
        assert!(is_hidden(Path::new(".image.jxl")));
        assert!(is_hidden(Path::new("folder/._image.jxl")));
        assert!(!is_hidden(Path::new("folder/image.jxl")));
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
        assert!(is_hidden(&path));
    }
}
