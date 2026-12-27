//! Folder navigation: the images in the folder of the shown image, their
//! order, and the ones before and after it.

use std::collections::HashSet;
use std::ffi::OsString;
use std::fs::DirEntry;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FolderTarget {
    Adjacent(FolderDirection),
    First,
    Last,
    /// Replace a deleted image with its next neighbor, or the previous one at the end.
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

/// The images that navigation, preloading and the strip go through.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) enum FolderScope {
    /// All images in the folder of the current one, by name.
    #[default]
    Folder,
    /// Two or more files of one folder, in the order in which they were passed.
    ///
    /// INVARIANT: a deleted file stays in here, so that its neighbors are still
    /// found, and each lookup leaves out what is gone
    /// (`a_selection_continues_from_a_deleted_image`).
    Selection(Arc<[PathBuf]>),
}

impl FolderScope {
    /// A selection of `images`, or the whole folder if they are in different ones
    /// or are all the same file. Resolves links to folders, so it reads the disk.
    pub(super) fn of_images(images: &[PathBuf]) -> Self {
        let Some(folder) = images.first().and_then(|path| path.parent()) else {
            return Self::Folder;
        };
        // Only looked at if the names of the folders differ, as in `a.jxl b/../c.jxl`.
        let mut real_folder = None;
        let mut names = HashSet::new();
        let mut files = Vec::new();
        for image in images {
            let (Some(parent), Some(name)) = (image.parent(), image.file_name()) else {
                return Self::Folder;
            };
            if parent != folder {
                let real_folder = real_folder.get_or_insert_with(|| folder.canonicalize().ok());
                if real_folder.is_none() || parent.canonicalize().ok() != *real_folder {
                    return Self::Folder;
                }
            }
            if names.insert(name) {
                files.push(folder.join(name));
            }
        }
        if files.len() < 2 {
            return Self::Folder;
        }
        Self::Selection(files.into())
    }

    /// For messages.
    pub(super) const fn as_str(&self) -> &'static str {
        match self {
            Self::Folder => "folder",
            Self::Selection(_) => "selection",
        }
    }

    /// The images that navigation visits, in order.
    fn images(&self, current: &Path) -> Result<Vec<PathBuf>, FolderReadError> {
        match self {
            Self::Folder => visible_images(current),
            Self::Selection(files) => {
                let files = files.iter().filter(|path| path.is_file());
                Ok(files.cloned().collect())
            }
        }
    }

    /// Finds the image just before or after `current` in `paths`, which are those
    /// of [`Self::images`]. `current` may be missing from them.
    fn adjacent_index(
        &self,
        paths: &[PathBuf],
        current: &Path,
        direction: FolderDirection,
    ) -> Option<usize> {
        let Self::Selection(files) = self else {
            return adjacent_index(paths, current, direction);
        };
        let place = files.iter().position(|path| path == current)?;
        let before: HashSet<&PathBuf> = files[..place].iter().collect();
        match direction {
            FolderDirection::Previous => paths.iter().rposition(|path| before.contains(path)),
            FolderDirection::Next => paths
                .iter()
                .position(|path| path != current && !before.contains(path)),
        }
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

/// The thumbnail strip and toolbar share the folder's navigation order.
#[derive(Debug, Eq, PartialEq)]
pub(super) struct FolderListing {
    pub(super) files: Vec<ImageFile>,
    /// Starts at 0.
    pub(super) current_index: Option<usize>,
}

impl FolderListing {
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

pub(super) fn find_image(
    current: &Path,
    target: FolderTarget,
    scope: &FolderScope,
) -> Result<Option<FolderPosition>, FolderReadError> {
    let paths = scope.images(current)?;
    let adjacent = |direction| scope.adjacent_index(&paths, current, direction);
    let index = match target {
        FolderTarget::Adjacent(direction) => adjacent(direction),
        FolderTarget::First => (!paths.is_empty()).then_some(0),
        FolderTarget::Last => paths.len().checked_sub(1),
        FolderTarget::Successor => {
            adjacent(FolderDirection::Next).or_else(|| adjacent(FolderDirection::Previous))
        }
    };
    Ok(index.map(|index| FolderPosition::new(&paths, index)))
}

/// The images before and after `current`.
pub(super) fn neighbors(
    current: &Path,
    scope: &FolderScope,
) -> Result<NeighborPaths, FolderReadError> {
    let paths = scope.images(current)?;
    let neighbor = |direction| {
        let index = scope.adjacent_index(&paths, current, direction)?;
        Some(paths[index].clone())
    };
    Ok(NeighborPaths {
        previous: neighbor(FolderDirection::Previous),
        next: neighbor(FolderDirection::Next),
    })
}

pub(super) fn listing(
    current: &Path,
    scope: &FolderScope,
) -> Result<FolderListing, FolderReadError> {
    let is_current = |path: &Path| path.file_name() == current.file_name();
    let files = match scope {
        FolderScope::Folder => {
            // Hidden images are left out, except the one that is shown.
            let mut files = image_candidates(current, |path| is_current(path) || !is_hidden(path))?
                .filter_map(|(_, path)| ImageFile::inspect(path))
                .collect::<Vec<_>>();
            files.sort_by_cached_key(|file| sort_key(&file.path));
            files
        }
        FolderScope::Selection(files) => {
            let files = files.iter().cloned();
            files.filter_map(ImageFile::inspect).collect()
        }
    };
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

/// Matching names can still refer to folders or broken links.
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
            find_image(&self.path(name), direction.into(), &FolderScope::Folder).unwrap()
        }

        fn position(&self, name: &str) -> Option<FolderPosition> {
            self.listing(name).position()
        }

        fn listing(&self, name: &str) -> FolderListing {
            listing(&self.path(name), &FolderScope::Folder).unwrap()
        }

        fn neighbors(&self, name: &str) -> NeighborPaths {
            neighbors(&self.path(name), &FolderScope::Folder).unwrap()
        }

        fn paths(&self, names: &[&str]) -> Vec<PathBuf> {
            names.iter().map(|name| self.path(name)).collect()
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

        let prefetched = folder.neighbors("b.jxl");
        assert_eq!(prefetched.previous, Some(folder.path("a.jxl")));
        assert_eq!(prefetched.next, Some(folder.path("c.jxl")));
    }

    #[test]
    fn jumps_find_the_ends_of_the_folder_from_any_image() {
        let folder = TestFolder::new(&["._sidecar.jxl", "a.jxl", "b.jxl", "c.jxl"]);
        let find =
            |name, target| find_image(&folder.path(name), target, &FolderScope::Folder).unwrap();
        // The last two are a hidden image and one that was deleted.
        for name in ["a.jxl", "b.jxl", "c.jxl", "._sidecar.jxl", "missing.jxl"] {
            let first = Some(folder.place("a.jxl", 1, 3));
            assert_eq!(find(name, FolderTarget::First), first, "{name}");
            let last = Some(folder.place("c.jxl", 3, 3));
            assert_eq!(find(name, FolderTarget::Last), last, "{name}");
        }
        let empty = TestFolder::new(&["notes.txt"]);
        for target in [FolderTarget::First, FolderTarget::Last] {
            let found = find_image(&empty.path("a.jxl"), target, &FolderScope::Folder);
            assert_eq!(found.unwrap(), None);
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
            let (path, target) = (folder.path(name), FolderTarget::Successor);
            find_image(&path, target, &FolderScope::Folder).unwrap()
        };
        assert_eq!(delete("b.jxl"), Some(folder.place("c.jxl", 2, 2)));
        assert_eq!(delete("c.jxl"), Some(folder.place("a.jxl", 1, 1)));
        assert_eq!(delete("a.jxl"), None);
    }

    #[test]
    fn removing_a_file_from_the_listing_keeps_the_current_one() {
        let folder = TestFolder::new(&["a.jxl", "b.jxl", "c.jxl"]);
        for (removed, current) in [("a.jxl", Some(0)), ("b.jxl", None), ("c.jxl", Some(1))] {
            let mut listing = folder.listing("b.jxl");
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
        assert_eq!(folder.neighbors("a.jxl").previous, None);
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
        let before = folder.listing("a.jxl");
        assert_eq!(folder.listing("a.jxl"), before);
        let key = ImageKey::from_path(&path).unwrap();
        assert_eq!(ImageFile::from_key(&path, &key), before.files[0]);
        // The length differs, so the test does not depend on the clock.
        std::fs::write(&path, [1]).unwrap();
        assert_ne!(folder.listing("a.jxl"), before);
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
        let listing = folder.listing("a.jxl");
        let listed: Vec<_> = listing.files.into_iter().map(|file| file.path).collect();
        assert_eq!(listed, [folder.path("a.jxl"), folder.path("e.jxl")]);
        assert_eq!(visible_images(&folder.path("a.jxl")).unwrap(), listed);
        assert_eq!(
            folder.adjacent("a.jxl", Next),
            Some(folder.place("e.jxl", 2, 2))
        );
    }

    #[test]
    fn a_selection_visits_only_its_files_in_their_order() {
        // `.d.jxl` is hidden, but it was passed.
        let folder = TestFolder::new(&["a.jxl", "b.jxl", "c.jxl", ".d.jxl", "e.jxl"]);
        let files = folder.paths(&["c.jxl", "a.jxl", ".d.jxl"]);
        let scope = FolderScope::of_images(&files);
        let find = |name, target| find_image(&folder.path(name), target, &scope).unwrap();
        for (index, name) in ["c.jxl", "a.jxl", ".d.jxl"].into_iter().enumerate() {
            let place = |index: usize| {
                Some(FolderPosition {
                    path: files.get(index)?.clone(),
                    index: index + 1,
                    count: 3,
                })
            };
            let previous = index.checked_sub(1).and_then(place);
            assert_eq!(find(name, Previous.into()), previous, "{name}");
            assert_eq!(find(name, Next.into()), place(index + 1), "{name}");
            assert_eq!(find(name, FolderTarget::First), place(0), "{name}");
            assert_eq!(find(name, FolderTarget::Last), place(2), "{name}");

            let neighbors = neighbors(&files[index], &scope).unwrap();
            assert_eq!(neighbors.previous, previous.map(|place| place.path));
            assert_eq!(neighbors.next, files.get(index + 1).cloned());

            let listing = listing(&files[index], &scope).unwrap();
            assert_eq!(listing.current_index, Some(index));
            let listed: Vec<_> = listing.files.into_iter().map(|file| file.path).collect();
            assert_eq!(listed, files);
        }
        // Another file of the folder has no place in the selection.
        assert_eq!(find("b.jxl", Next.into()), None);
    }

    #[test]
    fn a_selection_continues_from_a_deleted_image() {
        let folder = TestFolder::new(&["a.jxl", "b.jxl", "c.jxl", "d.jxl"]);
        let scope = FolderScope::of_images(&folder.paths(&["d.jxl", "b.jxl", "a.jxl"]));
        let delete = |name| {
            std::fs::remove_file(folder.path(name)).unwrap();
            find_image(&folder.path(name), FolderTarget::Successor, &scope).unwrap()
        };
        assert_eq!(delete("b.jxl"), Some(folder.place("a.jxl", 2, 2)));
        let previous = find_image(&folder.path("b.jxl"), Previous.into(), &scope).unwrap();
        assert_eq!(previous, Some(folder.place("d.jxl", 1, 2)));
        let listing = listing(&folder.path("d.jxl"), &scope).unwrap();
        assert_eq!(listing.files.len(), 2);

        // `c.jxl` was not selected, so nothing is left after these.
        assert_eq!(delete("a.jxl"), Some(folder.place("d.jxl", 1, 1)));
        assert_eq!(delete("d.jxl"), None);
    }

    #[test]
    fn a_selection_needs_two_images_of_one_folder() {
        let folder = TestFolder::new(&["a.jxl", "b.jxl"]);
        std::fs::create_dir(folder.path("other")).unwrap();
        let of_images = |names: &[&str]| FolderScope::of_images(&folder.paths(names));
        let selection = |names: &[&str]| FolderScope::Selection(folder.paths(names).into());

        for names in [
            &[][..],
            &["a.jxl"],
            &["a.jxl", "a.jxl"],
            &["a.jxl", "other/../a.jxl"],
            &["a.jxl", "other/c.jxl"],
            &["a.jxl", "b.jxl", "other/c.jxl"],
            &["a.jxl", "missing/c.jxl"],
        ] {
            assert_eq!(of_images(names), FolderScope::Folder, "{names:?}");
        }
        let both = selection(&["b.jxl", "a.jxl"]);
        assert_eq!(of_images(&["b.jxl", "a.jxl", "b.jxl"]), both);
        // One folder under two names. The first one counts.
        assert_eq!(of_images(&["b.jxl", "other/../a.jxl", "b.jxl"]), both);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_in_a_selection_is_an_image_of_its_own() {
        let folder = TestFolder::new(&["a.jxl"]);
        std::os::unix::fs::symlink(folder.path("a.jxl"), folder.path("b.jxl")).unwrap();
        let files = folder.paths(&["a.jxl", "b.jxl"]);
        let listed = |scope| {
            let listing = listing(&files[0], &scope).unwrap();
            let paths = listing.files.into_iter().map(|file| file.path);
            paths.collect::<Vec<_>>()
        };
        assert_eq!(listed(FolderScope::of_images(&files)), files);
        assert_eq!(listed(FolderScope::Folder), files);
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
