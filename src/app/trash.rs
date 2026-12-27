//! Moves deleted images to the system's trash without blocking the UI.

use std::collections::HashSet;
use std::io;
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(super) type TrashResult = Result<(), ::trash::Error>;
type MoveToTrash = dyn Fn(&Path) -> TrashResult + Send + Sync;

pub(super) struct Trash {
    move_to_trash: Arc<MoveToTrash>,
    /// The files that are being moved right now.
    in_flight: HashSet<PathBuf>,
}

impl Trash {
    pub(super) fn system() -> Self {
        Self::new(move_to_system_trash)
    }

    /// Tests pass their own `move_to_trash`, so that none of them ever reaches
    /// the real trash.
    pub(super) fn new(
        move_to_trash: impl Fn(&Path) -> TrashResult + Send + Sync + 'static,
    ) -> Self {
        Self {
            move_to_trash: Arc::new(move_to_trash),
            in_flight: HashSet::new(),
        }
    }

    /// Moves `path` to the trash on a thread of its own, which can take long on
    /// a slow disk, and hands the result to `deliver` there. Does nothing while
    /// `path` is being moved already.
    pub(super) fn start(
        &mut self,
        path: PathBuf,
        deliver: impl FnOnce(PathBuf, TrashResult) + Send + 'static,
    ) -> io::Result<()> {
        if self.in_flight.contains(&path) {
            return Ok(());
        }
        let move_to_trash = Arc::clone(&self.move_to_trash);
        let file = path.clone();
        std::thread::Builder::new()
            .name("candela-trash".to_owned())
            .spawn(move || {
                // Without a result, the file could never be deleted again. The
                // panic hook logs it.
                let result = panic::catch_unwind(AssertUnwindSafe(|| move_to_trash(&file)))
                    .unwrap_or_else(|_| Err(::trash::into_unknown("the trash crashed")));
                deliver(file, result);
            })?;
        self.in_flight.insert(path);
        Ok(())
    }

    /// Must follow every result, so that a file that could not be moved can be
    /// deleted again.
    pub(super) fn finish(&mut self, path: &Path) {
        self.in_flight.remove(path);
    }

    pub(super) fn is_moving(&self, path: &Path) -> bool {
        self.in_flight.contains(path)
    }

    pub(super) fn is_busy(&self) -> bool {
        !self.in_flight.is_empty()
    }
}

/// INVARIANT: this never deletes for good. Where a file cannot be moved to the
/// trash, such as on a network share under Windows, `trash` 5.4.2 fails.
fn move_to_system_trash(path: &Path) -> TrashResult {
    #[cfg_attr(not(target_os = "macos"), expect(unused_mut))]
    let mut context = ::trash::TrashContext::new();
    #[cfg(target_os = "macos")]
    {
        use ::trash::macos::{DeleteMethod, TrashContextExtMacos};
        // The default asks Finder, which needs a permission from the user.
        context.set_delete_method(DeleteMethod::NsFileManager);
    }
    context.delete(path)
}

/// A short reason for a toast, if there is a clear one. The log keeps the full
/// error.
pub(super) fn failure_reason(error: &::trash::Error) -> Option<&'static str> {
    match error {
        #[cfg(target_os = "linux")]
        ::trash::Error::FileSystem { source, .. } => match source.kind() {
            io::ErrorKind::NotFound => Some("not found"),
            io::ErrorKind::PermissionDenied => Some("permission denied"),
            io::ErrorKind::ReadOnlyFilesystem => Some("the disk is read-only"),
            io::ErrorKind::StorageFull => Some("the disk is full"),
            _ => None,
        },
        ::trash::Error::CanonicalizePath { .. } => Some("not found"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    /// Without the crate's "jiff" feature, no date is recorded. Runs itself once
    /// more with a trash of its own, because the environment is the same for all
    /// tests of a process and the real trash must stay out of this.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_trash_records_the_local_time_of_the_deletion() {
        use std::process::Command;

        use crate::test_utils::TestTempDir;

        const FILE: &str = "CANDELA_TEST_TRASH_FILE";
        // No real place is at this offset, so UTC and the system's time differ.
        const TIME_ZONE: &str = "XXX-3:17";
        if let Some(file) = std::env::var_os(FILE) {
            let file = PathBuf::from(file);
            // Beside the file, so on the same disk, which makes it the trash.
            let data_home = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from);
            assert_eq!(data_home.as_deref(), file.parent());
            move_to_system_trash(&file).unwrap();
            return;
        }

        let folder = TestTempDir::new("candela-trash");
        let file = folder.path().join("a.png");
        std::fs::write(&file, []).unwrap();
        let local_time = || {
            let output = Command::new("date")
                .arg("+%Y-%m-%dT%H:%M:%S")
                .env("TZ", TIME_ZONE)
                .output()
                .unwrap();
            String::from_utf8(output.stdout).unwrap().trim().to_owned()
        };
        let before = local_time();
        let (_, module) = module_path!().split_once("::").unwrap();
        let test = format!("{module}::the_trash_records_the_local_time_of_the_deletion");
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &test])
            .env(FILE, &file)
            .env("HOME", folder.path())
            .env("XDG_DATA_HOME", folder.path())
            .env("TZ", TIME_ZONE)
            .output()
            .unwrap();
        let after = local_time();
        let report = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success(), "{report}");
        assert!(report.contains("1 passed"), "{report}");

        assert!(!file.exists());
        let info = folder.path().join("Trash/info/a.png.trashinfo");
        let info = std::fs::read_to_string(info).unwrap();
        let date = info
            .lines()
            .find_map(|line| line.strip_prefix("DeletionDate="))
            .unwrap_or_else(|| panic!("no date in {info}"));
        // Times of this form sort like text.
        let form = date.replace(|character: char| character.is_ascii_digit(), "0");
        assert_eq!(form, "0000-00-00T00:00:00");
        assert!(
            *before <= *date && *date <= *after,
            "{before} {date} {after}"
        );
    }

    #[test]
    fn a_file_is_moved_once_at_a_time_and_a_crash_is_a_failure() {
        let (release, released) = mpsc::channel();
        let released = std::sync::Mutex::new(released);
        let mut trash = Trash::new(move |path| {
            let moved: bool = released.lock().unwrap().recv().unwrap();
            assert!(moved, "a bug while moving {}", path.display());
            Ok(())
        });
        let (sender, results) = mpsc::channel();
        let start = |trash: &mut Trash| {
            let sender = sender.clone();
            trash
                .start(PathBuf::from("a.png"), move |path, result| {
                    sender.send((path, result.is_ok())).unwrap();
                })
                .unwrap();
        };
        for moved in [false, true] {
            start(&mut trash);
            // Already on its way.
            start(&mut trash);
            assert!(trash.is_busy());
            release.send(moved).unwrap();
            let (path, succeeded) = results.recv_timeout(Duration::from_secs(10)).unwrap();
            assert_eq!((path.as_path(), succeeded), (Path::new("a.png"), moved));
            assert!(results.try_recv().is_err());
            trash.finish(&path);
            assert!(!trash.is_busy());
        }
    }
}
