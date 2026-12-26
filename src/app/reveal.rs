//! Shows the file of the displayed image in the system's file manager.
//!
//! The commands of every system are plain data that is built everywhere, so
//! that the tests on one system check all of them.

use std::borrow::Cow;
use std::ffi::{OsStr, OsString};
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::clipboard::{BackgroundTask, Canceled, file_uri};
use super::files::io_failure_reason;

/// How long a file manager may take to answer over D-Bus, which may have to
/// start it first.
const REPLY_TIMEOUT: Duration = Duration::from_secs(10);
/// `dbus-send` ends by itself after `REPLY_TIMEOUT`, unless it cannot even reach
/// the bus.
const REPLY_EXIT_LIMIT: Duration = Duration::from_secs(12);
/// How long a command that opens a file manager has to report a failure.
const START_LIMIT: Duration = Duration::from_secs(3);
const EXIT_POLL_INTERVAL: Duration = Duration::from_millis(20);
const REAP_INTERVAL: Duration = Duration::from_secs(1);

pub(super) type RevealResult = Result<(), RevealError>;
type Reveal = dyn Fn(&Path, &Canceled) -> RevealResult + Send + Sync;

#[derive(Debug, thiserror::Error)]
pub(super) enum RevealError {
    #[error("failed to find the file: {0}")]
    File(io::Error),
    #[error("failed to start the file manager: {0}")]
    Launch(io::Error),
}

impl RevealError {
    /// A short reason for a toast, if there is a clear one. The log keeps the
    /// full error.
    pub(super) fn reason(&self) -> Option<&'static str> {
        match self {
            Self::File(error) => Some(io_failure_reason(error)),
            Self::Launch(_) => None,
        }
    }
}

/// INVARIANT: however often the user asks, one reveal runs at a time and only
/// the latest waits. Dropping this waits for none
/// (`one_reveal_runs_at_a_time_and_quitting_waits_for_none`).
pub(super) struct Revealer {
    reveal: Arc<Reveal>,
    task: BackgroundTask,
}

impl Revealer {
    pub(super) fn system() -> Self {
        let launcher = Launcher::new(start_reaper);
        Self::new(move |path, canceled| reveal_path(path, canceled, |launch| launcher.run(launch)))
    }

    /// Tests pass their own `reveal`, so that none of them ever opens a file
    /// manager.
    pub(super) fn new(
        reveal: impl Fn(&Path, &Canceled) -> RevealResult + Send + Sync + 'static,
    ) -> Self {
        Self {
            reveal: Arc::new(reveal),
            task: BackgroundTask::new("candela-reveal"),
        }
    }

    /// Reveals `path` on a thread, which hands the result to `deliver`, or
    /// `None` if it crashed. The result of an earlier reveal is dropped.
    /// [`Self::finish`] must follow every result.
    pub(super) fn start(
        &mut self,
        path: PathBuf,
        deliver: impl FnOnce(u64, PathBuf, Option<RevealResult>) + Send + 'static,
    ) -> io::Result<()> {
        let reveal = Arc::clone(&self.reveal);
        let file = path.clone();
        self.task.start(
            move |canceled| reveal(&file, canceled),
            move |generation, result| deliver(generation, path, result),
        )
    }

    /// Whether a result of `generation` is still wanted.
    pub(super) fn finish(&mut self, generation: u64) -> bool {
        self.task.finish(generation)
    }

    #[cfg(test)]
    pub(super) const fn is_running(&self) -> bool {
        self.task.is_running()
    }
}

/// A command that shows a file. On Windows, its arguments are passed on as they
/// are, without any quoting.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Launch {
    program: &'static str,
    arguments: Vec<OsString>,
    wait: Wait,
}

/// What tells whether a command has worked.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Wait {
    /// That it started. Its exit code means nothing.
    Spawn,
    /// Its exit code, which has to come within this time.
    Exit(Duration),
    /// Its exit code if it ends within this time. If it is still running then,
    /// it is the file manager itself.
    Start(Duration),
}

/// Reveals `path` with the commands of this system, which `run` starts.
fn reveal_path(
    path: &Path,
    canceled: &Canceled,
    mut run: impl FnMut(&Launch) -> io::Result<()>,
) -> RevealResult {
    // INVARIANT: no command gets a relative path. It has no URI, and its name
    // may look like an option (`a_relative_path_is_made_absolute_first`).
    let path = std::path::absolute(path).map_err(RevealError::File)?;
    // INVARIANT: nothing starts without the file. Explorer would open another
    // folder and still report nothing
    // (`a_missing_file_is_reported_and_nothing_is_started`).
    path.symlink_metadata().map_err(RevealError::File)?;
    let result = if cfg!(target_os = "windows") {
        select_in_explorer(&path).and_then(|launch| run(&launch))
    } else if cfg!(target_os = "macos") {
        run(&select_in_finder(&path))
    } else {
        reveal_on_linux(&path, canceled, run)
    };
    result.map_err(RevealError::Launch)
}

/// INVARIANT: the path is always in quotes, because Explorer also splits its
/// arguments at commas. The standard library would add quotes only for spaces,
/// and then around `/select,` as well
/// (`explorer_gets_a_quoted_path_without_a_verbatim_prefix`).
fn select_in_explorer(path: &Path) -> io::Result<Launch> {
    let path = without_verbatim_prefix(path.as_os_str());
    // No file on Windows can have one in its name. It would end the argument.
    if path.as_encoded_bytes().contains(&b'"') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the path has a quotation mark",
        ));
    }
    let mut select = OsString::from("/select,\"");
    select.push(path);
    select.push("\"");
    Ok(Launch {
        program: "explorer.exe",
        arguments: vec![select],
        // It exits with 1 even if it has worked.
        wait: Wait::Spawn,
    })
}

/// Explorer does not know paths like `\\?\C:\image.png`. The few that have no
/// other form, or are not valid Unicode, stay as they are.
fn without_verbatim_prefix(path: &OsStr) -> Cow<'_, OsStr> {
    let Some(rest) = path.to_str().and_then(|path| path.strip_prefix(r"\\?\")) else {
        return Cow::Borrowed(path);
    };
    if let Some(share) = rest.strip_prefix(r"UNC\") {
        Cow::Owned(OsString::from(format!(r"\\{share}")))
    } else if rest.as_bytes().get(1) == Some(&b':') {
        Cow::Borrowed(OsStr::new(rest))
    } else {
        Cow::Borrowed(path)
    }
}

fn select_in_finder(path: &Path) -> Launch {
    Launch {
        program: "open",
        arguments: vec!["-R".into(), path.into()],
        wait: Wait::Start(START_LIMIT),
    }
}

/// Only some file managers can select a file. For the others, this opens its
/// folder.
fn reveal_on_linux(
    path: &Path,
    canceled: &Canceled,
    mut run: impl FnMut(&Launch) -> io::Result<()>,
) -> io::Result<()> {
    let shown = show_items(path)
        .ok_or_else(|| io::Error::other("the path has no URI"))
        .and_then(|launch| run(&launch));
    let Err(error) = shown else {
        return Ok(());
    };
    tracing::debug!(%error, "failed to select the file in a file manager");
    // The user has asked for another file since, or quits.
    if canceled.is_set() {
        return Err(error);
    }
    run(&open_folder(path))
}

/// Asks the file manager over D-Bus. Without `--print-reply`, `dbus-send` would
/// not wait for an answer and report success even if there is no file manager.
fn show_items(path: &Path) -> Option<Launch> {
    // INVARIANT: `dbus-send` splits an array at commas, which are valid in a
    // URI (`a_comma_does_not_split_the_uri`).
    let uri = file_uri(path)?.replace(',', "%2C");
    Some(Launch {
        program: "dbus-send",
        arguments: vec![
            "--session".into(),
            "--dest=org.freedesktop.FileManager1".into(),
            "--type=method_call".into(),
            "--print-reply".into(),
            format!("--reply-timeout={}", REPLY_TIMEOUT.as_millis()).into(),
            "/org/freedesktop/FileManager1".into(),
            "org.freedesktop.FileManager1.ShowItems".into(),
            format!("array:string:{uri}").into(),
            // No startup ID.
            "string:".into(),
        ],
        wait: Wait::Exit(REPLY_EXIT_LIMIT),
    })
}

/// INVARIANT: this never waits for `xdg-open` to end. On desktops that it does
/// not know, it runs the file manager itself and ends together with it
/// (`a_file_manager_that_keeps_running_has_worked`).
fn open_folder(path: &Path) -> Launch {
    Launch {
        program: "xdg-open",
        arguments: vec![path.parent().unwrap_or(path).into()],
        wait: Wait::Start(START_LIMIT),
    }
}

/// Runs commands, and collects those that go on after their reveal has ended.
/// They would stay as zombies otherwise.
struct Launcher {
    /// Leads to the thread that collects them, once there is one.
    reaper: Mutex<Option<Sender<Child>>>,
    start_reaper: StartReaper,
}

type StartReaper = fn(Receiver<Child>) -> io::Result<()>;

impl Launcher {
    fn new(start_reaper: StartReaper) -> Self {
        Self {
            reaper: Mutex::new(None),
            start_reaper,
        }
    }

    /// Blocks as long as `launch.wait` says.
    fn run(&self, launch: &Launch) -> io::Result<()> {
        // INVARIANT: the thread is there before the command is, so that every
        // child has one that collects it
        // (`nothing_is_started_that_could_not_be_collected`).
        let reaper = self.reaper()?;
        let child = spawn(launch)?;
        wait_for(child, launch, &reaper)
    }

    /// Starts the thread on first use. Without children, it sleeps.
    fn reaper(&self) -> io::Result<Sender<Child>> {
        let mut reaper = self.reaper.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(reaper) = reaper.as_ref() {
            return Ok(reaper.clone());
        }
        let (sender, children) = mpsc::channel();
        (self.start_reaper)(children)?;
        Ok(reaper.insert(sender).clone())
    }
}

fn spawn(launch: &Launch) -> io::Result<Child> {
    let mut command = Command::new(launch.program);
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    for argument in &launch.arguments {
        std::os::windows::process::CommandExt::raw_arg(&mut command, argument);
    }
    #[cfg(not(target_os = "windows"))]
    command.args(&launch.arguments);
    // Ctrl+C in the terminal that Candela runs in must not end the file
    // manager as well.
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut command, 0);
    command.spawn()
}

/// Waits for `child` as long as `launch.wait` says. One that goes on after that
/// is left to `reaper`, whose thread runs as long as there is a sender.
fn wait_for(mut child: Child, launch: &Launch, reaper: &Sender<Child>) -> io::Result<()> {
    let limit = match launch.wait {
        Wait::Spawn => {
            let _ = reaper.send(child);
            return Ok(());
        }
        Wait::Exit(limit) | Wait::Start(limit) => limit,
    };
    let deadline = Instant::now() + limit;
    loop {
        if let Some(status) = unless_interrupted(child.try_wait())? {
            return if status.success() {
                Ok(())
            } else {
                let program = launch.program;
                Err(io::Error::other(format!("{program} failed: {status}")))
            };
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(EXIT_POLL_INTERVAL);
    }
    if matches!(launch.wait, Wait::Start(_)) {
        let _ = reaper.send(child);
        return Ok(());
    }
    if let Err(error) = child.kill() {
        let _ = reaper.send(child);
        return Err(error);
    }
    // INVARIANT: only this removes the killed child from the system
    // (`a_command_that_never_answers_is_stopped_and_collected`).
    child.wait()?;
    Err(io::ErrorKind::TimedOut.into())
}

/// An interrupted wait tells nothing about the child, so it counts as still
/// running. Any other error is final: there is no such child any more, or it
/// cannot be waited for at all.
fn unless_interrupted(status: io::Result<Option<ExitStatus>>) -> io::Result<Option<ExitStatus>> {
    match status {
        Err(error) if error.kind() == io::ErrorKind::Interrupted => Ok(None),
        status => status,
    }
}

fn start_reaper(children: Receiver<Child>) -> io::Result<()> {
    std::thread::Builder::new()
        .name("candela-reap".to_owned())
        .spawn(move || reap(&children))
        .map(drop)
}

/// Collects children until there are no more of them and no more can come.
fn reap(children: &Receiver<Child>) {
    let mut running: Vec<Child> = Vec::new();
    loop {
        let next = if running.is_empty() {
            children.recv().map_err(|_| RecvTimeoutError::Disconnected)
        } else {
            children.recv_timeout(REAP_INTERVAL)
        };
        match next {
            Ok(child) => running.push(child),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) if running.is_empty() => return,
            Err(RecvTimeoutError::Disconnected) => std::thread::sleep(REAP_INTERVAL),
        }
        running.retain_mut(|child| matches!(unless_interrupted(child.try_wait()), Ok(None)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::TestTempDir;

    const TIMEOUT: Duration = Duration::from_secs(10);

    #[test]
    fn explorer_gets_a_quoted_path_without_a_verbatim_prefix() {
        for (path, argument) in [
            (r"C:\a.png", r#"/select,"C:\a.png""#),
            (r"C:\my pictures\a.png", r#"/select,"C:\my pictures\a.png""#),
            (r"C:\a,b, c.png", r#"/select,"C:\a,b, c.png""#),
            (r"C:\雪\'é'.png", r#"/select,"C:\雪\'é'.png""#),
            (r"\\?\C:\a b.png", r#"/select,"C:\a b.png""#),
            (
                r"\\?\UNC\server\share\a.png",
                r#"/select,"\\server\share\a.png""#,
            ),
            (r"\\server\share\a.png", r#"/select,"\\server\share\a.png""#),
            // It has no other form.
            (r"\\?\Volume{1}\a.png", r#"/select,"\\?\Volume{1}\a.png""#),
        ] {
            let launch = select_in_explorer(Path::new(path)).unwrap();
            assert_eq!(launch.program, "explorer.exe");
            assert_eq!(launch.arguments, [argument]);
            assert_eq!(launch.wait, Wait::Spawn);
        }
        let error = select_in_explorer(Path::new("C:\\a\" /root,b.png")).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn finder_gets_the_path_as_one_argument() {
        let launch = select_in_finder(Path::new("/my pictures/-a, b.png"));
        assert_eq!(launch.program, "open");
        assert_eq!(launch.arguments, ["-R", "/my pictures/-a, b.png"]);
        assert_eq!(launch.wait, Wait::Start(START_LIMIT));
    }

    #[test]
    fn xdg_open_gets_the_folder() {
        let launch = open_folder(Path::new("/my pictures/a.png"));
        assert_eq!(launch.program, "xdg-open");
        assert_eq!(launch.arguments, ["/my pictures"]);
        assert_eq!(launch.wait, Wait::Start(START_LIMIT));
    }

    /// Everything that revealing `path` would start here. Nothing really is, and
    /// every command fails, so that the fallback is tried as well.
    fn launches(path: &Path) -> (Vec<Launch>, RevealError) {
        let mut launches = Vec::new();
        let result = reveal_path(path, &Canceled::default(), |launch| {
            launches.push(launch.clone());
            Err(io::ErrorKind::NotFound.into())
        });
        (launches, result.unwrap_err())
    }

    #[test]
    fn a_missing_file_is_reported_and_nothing_is_started() {
        let folder = TestTempDir::new("candela-reveal");
        for missing in ["missing.png", "missing folder/a.png"] {
            let (launches, error) = launches(&folder.path().join(missing));
            assert_eq!(launches, [], "{missing}");
            assert!(matches!(error, RevealError::File(_)));
            assert_eq!(error.reason(), Some("not found"));
        }
        // With the file, the commands are tried. A program that is missing is
        // not a missing file.
        let file = folder.path().join("a.png");
        std::fs::write(&file, []).unwrap();
        let (launches, error) = launches(&file);
        assert_ne!(launches, []);
        assert!(matches!(error, RevealError::Launch(_)));
        assert_eq!(error.reason(), None);
    }

    /// Runs itself once more in a folder of its own, because the working
    /// directory is the same for all tests of a process.
    #[test]
    fn a_relative_path_is_made_absolute_first() {
        const IN_FOLDER: &str = "CANDELA_TEST_REVEAL_IN_FOLDER";
        const NAME: &str = "-a, b.png";
        if std::env::var_os(IN_FOLDER).is_none() {
            let folder = TestTempDir::new("candela-reveal");
            std::fs::write(folder.path().join(NAME), []).unwrap();
            let (_, module) = module_path!().split_once("::").unwrap();
            let test = format!("{module}::a_relative_path_is_made_absolute_first");
            let output = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &test])
                .env(IN_FOLDER, "1")
                .current_dir(folder.path())
                .output()
                .unwrap();
            let report = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success(), "{report}");
            assert!(report.contains("1 passed"), "{report}");
            return;
        }

        let folder = std::env::current_dir().unwrap();
        let file = folder.join(NAME);
        let (launches, _) = launches(Path::new(NAME));
        let arguments: Vec<_> = launches.iter().map(|launch| &launch.arguments).collect();
        if cfg!(target_os = "windows") {
            let select = format!("/select,\"{}\"", file.display());
            assert_eq!(arguments, [&vec![OsString::from(select)]]);
        } else if cfg!(target_os = "macos") {
            assert_eq!(arguments, [&vec!["-R".into(), file.into_os_string()]]);
        } else {
            let folder_uri = url::Url::from_file_path(&folder).unwrap();
            let uri = format!("{folder_uri}/-a%2C%20b.png").replace(',', "%2C");
            let [show_items, open_folder] = arguments[..] else {
                panic!("{launches:?}");
            };
            assert_eq!(show_items[7], *format!("array:string:{uri}"));
            assert_eq!(*open_folder, [folder.into_os_string()]);
        }
    }

    #[test]
    fn only_an_interrupted_wait_is_repeated() {
        let interrupted = Err(io::ErrorKind::Interrupted.into());
        assert!(matches!(unless_interrupted(interrupted), Ok(None)));
        assert!(matches!(unless_interrupted(Ok(None)), Ok(None)));
        let ended = Ok(Some(ExitStatus::default()));
        assert!(matches!(unless_interrupted(ended), Ok(Some(_))));
        // ECHILD, on Linux and macOS.
        let no_such_child = Err(io::Error::from_raw_os_error(10));
        assert!(unless_interrupted(no_such_child).is_err());
    }

    #[test]
    fn one_reveal_runs_at_a_time_and_quitting_waits_for_none() {
        let (started_sender, started) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let released = Mutex::new(released);
        let mut revealer = Revealer::new(move |path, _| {
            started_sender.send(path.to_path_buf()).unwrap();
            released.lock().unwrap().recv_timeout(TIMEOUT).unwrap();
            Ok(())
        });
        let (sender, results) = mpsc::channel();
        let start = |revealer: &mut Revealer, name: &str| {
            let sender = sender.clone();
            revealer
                .start(name.into(), move |generation, path, result| {
                    let worked = matches!(result, Some(Ok(())));
                    sender.send((generation, path, worked)).unwrap();
                })
                .unwrap();
        };
        start(&mut revealer, "0");
        assert_eq!(started.recv_timeout(TIMEOUT).unwrap(), Path::new("0"));
        for name in ["1", "2", "3"] {
            start(&mut revealer, name);
        }
        assert!(started.try_recv().is_err());
        release.send(()).unwrap();
        // Those in between are never started, and only the last one reports.
        assert_eq!(started.recv_timeout(TIMEOUT).unwrap(), Path::new("3"));
        release.send(()).unwrap();
        let (generation, path, worked) = results.recv_timeout(TIMEOUT).unwrap();
        assert_eq!((path.as_path(), worked), (Path::new("3"), true));
        assert!(revealer.finish(generation));
        assert!(!revealer.is_running());

        start(&mut revealer, "4");
        assert_eq!(started.recv_timeout(TIMEOUT).unwrap(), Path::new("4"));
        let quitting = Instant::now();
        drop(revealer);
        assert!(quitting.elapsed() < TIMEOUT / 2);
        release.send(()).unwrap();
        // The thread ends without a result, which closes its channel.
        assert_eq!(
            started.recv_timeout(TIMEOUT),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
        assert!(results.try_recv().is_err());
    }

    #[cfg(unix)]
    mod unix {
        use std::os::unix::ffi::OsStrExt;

        use super::*;

        fn shown_uri(path: &Path) -> String {
            let launch = show_items(path).unwrap();
            let array = launch.arguments[7].to_str().unwrap();
            array.strip_prefix("array:string:").unwrap().to_owned()
        }

        #[test]
        fn dbus_send_waits_for_the_answer_of_the_file_manager() {
            let launch = show_items(Path::new("/my pictures/a.png")).unwrap();
            assert_eq!(launch.program, "dbus-send");
            assert_eq!(
                launch.arguments,
                [
                    "--session",
                    "--dest=org.freedesktop.FileManager1",
                    "--type=method_call",
                    "--print-reply",
                    "--reply-timeout=10000",
                    "/org/freedesktop/FileManager1",
                    "org.freedesktop.FileManager1.ShowItems",
                    "array:string:file:///my%20pictures/a.png",
                    "string:",
                ]
            );
            assert_eq!(launch.wait, Wait::Exit(REPLY_EXIT_LIMIT));
            const { assert!(REPLY_EXIT_LIMIT.as_millis() > REPLY_TIMEOUT.as_millis()) };
        }

        #[test]
        fn a_comma_does_not_split_the_uri() {
            for (path, uri) in [
                ("/a, b/c,d.png", "file:///a%2C%20b/c%2Cd.png"),
                ("/雪.png", "file:///%E9%9B%AA.png"),
                // This name has a percent sign, not a comma.
                ("/a%2Cb.png", "file:///a%252Cb.png"),
                ("/#1?.png", "file:///%231%3F.png"),
            ] {
                assert_eq!(shown_uri(Path::new(path)), uri);
                let back = super::super::super::files::dropped_file_path(uri);
                assert_eq!(back.as_deref(), Some(Path::new(path)));
            }
            let path = Path::new(OsStr::from_bytes(b"/\xff,.png"));
            assert_eq!(shown_uri(path), "file:///%FF%2C.png");
        }

        /// The programs that are tried if those in `failing` fail, and whether
        /// it worked.
        fn tried(failing: &[&str], canceled: bool) -> (Vec<&'static str>, bool) {
            let cancel = Canceled::default();
            if canceled {
                cancel.set();
            }
            let mut programs = Vec::new();
            let result = reveal_on_linux(Path::new("/a/b.png"), &cancel, |launch| {
                programs.push(launch.program);
                if failing.contains(&launch.program) {
                    Err(io::ErrorKind::NotFound.into())
                } else {
                    Ok(())
                }
            });
            (programs, result.is_ok())
        }

        #[test]
        fn the_folder_opens_only_if_the_file_cannot_be_selected() {
            let both = vec!["dbus-send", "xdg-open"];
            assert_eq!(tried(&[], false), (vec!["dbus-send"], true));
            assert_eq!(tried(&["dbus-send"], false), (both.clone(), true));
            assert_eq!(tried(&both, false), (both.clone(), false));
            // Nothing opens for a reveal that nobody waits for any more.
            assert_eq!(tried(&["dbus-send"], true), (vec!["dbus-send"], false));
        }

        /// A harmless shell command in place of a file manager.
        fn shell(script: &str, wait: Wait) -> Launch {
            Launch {
                program: "sh",
                arguments: vec!["-c".into(), script.into()],
                wait,
            }
        }

        #[test]
        fn a_failed_command_is_an_error() {
            let launcher = Launcher::new(start_reaper);
            for wait in [Wait::Exit(TIMEOUT), Wait::Start(TIMEOUT)] {
                launcher.run(&shell("exit 0", wait)).unwrap();
                launcher.run(&shell("exit 1", wait)).unwrap_err();
            }
            // Like Explorer.
            launcher.run(&shell("exit 1", Wait::Spawn)).unwrap();
            for wait in [Wait::Spawn, Wait::Exit(TIMEOUT), Wait::Start(TIMEOUT)] {
                let missing = Launch {
                    program: "candela-test-no-such-program",
                    arguments: Vec::new(),
                    wait,
                };
                let error = launcher.run(&missing).unwrap_err();
                assert_eq!(error.kind(), io::ErrorKind::NotFound);
            }
        }

        #[test]
        fn nothing_is_started_that_could_not_be_collected() {
            let missing = Launch {
                program: "candela-test-no-such-program",
                arguments: Vec::new(),
                wait: Wait::Spawn,
            };
            // Trying to start it would fail with another error.
            let mut launcher = Launcher::new(|_| Err(io::ErrorKind::WouldBlock.into()));
            let error = launcher.run(&missing).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
            // The next reveal tries again.
            launcher.start_reaper = start_reaper;
            let error = launcher.run(&missing).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::NotFound);
        }

        /// Runs until `folder` is removed, also by a test that fails, and never
        /// longer than about 10 s.
        #[cfg(target_os = "linux")]
        fn runs_until_removed(folder: &TestTempDir, wait: Wait) -> Launch {
            let folder = folder.path().display();
            let script = format!(
                "i=0; while [ -d '{folder}' ] && [ $i -lt 100 ]; do sleep 0.1; i=$((i+1)); done"
            );
            shell(&script, wait)
        }

        /// The state of a child of this process, such as `Z` for a zombie, or
        /// `None` once it was collected.
        #[cfg(target_os = "linux")]
        fn child_state(id: u32) -> Option<char> {
            let stat = std::fs::read_to_string(format!("/proc/{id}/stat")).ok()?;
            // The name before the state is in brackets and may contain some.
            let mut fields = stat.rsplit_once(')')?.1.split_whitespace();
            let state = fields.next()?.chars().next()?;
            // The number may belong to an unrelated process by now.
            let parent: u32 = fields.next()?.parse().ok()?;
            (parent == std::process::id()).then_some(state)
        }

        #[cfg(target_os = "linux")]
        #[test]
        fn a_command_that_never_answers_is_stopped_and_collected() {
            let folder = TestTempDir::new("candela-reveal");
            let launch = runs_until_removed(&folder, Wait::Exit(Duration::from_millis(50)));
            let (reaper, left_running) = mpsc::channel();
            let child = spawn(&launch).unwrap();
            let id = child.id();
            assert!(child_state(id).is_some());

            let started = Instant::now();
            let error = wait_for(child, &launch, &reaper).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::TimedOut);
            // It did not just end by itself.
            assert!(started.elapsed() < TIMEOUT / 2);
            assert_eq!(child_state(id), None);
            assert!(left_running.try_recv().is_err());
        }

        #[cfg(target_os = "linux")]
        #[test]
        fn a_file_manager_that_keeps_running_has_worked() {
            let folder = TestTempDir::new("candela-reveal");
            let launch = runs_until_removed(&folder, Wait::Start(Duration::from_millis(50)));
            let launcher = Launcher::new(start_reaper);
            let reaper = launcher.reaper().unwrap();
            let ids = [(); 3].map(|()| {
                let child = spawn(&launch).unwrap();
                let id = child.id();
                wait_for(child, &launch, &reaper).unwrap();
                id
            });
            for id in ids {
                assert!(child_state(id).is_some_and(|state| state != 'Z'));
            }

            // Once they are closed, they are collected.
            drop(folder);
            let deadline = Instant::now() + TIMEOUT;
            while ids.iter().any(|id| child_state(*id).is_some()) {
                assert!(Instant::now() < deadline);
                std::thread::sleep(EXIT_POLL_INTERVAL);
            }
        }
    }
}
