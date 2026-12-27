//! The paths from the command line. Several from one folder are browsed on their
//! own, whatever else the folder holds.

use super::*;

impl Headless {
    /// Starts with some images of a folder of six as arguments, and opens the strip.
    fn open_selection(indices: &[usize]) -> Self {
        let mut headless = Self::beside_folder(6, ToolbarMode::Pinned);
        let paths = headless.at(indices);
        headless.app.open_arguments(paths);
        headless.press_key(KeyCode::KeyG, false);
        let first = headless.paths[indices[0]].clone();
        headless.run_until("the first image and the strip", |headless| {
            headless.app.gallery.listing.is_some()
        });
        headless.settle(&first);
        headless
    }

    fn at(&self, indices: &[usize]) -> Vec<PathBuf> {
        let paths = indices.iter().map(|&index| self.paths[index].clone());
        paths.collect()
    }

    /// Presses a key and waits for the image it leads to.
    fn go(&mut self, key: KeyCode, index: usize) {
        self.press_key(key, false);
        let path = self.paths[index].clone();
        self.settle(&path);
    }
}

#[test]
fn no_argument_opens_the_welcome_screen() {
    let mut headless = Headless::beside_folder(2, ToolbarMode::Pinned);
    headless.app.open_arguments(Vec::new());
    headless.step();
    assert!(!headless.app.session.is_opening());
    assert!(!headless.app.has_incoming_files());
    assert!(!headless.app.session.has_loaded_image());
    assert_eq!(headless.panels, []);
}

#[test]
fn one_argument_opens_the_image_with_its_folder() {
    // The same image twice is one image.
    for indices in [&[2][..], &[2, 2]] {
        let mut headless = Headless::open_selection(indices);
        assert_eq!(headless.listed(), headless.paths);
        assert_eq!(headless.app.current_folder_position(), Some((3, 6)));
        headless.go(KeyCode::ArrowRight, 3);
        headless.go(KeyCode::Home, 0);
        headless.go(KeyCode::End, 5);
    }

    // The error is that of the file itself.
    for count in 1..=2 {
        let mut headless = Headless::beside_folder(1, ToolbarMode::Pinned);
        let missing = headless.paths[0].with_file_name("missing.ppm");
        headless.app.open_arguments(vec![missing; count]);
        while headless.app.has_incoming_files() {
            let event = headless.next_event(Instant::now() + TIMEOUT);
            headless.app.handle_user_event(&HeadlessLoop, event);
        }
        assert_eq!(
            headless.app.session.take_notice(),
            Some(Notice::error("Failed to open missing.ppm: not found"))
        );
    }
}

#[test]
fn several_arguments_from_one_folder_are_browsed_on_their_own() {
    let mut headless = Headless::open_selection(&[4, 1, 4, 3]);
    let selected = headless.at(&[4, 1, 3]);
    assert_eq!(headless.listed(), selected);
    assert_eq!(headless.files_in_view().len(), 3);
    assert_eq!(headless.app.current_folder_position(), Some((1, 3)));

    headless.go(KeyCode::ArrowRight, 1);
    assert_eq!(headless.app.current_folder_position(), Some((2, 3)));
    // Only the neighbors in the selection are preloaded.
    for (index, preloaded) in [(4, true), (3, true), (0, false), (2, false)] {
        let file = ImageFile::inspect(headless.paths[index].clone()).unwrap();
        let image = headless.app.session.decoded_image(&file);
        assert_eq!(image.is_some(), preloaded, "{index}");
    }
    headless.go(KeyCode::ArrowRight, 3);
    headless.press_key(KeyCode::ArrowRight, false);
    while headless.app.session.is_opening() {
        let event = headless.next_event(Instant::now() + TIMEOUT);
        headless.app.handle_user_event(&HeadlessLoop, event);
    }
    assert_eq!(
        headless.app.session.take_notice(),
        Some(Notice::info("No next image in this selection"))
    );
    assert_eq!(headless.shown(), headless.paths[3]);

    headless.go(KeyCode::Home, 4);
    headless.go(KeyCode::End, 3);
    headless.go(KeyCode::ArrowLeft, 1);
    headless.click_tile(0);
    headless.settle(&selected[0]);
    assert_eq!(headless.listed(), selected);
    assert_eq!(headless.app.current_folder_position(), Some((1, 3)));
}

#[test]
fn arguments_from_different_folders_open_the_first_image_with_its_folder() {
    let mut headless = Headless::beside_folder(3, ToolbarMode::Pinned);
    let other = headless.paths[0].with_file_name("other");
    std::fs::create_dir(&other).unwrap();
    let elsewhere = other.join("a.ppm");
    std::fs::copy(&headless.paths[0], &elsewhere).unwrap();
    let missing = other.join("missing.ppm");
    let first = headless.paths[1].clone();

    let last = headless.paths[2].clone();
    let paths = vec![missing, first.clone(), elsewhere, last];
    headless.app.open_arguments(paths);
    headless.run_until("the image and its folder", |headless| {
        headless.app.gallery.listing.is_some()
    });
    assert_eq!(headless.shown(), first);
    assert_eq!(headless.listed(), headless.paths);
    assert_eq!(headless.app.current_folder_position(), Some((2, 3)));
}

#[test]
fn reloading_keeps_the_selection_and_updates_its_files() {
    let mut headless = Headless::open_selection(&[4, 1, 3]);
    // One selected file changes, one is gone, and the folder gets a new one.
    let changed = overwrite(&headless.paths[4]);
    std::fs::remove_file(&headless.paths[1]).unwrap();
    std::fs::copy(
        &headless.paths[0],
        headless.paths[0].with_file_name("new.ppm"),
    )
    .unwrap();
    headless.press_key(KeyCode::F5, false);
    headless.run_until("the new image and its tile", |headless| {
        let image = headless.app.session.loaded_image().unwrap();
        image.dimensions == (6, 4) && headless.files_in_view().first() == Some(&changed)
    });
    assert_eq!(headless.listed(), headless.at(&[4, 3]));
    assert_eq!(headless.app.current_folder_position(), Some((1, 2)));
    headless.go(KeyCode::ArrowRight, 3);

    // A file that is back is part of it again.
    std::fs::copy(&headless.paths[0], &headless.paths[1]).unwrap();
    headless.press_key(KeyCode::F5, false);
    let selected = headless.at(&[4, 1, 3]);
    headless.run_until("the file", |headless| headless.listed() == selected);
    headless.go(KeyCode::ArrowLeft, 1);
}

#[test]
fn deleting_stays_in_the_selection_until_it_is_empty() {
    let mut headless = Headless::open_selection(&[4, 1, 3]);
    headless.go(KeyCode::ArrowRight, 1);
    // The next one, or else the previous one, but no other file of the folder.
    for (deleted, successor, left) in [(1, 3, &[4, 3][..]), (3, 4, &[4])] {
        assert_eq!(headless.start_delete(), headless.paths[deleted]);
        headless.finish_delete(Ok(()));
        let successor = headless.paths[successor].clone();
        headless.settle(&successor);
        assert_eq!(headless.listed(), headless.at(left));
        let place = Some((left.len(), left.len()));
        assert_eq!(headless.app.current_folder_position(), place);
    }

    headless.start_delete();
    headless.finish_delete(Ok(()));
    headless.run_until("the welcome screen", |headless| {
        !headless.app.session.has_loaded_image()
    });
    assert!(headless.app.gallery.listing.is_none());
    assert!(headless.paths[0].is_file());

    // What is opened then has its whole folder again.
    let path = headless.paths[2].clone();
    headless.app.select_path(path.clone(), None);
    headless.settle(&path);
    assert_eq!(headless.listed(), headless.at(&[0, 2, 5]));
}

#[test]
fn opening_the_shown_image_again_ends_the_selection() {
    let mut headless = Headless::open_selection(&[4, 1, 3]);
    let shown = headless.paths[4].clone();
    headless.app.open_paths(vec![shown.clone()]);
    headless.run_until("the whole folder", |headless| {
        headless.app.gallery.listing.is_some() && headless.listed() == headless.paths
    });
    headless.settle(&shown);
    assert_eq!(headless.app.current_folder_position(), Some((5, 6)));
    headless.go(KeyCode::ArrowRight, 5);
}

#[test]
fn the_strip_of_a_selection_ends_with_it() {
    let mut headless = Headless::beside_folder(6, ToolbarMode::Pinned);
    let paths = headless.at(&[4, 1, 3]);
    headless.hold_thumbnails = true;
    headless.app.open_arguments(paths);
    headless.press_key(KeyCode::KeyG, false);
    headless.run_until("the thumbnails of the selection", |headless| {
        headless.files_in_view().len() == 3 && headless.held.len() >= 3
    });
    let selected = headless.files_in_view().to_vec();

    let opened = headless.paths[0].clone();
    headless.app.select_path(opened.clone(), None);
    let deadline = Instant::now() + TIMEOUT;
    while headless.app.session.current_path() != Some(&opened) {
        let event = headless.next_event(deadline);
        if matches!(event, UserEvent::ThumbnailReady(_)) {
            headless.held.push(event);
        } else {
            headless.app.handle_user_event(&HeadlessLoop, event);
        }
    }
    // The folder is not listed yet, so there is no tile to click.
    assert!(headless.app.gallery.listing.is_none());
    assert_eq!(headless.app.gallery.file_names, [] as [String; 0]);
    // Thumbnails that arrive too late are not used.
    headless.release_held();
    let missing = headless.app.gallery.cache.touch_and_find_missing(&selected);
    assert_eq!(missing, selected);

    headless.settle(&opened);
    assert_eq!(headless.listed(), headless.paths);
    assert_eq!(headless.app.current_folder_position(), Some((1, 6)));

    // A listing from before that is still running has no place either.
    headless.app.start_folder_listing(opened);
    let listing = headless.next_event(deadline);
    assert!(matches!(listing, UserEvent::FolderListingComplete { .. }));
    headless.app.leave_folder();
    headless.app.handle_user_event(&HeadlessLoop, listing);
    assert!(headless.app.gallery.listing.is_none());
    assert_eq!(headless.app.folder_position, None);
}

#[test]
fn whatever_is_opened_while_the_arguments_are_looked_at_replaces_them() {
    let mut headless = Headless::beside_folder(4, ToolbarMode::Pinned);
    headless.hold_probes = true;
    let paths = headless.at(&[2, 1]);
    headless.app.open_arguments(paths);
    headless.run_until("the check of the files", |headless| {
        !headless.held.is_empty()
    });
    let opened = headless.paths[3].clone();
    headless.app.select_path(opened.clone(), None);
    headless.release_held();
    headless.run_until("its folder", |headless| {
        headless.app.current_folder_position() == Some((4, 4))
    });
    assert_eq!(headless.shown(), opened);
}
