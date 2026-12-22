#![forbid(unsafe_code)]

//! Navigable image list of the opened file's directory (from `host-fs.list-dir`).

use xl_view::decode::SUPPORTED_EXTENSIONS;

/// Sorted image names of one directory and the position of the current image.
#[derive(Default)]
pub struct Folder {
    entries: Vec<String>,
    index: Option<usize>,
}

fn has_supported_extension(name: &str) -> bool {
    name.rsplit_once('.').is_some_and(|(stem, ext)| {
        !stem.is_empty()
            && SUPPORTED_EXTENSIONS
                .iter()
                .any(|s| s.eq_ignore_ascii_case(ext))
    })
}

impl Folder {
    /// Images of `names` (supported extension, no dotfiles except `current`),
    /// sorted case-insensitively; `current` is always included so the opened
    /// file has a position even if its extension is unknown.
    pub fn from_listing(names: Vec<String>, current: &str) -> Self {
        let mut keyed: Vec<(String, String)> = names
            .into_iter()
            .filter(|n| n == current || (!n.starts_with('.') && has_supported_extension(n)))
            .map(|n| (n.to_lowercase(), n))
            .collect();
        if !current.is_empty() && !keyed.iter().any(|(_, n)| n == current) {
            keyed.push((current.to_lowercase(), current.to_owned()));
        }
        keyed.sort_unstable();
        keyed.dedup_by(|a, b| a.1 == b.1);
        let entries: Vec<String> = keyed.into_iter().map(|(_, n)| n).collect();
        let index = entries.iter().position(|n| n == current);
        Self { entries, index }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn index(&self) -> Option<usize> {
        self.index
    }

    pub fn position_of(&self, name: &str) -> Option<usize> {
        self.entries.iter().position(|n| n == name)
    }

    /// The neighbour `delta` steps away (no wrap-around, like desktop Candela).
    pub fn neighbour(&self, delta: isize) -> Option<(usize, &str)> {
        let next = self.index?.checked_add_signed(delta)?;
        self.entries.get(next).map(|n| (next, n.as_str()))
    }

    /// Whether `name` is the selection or one of its two direct neighbours
    /// (the set the GPU cache and prefetch jobs may keep).
    pub fn is_near_selection(&self, name: &str) -> bool {
        match (self.index, self.position_of(name)) {
            (Some(i), Some(p)) => p.abs_diff(i) <= 1,
            _ => false,
        }
    }

    /// Prefetch / cache priority of `name`: `Some(0)` for the next image,
    /// `Some(1)` for the previous one, `None` otherwise (selection included).
    pub fn neighbour_rank(&self, name: &str) -> Option<u8> {
        let i = self.index?;
        let p = self.position_of(name)?;
        if p == i.checked_add(1)? {
            Some(0)
        } else if Some(p) == i.checked_sub(1) {
            Some(1)
        } else {
            None
        }
    }

    pub fn select(&mut self, index: usize) {
        if index < self.entries.len() {
            self.index = Some(index);
        }
    }
}
