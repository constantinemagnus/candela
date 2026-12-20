#![cfg(target_os = "linux")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

const APP_ID: &str = "io.github.constantinemagnus.candela";

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
        fs::create_dir_all(&path).expect("temp directory should be creatable");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn install_default_metadata_strips_heic_and_updates_format_count() {
    let linux_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("packaging/linux");
    let script = linux_dir.join("install-default-metadata.sh");
    let src_desktop = fs::read_to_string(linux_dir.join(format!("{APP_ID}.desktop")))
        .expect("source desktop entry should be readable");
    let src_metainfo = fs::read_to_string(linux_dir.join(format!("{APP_ID}.metainfo.xml")))
        .expect("source metainfo should be readable");

    // Preconditions so the test cannot pass vacuously if source text drifts.
    assert!(src_desktop.contains("image/heic;"));
    assert!(src_desktop.contains("image/heif;"));
    assert!(src_metainfo.contains("<mediatype>image/heic</mediatype>"));
    assert!(src_metainfo.contains("<mediatype>image/heif</mediatype>"));
    assert!(src_metainfo.contains("across 16 image formats"));

    let temp = TempDir::new("candela-default-metadata");
    let app_dir = temp.path().join("applications");
    let metainfo_dir = temp.path().join("metainfo");

    let output = Command::new("sh")
        .arg(&script)
        .arg(&app_dir)
        .arg(&metainfo_dir)
        .output()
        .expect("install-default-metadata.sh should run");
    assert!(
        output.status.success(),
        "install-default-metadata.sh failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let out_desktop = fs::read_to_string(app_dir.join(format!("{APP_ID}.desktop")))
        .expect("installed desktop entry should exist");
    let out_metainfo = fs::read_to_string(metainfo_dir.join(format!("{APP_ID}.metainfo.xml")))
        .expect("installed metainfo should exist");

    assert_ne!(out_desktop, src_desktop);
    assert!(!out_desktop.contains("image/heic"));
    assert!(!out_desktop.contains("image/heif"));
    assert!(!out_desktop.contains("HEIC;"));
    assert!(!out_desktop.contains("HEIF;"));
    assert!(out_desktop.contains("image/avif;"));
    assert!(out_desktop.contains("image/jxl;"));

    assert_ne!(out_metainfo, src_metainfo);
    assert!(!out_metainfo.contains("image/heic"));
    assert!(!out_metainfo.contains("image/heif"));
    assert!(!out_metainfo.contains("HEIC/HEIF"));
    assert!(!out_metainfo.contains("AVIF/AVIS, optional"));
    assert!(!out_metainfo.contains("across 16 image formats"));
    assert!(out_metainfo.contains("across 15 image formats"));
    assert!(out_metainfo.contains("<mediatype>image/avif</mediatype>"));
}
