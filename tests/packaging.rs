use xl_view::decode::SUPPORTED_EXTENSIONS;

const PACKAGERS: [&str; 3] = [
    include_str!("../packaging/linux/Packager.candela.toml"),
    include_str!("../packaging/windows/Packager.candela.toml"),
    include_str!("../packaging/macos/Packager.candela.toml"),
];

#[test]
fn packages_register_every_supported_format() {
    for packager in PACKAGERS {
        for extension in SUPPORTED_EXTENSIONS {
            // Optional `--features heic` formats are stripped from default packages
            // and covered separately by `tests/packaging_metadata.rs`.
            if matches!(*extension, "heic" | "heif") {
                continue;
            }
            assert!(
                packager.contains(&format!("\"{extension}\"")),
                "{extension}"
            );
        }
    }
    // The files that Linux desktops read repeat the MIME types.
    let desktop = include_str!("../packaging/linux/io.github.constantinemagnus.candela.desktop");
    let metainfo =
        include_str!("../packaging/linux/io.github.constantinemagnus.candela.metainfo.xml");
    let mime_types = |packager: &'static str| {
        let fields = packager.split("mime-type = \"").skip(1);
        fields.map(|field| field.split('"').next().unwrap())
    };
    assert!(mime_types(PACKAGERS[0]).eq(mime_types(PACKAGERS[1])));
    for mime_type in mime_types(PACKAGERS[0]) {
        assert!(desktop.contains(&format!("{mime_type};")), "{mime_type}");
        assert!(
            metainfo.contains(&format!("<mediatype>{mime_type}</mediatype>")),
            "{mime_type}"
        );
    }
}

/// Upstream has an `AppRun` of its own, so its notices leave out the one of `AppImageKit`.
#[test]
fn the_appimage_names_the_license_of_its_apprun() {
    let script = include_str!("../packaging/linux/appimage/build-candela-appimage.sh");
    let notices = include_str!("../packaging/linux/appimage/AppImage-RUNTIME-LICENSE.candela.txt");
    assert!(script.contains("AppImage-RUNTIME-LICENSE.candela.txt"));
    assert!(
        !script.contains("AppRun.sh"),
        "then its license is not needed"
    );
    assert!(notices.contains("https://github.com/AppImage/AppImageKit"));
    assert!(notices.contains("Copyright (c) 2004-18 Simon Peter"));
}
