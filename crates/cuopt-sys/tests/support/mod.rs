use std::{
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

#[path = "../../../../xtask/src/fixture.rs"]
mod fixture_build;

static NEXT: AtomicUsize = AtomicUsize::new(0);

pub fn fixture(definitions: &[&str]) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let directory = root.join("target/ffi-fixtures").join(format!(
        "{}-{}-{}",
        env!("CARGO_PKG_NAME"),
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let library = directory.join(if cfg!(windows) {
        "cuopt_fixture.dll"
    } else {
        "libcuopt_fixture.so"
    });
    let clang = std::env::var_os("CLANG").unwrap_or_else(|| "clang".into());
    let definitions = definitions
        .iter()
        .map(|s| (*s).to_owned())
        .collect::<Vec<_>>();
    fixture_build::build_fixture(&root, &library, &clang, &definitions)
        .expect("fixture tests require a working Clang C compiler on PATH (or set CLANG)");
    library
}
