//! Shared, std-only fixture support.
use std::{
    ffi::OsStr,
    fs, io,
    path::{Path, PathBuf},
    process::Command,
};

pub fn stage_headers(root: &Path, base: &Path) -> io::Result<PathBuf> {
    let vendor = root.join("crates/cuopt-sys/vendor");
    let include = base.join("cuopt/mathematical_optimization");
    fs::create_dir_all(&include)?;
    for name in ["cuopt_c.h", "constants.h"] {
        fs::copy(vendor.join(name), include.join(name))?;
    }

    fs::copy(
        vendor.join("status_codes.h"),
        base.join("cuopt/status_codes.h"),
    )?;
    fs::write(
        base.join("cuopt/export.hpp"),
        "/* unused export macros */\n",
    )?;

    Ok(include.join("cuopt_c.h"))
}

pub fn build_fixture(
    root: &Path,
    output: &Path,
    clang: &OsStr,
    definitions: &[String],
) -> io::Result<()> {
    let parent = output
        .parent()
        .ok_or_else(|| io::Error::other("fixture output has no parent"))?;
    fs::create_dir_all(parent)?;
    let include = parent.join(".cuopt-headers");
    stage_headers(root, &include)?;
    let mut command = Command::new(clang);
    command
        .args(["-x", "c", "-std=c11", "-shared", "-O0", "-I"])
        .arg(include);
    if !cfg!(windows) {
        command.arg("-fPIC");
    }

    for definition in definitions {
        command.arg(format!("-D{definition}"));
    }
    let result = command
        .arg(root.join("crates/cuopt-sys/tests/fixtures/cuopt.c"))
        .arg("-o")
        .arg(output)
        .output()?;
    if !result.status.success() {
        return Err(io::Error::other(format!(
            "fixture compiler failed ({}):\n{}{}",
            result.status,
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        )));
    }

    Ok(())
}
