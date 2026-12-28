use crate::{Result, bindings, fixture, version::Version};
use std::{fs, path::Path, process::Command};

/// Replace the vendored headers with the headers of a cuOpt release, then generate the bindings.
pub fn update(root: &Path, version: &Version) -> Result<()> {
    update_with(root, version, |header, output| {
        download(version, header, output)
    })
}

fn update_with(
    root: &Path,
    version: &Version,
    fetch: impl Fn(&str, &Path) -> Result<()>,
) -> Result<()> {
    // Get all the headers first. If one download fails, the vendored files do not change.
    let temporary = tempfile::tempdir()?;
    for header in fixture::HEADERS {
        fetch(header, &temporary.path().join(fixture::file_name(header)))?;
    }

    let vendor = root.join("crates/cuopt-sys/vendor");
    for header in fixture::HEADERS {
        let name = fixture::file_name(header);
        fs::copy(temporary.path().join(name), vendor.join(name))?;
    }
    version.write(root)?;
    println!("Vendored the headers of cuOpt {version}");

    bindings::generate(root, false).map_err(|error| {
        format!(
            "the headers of cuOpt {version} are in place, but xtask cannot generate the bindings: {error}"
        )
        .into()
    })
}

fn download(version: &Version, header: &str, output: &Path) -> Result<()> {
    let url = format!(
        "https://raw.githubusercontent.com/NVIDIA/cuopt/refs/tags/v{version}/cpp/include/{header}"
    );
    let status = Command::new("curl")
        .args(["--fail", "--silent", "--show-error", "--location"])
        .args(["--proto", "=https", "--max-time", "60", "--output"])
        .arg(output)
        .arg(&url)
        .status()
        .map_err(|error| format!("cannot start curl: {error}"))?;
    if !status.success() {
        return Err(format!("cannot download {url}").into());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::BTreeMap, path::PathBuf};

    /// All the files below a directory, with their contents.
    fn files(directory: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
        let mut all = BTreeMap::new();
        for entry in fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                all.extend(files(&path));
            } else {
                all.insert(path.clone(), fs::read(path).unwrap());
            }
        }
        all
    }

    fn vendored(header: &str) -> String {
        let vendor = crate::root().join("crates/cuopt-sys/vendor");
        fs::read_to_string(vendor.join(fixture::file_name(header))).unwrap()
    }

    #[test]
    fn an_update_replaces_the_headers_the_version_and_the_bindings() {
        let (temp, _lock) = crate::test_root();
        let root = temp.path();
        update_with(root, &"27.02.00".parse().unwrap(), |header, output| {
            let mut text = vendored(header);
            if header.ends_with("constants.h") {
                text.push_str("\n#define CUOPT_NEW_CONSTANT 7\n");
            }
            Ok(fs::write(output, text)?)
        })
        .unwrap();

        let version = fs::read_to_string(root.join("crates/cuopt-sys/vendor/VERSION")).unwrap();
        assert_eq!(version, "27.02.00\n");
        let generated = fs::read_to_string(root.join("crates/cuopt-sys/src/generated.rs")).unwrap();
        assert!(generated.contains("pub const HEADER_VERSION: (i32, i32) = (27, 2);"));
        assert!(generated.contains("pub const CUOPT_NEW_CONSTANT: i32 = 7;"));
        bindings::generate(root, true).unwrap();
    }

    #[test]
    fn a_failed_download_changes_no_files() {
        let (temp, _lock) = crate::test_root();
        let root = temp.path();
        bindings::generate(root, false).unwrap();
        let before = files(root);
        // Only the last download fails.
        let result = update_with(root, &"27.02.00".parse().unwrap(), |header, output| {
            if header.ends_with("status_codes.h") {
                return Err("no such header".into());
            }
            Ok(fs::write(output, "/* new */\n")?)
        });
        assert_eq!(result.unwrap_err().to_string(), "no such header");
        assert_eq!(files(root), before);
    }

    #[test]
    fn an_unsupported_header_keeps_the_new_headers_and_the_old_bindings() {
        let (temp, _lock) = crate::test_root();
        let root = temp.path();
        bindings::generate(root, false).unwrap();
        let path = root.join("crates/cuopt-sys/src/generated.rs");
        let before = fs::read_to_string(&path).unwrap();
        let error = update_with(root, &"27.02.00".parse().unwrap(), |header, output| {
            let mut text = vendored(header);
            if header.ends_with("constants.h") {
                text.push_str("\n#define CUOPT_UNHANDLED(x) (x)\n");
            }
            Ok(fs::write(output, text)?)
        })
        .unwrap_err()
        .to_string();
        assert!(error.contains("27.02.00 are in place"), "{error}");
        assert!(error.contains("CUOPT_UNHANDLED"), "{error}");
        assert_eq!(fs::read_to_string(&path).unwrap(), before);
        assert!(bindings::generate(root, true).is_err());
    }
}
