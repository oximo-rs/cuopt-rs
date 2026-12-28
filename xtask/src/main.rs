mod bindings;
mod fixture;
mod update;
mod version;

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
    process::ExitCode,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask is inside the repository")
}

fn run() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let Some(task) = args.next() else {
        help();
        return Ok(());
    };
    match task.to_str() {
        Some("bindings") => {
            let mut check = false;
            for arg in args {
                if arg == "--check" && !check {
                    check = true;
                } else {
                    return Err(
                        format!("unknown bindings argument: {}", arg.to_string_lossy()).into(),
                    );
                }
            }
            bindings::generate(root(), check)
        }
        Some("update") => {
            let (Some(tag), None) = (args.next(), args.next()) else {
                return Err("update requires one release, for example v26.10.00".into());
            };
            let tag = tag.to_string_lossy();
            update::update(root(), &tag.strip_prefix('v').unwrap_or(&tag).parse()?)
        }
        Some("fixture") => {
            let mut output = None;
            let mut clang = std::env::var_os("CLANG").unwrap_or_else(|| OsString::from("clang"));
            let mut definitions = Vec::new();
            while let Some(arg) = args.next() {
                let value = args.next().ok_or("fixture options require a value")?;
                match arg.to_str() {
                    Some("--output") => output = Some(PathBuf::from(value)),
                    Some("--clang") => clang = value,
                    Some("--define") => definitions.push(
                        value
                            .into_string()
                            .map_err(|_| "definitions must be UTF-8")?,
                    ),
                    _ => {
                        return Err(
                            format!("unknown fixture option: {}", arg.to_string_lossy()).into()
                        );
                    }
                }
            }
            let output = std::path::absolute(output.ok_or("fixture requires --output PATH")?)?;
            fixture::build_fixture(root(), &output, &clang, &definitions)?;
            println!("{}", output.display());
            Ok(())
        }
        Some("--help" | "-h" | "help") => {
            help();
            Ok(())
        }
        _ => Err(format!(
            "unknown task: {}; use cargo xtask --help",
            task.to_string_lossy()
        )
        .into()),
    }
}

fn help() {
    println!(
        "cargo xtask bindings [--check]\ncargo xtask update vMAJOR.MINOR.PATCH\ncargo xtask fixture --output PATH [--clang PATH] [--define NAME[=VALUE]]..."
    );
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("xtask: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Make a temporary repository that contains only the vendored files.
///
/// Keep the lock until the end of the test: a process can have only one instance of libclang.
#[cfg(test)]
fn test_root() -> (tempfile::TempDir, std::sync::MutexGuard<'static, ()>) {
    static CLANG: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let lock = CLANG
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let temp = tempfile::tempdir().unwrap();
    for path in [
        "crates/cuopt-sys/vendor",
        "crates/cuopt-sys/src",
        "crates/cuopt-rs/src/tests",
        "crates/cuopt-sys/tests/fixtures",
    ] {
        std::fs::create_dir_all(temp.path().join(path)).unwrap();
    }
    let vendor = "crates/cuopt-sys/vendor";
    for name in fixture::HEADERS
        .map(fixture::file_name)
        .into_iter()
        .chain(["VERSION"])
    {
        std::fs::copy(
            root().join(vendor).join(name),
            temp.path().join(vendor).join(name),
        )
        .unwrap();
    }
    (temp, lock)
}
