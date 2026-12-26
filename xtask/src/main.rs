mod bindings;
mod fixture;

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
        "cargo xtask bindings [--check]\ncargo xtask fixture --output PATH [--clang PATH] [--define NAME[=VALUE]]..."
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
