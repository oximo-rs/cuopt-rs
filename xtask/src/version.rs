use crate::Result;
use std::{fmt, fs, path::Path, str::FromStr};

const FILE: &str = "crates/cuopt-sys/vendor/VERSION";

/// The cuOpt release of the vendored headers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Version {
    /// The text of the release, with its initial zeros: `26.08.00`.
    text: String,
    pub major: i32,
    pub minor: i32,
}

impl Version {
    pub fn read(root: &Path) -> Result<Self> {
        let path = root.join(FILE);
        fs::read_to_string(&path)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?
            .trim()
            .parse()
    }

    pub fn write(&self, root: &Path) -> Result<()> {
        Ok(fs::write(root.join(FILE), format!("{self}\n"))?)
    }
}

impl FromStr for Version {
    type Err = Box<dyn std::error::Error>;

    fn from_str(text: &str) -> Result<Self> {
        let parts: Vec<_> = text.split('.').collect();
        let [major, minor, patch] = parts[..] else {
            return Err(invalid(text));
        };
        // NVIDIA always writes two digits. A different text is not the name of a release.
        if [major, minor, patch]
            .iter()
            .any(|part| part.len() != 2 || !part.bytes().all(|byte| byte.is_ascii_digit()))
        {
            return Err(invalid(text));
        }
        Ok(Self {
            text: text.to_owned(),
            major: major.parse()?,
            minor: minor.parse()?,
        })
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

fn invalid(text: &str) -> Box<dyn std::error::Error> {
    format!("{text:?} is not a cuOpt release; use the format 26.10.00").into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_numbers_and_keeps_the_text() {
        let version: Version = "26.08.01".parse().unwrap();
        assert_eq!((version.major, version.minor), (26, 8));
        assert_eq!(version.to_string(), "26.08.01");
    }

    #[test]
    fn refuses_a_text_that_is_not_a_release() {
        for text in [
            "",
            "26.10",
            "26.10.0",
            "26.10.00.00",
            "26.12.00a",
            "v26.10.00",
            "26.+1.00",
            "26.10.00/../main",
            "main",
        ] {
            assert!(text.parse::<Version>().is_err(), "accepted {text:?}");
        }
    }
}
