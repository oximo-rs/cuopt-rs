//! Error types and helpers for validating inputs and reporting native failures.

use std::{ffi::NulError, fmt};

/// A wrapper validation, loading, callback, or native API failure.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    InvalidInput(String),
    /// The solution does not contain this result. The text gives the reason.
    Unavailable(String),
    Api {
        operation: &'static str,
        code: i32,
        message: Option<String>,
    },
    IncompatibleAbi {
        integer_bytes: i8,
        float_bytes: i8,
    },
    IncompatibleVersion(crate::Version),
    NullHandle(&'static str),
    CrossContext,
    ReentrantCall,
    Callback(CallbackError),
    Io(std::io::Error),
    UnsupportedPlatform,
    #[cfg(feature = "runtime-loading")]
    Load(crate::sys::LoadError),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Application errors returned from solver callbacks, preserving their type and source.
pub type CallbackResult<T> =
    std::result::Result<T, Box<dyn std::error::Error + Send + Sync + 'static>>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(s) => write!(f, "invalid input: {s}"),
            Self::Unavailable(s) => write!(f, "result not available: {s}"),
            Self::Api {
                operation,
                code,
                message,
            } => {
                write!(f, "{operation} returned cuOpt status {code}")?;
                if let Some(message) = message {
                    write!(f, ": {message}")?;
                }
                Ok(())
            }
            Self::IncompatibleAbi {
                integer_bytes,
                float_bytes,
            } => write!(
                f,
                "cuOpt ABI uses {integer_bytes}-byte integers and {float_bytes}-byte floats; expected 4 and 8"
            ),
            Self::IncompatibleVersion(v) => {
                write!(f, "cuOpt {v} is incompatible; expected 26.10.x")
            }
            Self::NullHandle(operation) => {
                write!(f, "{operation} succeeded without returning a handle")
            }
            Self::CrossContext => f.write_str("objects belong to different cuOpt contexts"),
            Self::ReentrantCall => f.write_str("cuOpt cannot be called from a solver callback"),
            Self::Callback(s) => write!(f, "solver callback failed: {s}"),
            Self::Io(e) => write!(f, "problem file I/O failed: {e}"),
            Self::UnsupportedPlatform => f.write_str("native cuOpt execution requires Linux/WSL2"),
            #[cfg(feature = "runtime-loading")]
            Self::Load(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Callback(e) => Some(e),
            Self::Io(e) => Some(e),
            #[cfg(feature = "runtime-loading")]
            Self::Load(e) => Some(e),
            _ => None,
        }
    }
}

impl From<NulError> for Error {
    fn from(_: NulError) -> Self {
        Self::InvalidInput("string contains an interior NUL".into())
    }
}
impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

pub(crate) fn check(operation: &'static str, code: i32) -> Result<()> {
    if code == crate::sys::CUOPT_SUCCESS {
        Ok(())
    } else {
        Err(Error::Api {
            operation,
            code,
            message: None,
        })
    }
}

pub(crate) fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidInput(message.into())
}

pub(crate) fn count(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| invalid("dimension or nonzero count exceeds i32::MAX"))
}

pub(crate) fn size(value: i32) -> Result<usize> {
    usize::try_from(value).map_err(|_| invalid("native library returned a negative dimension"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallbackKind {
    Log,
    Incumbent,
    MipCandidate,
}

#[derive(Debug)]
#[non_exhaustive]
pub enum CallbackError {
    Panic {
        kind: CallbackKind,
        message: String,
    },
    User {
        kind: CallbackKind,
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },
    InvalidData {
        kind: CallbackKind,
        message: &'static str,
    },
}
impl CallbackError {
    pub fn kind(&self) -> CallbackKind {
        match self {
            Self::Panic { kind, .. } | Self::User { kind, .. } | Self::InvalidData { kind, .. } => {
                *kind
            }
        }
    }
}
impl fmt::Display for CallbackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Panic { kind, message } => write!(f, "{kind:?} callback panicked: {message}"),
            Self::User { kind, source } => write!(f, "{kind:?} callback failed: {source}"),
            Self::InvalidData { kind, message } => write!(f, "{kind:?} callback: {message}"),
        }
    }
}
impl std::error::Error for CallbackError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::User { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}
