//! Raw cuOpt 26.10 bindings. Every native call is unsafe; see the vendored C headers.
//!
//! `linked` links to `libcuopt_mathopt.so` on Linux. `runtime-loading` independently
//! provides `Library`, allowing builds without a cuOpt installation. With neither
//! feature, only ABI types, constants, and function-table definitions are available.
#![allow(non_camel_case_types, non_snake_case)]

mod generated;
pub use generated::*;

/// Errors locating or resolving a native library.
#[cfg(feature = "runtime-loading")]
#[derive(Debug)]
pub enum LoadError {
    /// The operating system could not open the library or one of its dependencies.
    Open(libloading::Error),
    /// A required cuOpt symbol was absent.
    Symbol {
        name: &'static str,
        source: libloading::Error,
    },
}

#[cfg(feature = "runtime-loading")]
impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Open(e) => write!(f, "cannot load cuOpt: {e}"),
            Self::Symbol { name, source } => write!(f, "missing cuOpt symbol {name}: {source}"),
        }
    }
}

#[cfg(feature = "runtime-loading")]
impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Open(e) | Self::Symbol { source: e, .. } => Some(e),
        }
    }
}

/// Owns an open library. Copied function pointers must not outlive this owner.
#[cfg(feature = "runtime-loading")]
pub struct Library {
    api: Api,
    _library: libloading::Library,
}

#[cfg(feature = "runtime-loading")]
impl Library {
    /// Load all symbols from a caller-selected library.
    ///
    /// # Safety
    /// The library must implement the pinned C ABI.
    /// Its initialization and finalization routines must be safe to execute.
    /// Keep this owner alive while using any copied function pointers or native objects.
    pub unsafe fn open(path: impl AsRef<std::ffi::OsStr>) -> Result<Self, LoadError> {
        // SAFETY: the caller guarantees library provenance and initialization safety.
        let library =
            unsafe { libloading::Library::new(path.as_ref()) }.map_err(LoadError::Open)?;

        // SAFETY: the caller guarantees these symbols implement the declared ABI.
        let api = unsafe { Api::load(&library) }?;
        Ok(Self {
            api,
            _library: library,
        })
    }

    /// Function pointers, valid while this library remains open.
    pub fn api(&self) -> &Api {
        &self.api
    }
}
