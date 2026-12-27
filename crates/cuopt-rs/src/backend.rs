//! Native backend selection, handle ownership, and deferred destruction.

#[cfg(any(feature = "linked", feature = "runtime-loading", test))]
use crate::native;
use crate::{Error, Result, error::check, sys};
use std::{
    cell::{Cell, RefCell},
    fmt,
    ptr::NonNull,
    rc::Rc,
};

thread_local! {
    static CALLBACK_DEPTH: Cell<usize> = const { Cell::new(0) };
    static DEFERRED_DROPS: RefCell<Vec<Handle>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn check_reentry() -> Result<()> {
    if CALLBACK_DEPTH.with(|depth| depth.get() != 0) {
        Err(Error::ReentrantCall)
    } else {
        Ok(())
    }
}

pub(crate) struct CallbackGuard;
impl CallbackGuard {
    pub fn enter() -> Self {
        CALLBACK_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self
    }
}
impl Drop for CallbackGuard {
    fn drop(&mut self) {
        CALLBACK_DEPTH.with(|depth| depth.set(depth.get() - 1));
    }
}

pub(crate) fn flush_drops() {
    if check_reentry().is_ok() {
        let pending = DEFERRED_DROPS.with(|drops| drops.take());
        drop(pending);
    }
}

/// Native library release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Version {
    pub major: i32,
    pub minor: i32,
    pub patch: i32,
}
impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

pub(crate) struct Backend {
    pub table: sys::Api,
    #[cfg(feature = "runtime-loading")]
    _library: Option<sys::Library>,
}
impl Backend {
    pub fn api(&self) -> Result<&sys::Api> {
        check_reentry()?;
        Ok(&self.table)
    }
}

/// A verified native library context.
#[derive(Clone)]
pub struct CuOpt {
    pub(crate) backend: Rc<Backend>,
    version: Version,
}

impl CuOpt {
    /// Use the library selected by the system linker.
    #[cfg(feature = "linked")]
    pub fn new() -> Result<Self> {
        #[cfg(target_os = "linux")]
        {
            Self::from_backend(Backend {
                table: sys::Api::linked(),
                #[cfg(feature = "runtime-loading")]
                _library: None,
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Error::UnsupportedPlatform)
        }
    }

    /// Load an explicit cuOpt shared object.
    ///
    /// # Safety
    /// The selected library and its dependencies must be trusted implementations of
    /// the cuOpt C API, with safe initialization/finalization routines.
    #[cfg(feature = "runtime-loading")]
    pub unsafe fn load(path: impl AsRef<std::ffi::OsStr>) -> Result<Self> {
        check_reentry()?;
        if !cfg!(target_os = "linux") {
            return Err(Error::UnsupportedPlatform);
        }

        // SAFETY: provenance and initialization requirements are delegated to the caller.
        let library = unsafe { sys::Library::open(path) }.map_err(Error::Load)?;
        let backend = Backend {
            table: *library.api(),
            _library: Some(library),
        };

        Self::from_backend(backend)
    }

    #[cfg(any(feature = "linked", feature = "runtime-loading", test))]
    fn from_backend(backend: Backend) -> Result<Self> {
        check_reentry()?;

        // These two probes return fixed-width int8_t and have no ABI-sized outputs.
        let integer_bytes = native!(backend, cuOptGetIntSize());
        let float_bytes = native!(backend, cuOptGetFloatSize());
        if integer_bytes != 4 || float_bytes != 8 {
            return Err(Error::IncompatibleAbi {
                integer_bytes,
                float_bytes,
            });
        }
        let mut version = Version {
            major: 0,
            minor: 0,
            patch: 0,
        };

        check(
            "cuOptGetVersion",
            native!(
                backend,
                cuOptGetVersion(&mut version.major, &mut version.minor, &mut version.patch)
            ),
        )?;
        if version.major != 26 || version.minor != 10 || version.patch < 0 {
            return Err(Error::IncompatibleVersion(version));
        }

        Ok(Self {
            backend: Rc::new(backend),
            version,
        })
    }

    pub fn version(&self) -> Version {
        self.version
    }

    #[cfg(test)]
    pub(crate) fn with_api(table: sys::Api) -> Result<Self> {
        Self::from_backend(Backend {
            table,
            #[cfg(feature = "runtime-loading")]
            _library: None,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Problem,
    Settings,
    Solution,
}

pub(crate) struct Handle {
    pub backend: Rc<Backend>,
    pub pointer: NonNull<std::ffi::c_void>,
    kind: Kind,
    keepalive: Vec<Box<dyn std::any::Any>>,
}
impl Handle {
    pub fn adopt(
        backend: Rc<Backend>,
        pointer: *mut std::ffi::c_void,
        kind: Kind,
        operation: &'static str,
        code: i32,
    ) -> Result<Self> {
        let handle = NonNull::new(pointer).map(|pointer| Self {
            backend,
            pointer,
            kind,
            keepalive: Vec::new(),
        });
        check(operation, code)?;
        handle.ok_or(Error::NullHandle(operation))
    }

    pub fn raw(&self) -> *mut std::ffi::c_void {
        self.pointer.as_ptr()
    }

    pub fn retain(&mut self, value: impl std::any::Any) {
        self.keepalive.push(Box::new(value));
    }
}
impl Drop for Handle {
    fn drop(&mut self) {
        if check_reentry().is_err() {
            // Defer destruction if a thread-local owner is dropped from a callback.
            DEFERRED_DROPS.with(|drops| {
                drops.borrow_mut().push(Self {
                    backend: self.backend.clone(),
                    pointer: self.pointer,
                    kind: self.kind,
                    keepalive: std::mem::take(&mut self.keepalive),
                })
            });
            return;
        }
        let api = &self.backend.table;
        let mut pointer = self.raw();

        // SAFETY: this is the exclusive owner of the live, matching native handle.
        unsafe {
            match self.kind {
                Kind::Problem => (api.cuOptDestroyProblem)(&mut pointer),
                Kind::Settings => (api.cuOptDestroySolverSettings)(&mut pointer),
                Kind::Solution => (api.cuOptDestroySolution)(&mut pointer),
            }
        }
    }
}

/// Reads a text from cuOpt. cuOpt cuts a text that is too long, thus try larger buffers.
pub(crate) fn read_text(
    operation: &'static str,
    read: impl Fn(*mut std::ffi::c_char, i32) -> Result<i32>,
) -> Result<String> {
    for capacity in [256, 4096, 65536, 1048576] {
        let mut bytes = vec![0x7f_u8; capacity];
        check(operation, read(bytes.as_mut_ptr().cast(), capacity as i32)?)?;
        if let Some(end) = bytes.iter().position(|&byte| byte == 0)
            && end < capacity - 1
        {
            return Ok(String::from_utf8_lossy(&bytes[..end]).into_owned());
        }
    }
    Err(crate::error::invalid(
        "a text from cuOpt is longer than 1 MiB",
    ))
}
