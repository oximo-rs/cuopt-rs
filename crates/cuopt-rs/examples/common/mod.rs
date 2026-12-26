//! Shared cuOpt context setup for the crate's examples.

pub fn context() -> cuopt_rs::Result<cuopt_rs::CuOpt> {
    #[cfg(feature = "runtime-loading")]
    {
        let path = std::env::var_os("CUOPT_LIBRARY_PATH").ok_or_else(|| {
            cuopt_rs::Error::InvalidInput(
                "set CUOPT_LIBRARY_PATH to a trusted libcuopt_mathopt.so".into(),
            )
        })?;

        // SAFETY: running this example requires selecting an installed, trusted NVIDIA library.
        unsafe { cuopt_rs::CuOpt::load(path) }
    }

    #[cfg(all(feature = "linked", not(feature = "runtime-loading")))]
    {
        cuopt_rs::CuOpt::new()
    }

    #[cfg(not(any(feature = "linked", feature = "runtime-loading")))]
    {
        Err(cuopt_rs::Error::InvalidInput(
            "enable linked or runtime-loading".into(),
        ))
    }
}
