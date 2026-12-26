#![cfg(feature = "runtime-loading")]
mod support;
use cuopt_sys::{Library, LoadError};

#[test]
fn missing_library_is_an_open_error() {
    // SAFETY: a nonexistent path cannot execute foreign initializers.
    let result = unsafe { Library::open("/nonexistent/cuopt-rs-test-library.so") };
    assert!(matches!(result, Err(LoadError::Open(_))));
}

#[test]
fn resolves_every_symbol_and_reports_missing_symbol_by_name() {
    let path = support::fixture(&[]);

    // SAFETY: the fixture is generated from the pinned headers and owned by this test.
    let library = unsafe { Library::open(&path) }.unwrap();
    assert_eq!(cuopt_sys::FUNCTION_COUNT, 63);

    // SAFETY: library remains alive and these fixed-width probes take no pointers.
    unsafe {
        assert_eq!((library.api().cuOptGetIntSize)(), 4);
        assert_eq!((library.api().cuOptGetFloatSize)(), 8);
    }
    let missing = support::fixture(&["OMIT_SOLVE"]);

    // SAFETY: generated test fixture with one deliberately omitted symbol.
    let result = unsafe { Library::open(&missing) };
    assert!(matches!(
        result,
        Err(LoadError::Symbol {
            name: "cuOptSolve",
            ..
        })
    ));
}

#[test]
fn fixed_width_probes_work_even_for_an_incompatible_numeric_abi() {
    let path = support::fixture(&["TEST_INT_BYTES=8", "TEST_FLOAT_BYTES=4"]);
    // SAFETY: generated fixture; only its fixed-width, pointer-free probes are called.

    let library = unsafe { Library::open(path) }.unwrap();
    // SAFETY: library owner remains live throughout calls.
    unsafe {
        assert_eq!((library.api().cuOptGetIntSize)(), 8);
        assert_eq!((library.api().cuOptGetFloatSize)(), 4);
    }
}
