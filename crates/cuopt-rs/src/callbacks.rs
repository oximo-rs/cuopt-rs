//! Safe adapters between native solver callbacks and Rust user callbacks.

use crate::{CallbackError, CallbackKind, CallbackResult, backend::CallbackGuard};
use std::{
    ffi::{CStr, c_char, c_void},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Mutex, MutexGuard},
};

/// An incumbent borrowed only for the duration of an observation callback.
pub struct Incumbent<'a> {
    pub values: &'a [f64],
    pub objective: f64,
    pub bound: f64,
}

/// Initialized reusable candidate storage in original variable order.
/// Fill every value and return Some(objective) to submit, or None to skip.
pub struct MipCandidate<'a> {
    pub values: &'a mut [f64],
    pub bound: f64,
}

pub(crate) type LogFn = Box<dyn FnMut(&str) -> CallbackResult<()> + Send>;
pub(crate) type IncumbentFn = Box<dyn for<'a> FnMut(Incumbent<'a>) -> CallbackResult<()> + Send>;
pub(crate) type InjectFn =
    Box<dyn for<'a> FnMut(MipCandidate<'a>) -> CallbackResult<Option<f64>> + Send>;

#[derive(Default)]
pub(crate) struct State {
    pub log: Option<LogFn>,
    pub incumbent: Option<IncumbentFn>,
    pub inject: Option<InjectFn>,
    pub variables: usize,
    pub candidate_values: Vec<f64>,
    pub failed: Option<CallbackError>,
}

pub(crate) fn lock(state: &Mutex<State>) -> MutexGuard<'_, State> {
    state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn invoke(
    user: *mut c_void,
    kind: CallbackKind,
    action: impl FnOnce(&mut State) -> CallbackResult<()>,
) {
    if user.is_null() {
        return;
    }

    // SAFETY: registration retains a stable Mutex<State> through native teardown.
    let state = unsafe { &*user.cast::<Mutex<State>>() };
    let _guard = CallbackGuard::enter();
    let mut state = lock(state);
    if state.failed.is_some() {
        return;
    }
    match catch_unwind(AssertUnwindSafe(|| action(&mut state))) {
        Ok(Ok(())) => {}
        Ok(Err(source)) => state.failed = Some(CallbackError::User { kind, source }),
        Err(payload) => {
            let message = match payload.downcast::<String>() {
                Ok(message) => *message,
                Err(payload) => match payload.downcast::<&'static str>() {
                    Ok(message) => (*message).to_owned(),
                    Err(payload) => {
                        // Arbitrary panic payload destructors must not unwind into C.
                        std::mem::forget(payload);
                        "panic with a non-string payload".into()
                    }
                },
            };
            state.failed = Some(CallbackError::Panic { kind, message });
        }
    }
}
fn invalid(state: &mut State, kind: CallbackKind, message: &'static str) {
    state.failed = Some(CallbackError::InvalidData { kind, message });
}

pub(crate) unsafe extern "C" fn log(message: *const c_char, user: *mut c_void) {
    invoke(user, CallbackKind::Log, |state| {
        if message.is_null() {
            invalid(state, CallbackKind::Log, "null log message");
            return Ok(());
        }

        // SAFETY: cuOpt supplies a NUL-terminated message valid throughout this callback.
        let message = unsafe { CStr::from_ptr(message) }.to_string_lossy();
        if let Some(callback) = &mut state.log {
            callback(&message)?;
        }
        Ok(())
    });
}

pub(crate) unsafe extern "C" fn incumbent(
    values: *const f64,
    objective: *const f64,
    bound: *const f64,
    user: *mut c_void,
) {
    invoke(user, CallbackKind::Incumbent, |state| {
        if values.is_null() || objective.is_null() || bound.is_null() {
            invalid(
                state,
                CallbackKind::Incumbent,
                "null incumbent callback buffer",
            );
            return Ok(());
        }

        // SAFETY: native buffers contain the original variable count and live through the callback.
        let snapshot = unsafe {
            Incumbent {
                values: std::slice::from_raw_parts(values, state.variables),
                objective: *objective,
                bound: *bound,
            }
        };
        if let Some(callback) = &mut state.incumbent {
            callback(snapshot)?;
        }

        Ok(())
    });
}

pub(crate) unsafe extern "C" fn inject(
    values: *mut f64,
    objective: *mut f64,
    bound: *const f64,
    user: *mut c_void,
) {
    invoke(user, CallbackKind::MipCandidate, |state| {
        if values.is_null() || objective.is_null() || bound.is_null() {
            invalid(
                state,
                CallbackKind::MipCandidate,
                "null injection callback buffer",
            );
            return Ok(());
        }
        let Some(callback) = &mut state.inject else {
            return Ok(());
        };
        state.candidate_values.fill(f64::NAN);

        // SAFETY: cuOpt supplies a readable scalar bound for this invocation.
        let bound = unsafe { *bound };
        if let Some(candidate_objective) = callback(MipCandidate {
            values: &mut state.candidate_values,
            bound,
        })? {
            if !candidate_objective.is_finite()
                || state.candidate_values.iter().any(|v| !v.is_finite())
            {
                invalid(
                    state,
                    CallbackKind::MipCandidate,
                    "injected solution has missing or nonfinite values",
                );
                return Ok(());
            }

            // SAFETY: native output contains variables entries; initialized Rust storage has that length.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    state.candidate_values.as_ptr(),
                    values,
                    state.variables,
                );
                *objective = candidate_objective;
            }
        }

        Ok(())
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc, Barrier,
        atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn a_panicking_callback_disables_waiting_callbacks_before_unlocking() {
        let state = Arc::new(Mutex::new(State::default()));
        let barrier = Arc::new(Barrier::new(2));
        let calls = Arc::new(AtomicUsize::new(0));
        let callback_calls = calls.clone();
        let callback_barrier = barrier.clone();
        state.lock().unwrap().log = Some(Box::new(move |_| {
            if callback_calls.fetch_add(1, Ordering::SeqCst) == 0 {
                callback_barrier.wait();
                std::panic::panic_any("x".repeat(8 * 1024 * 1024));
            }
            Ok(())
        }));
        std::thread::scope(|scope| {
            let first = state.clone();
            scope.spawn(move || {
                // SAFETY: the shared state is retained until both scoped invocations finish.
                unsafe {
                    log(c"first".as_ptr(), Arc::as_ptr(&first).cast_mut().cast());
                }
            });
            let second = state.clone();
            scope.spawn(move || {
                barrier.wait();
                // SAFETY: the shared state is retained until both scoped invocations finish.
                unsafe {
                    log(c"second".as_ptr(), Arc::as_ptr(&second).cast_mut().cast());
                }
            });
        });
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(matches!(
            lock(&state).failed.as_ref(),
            Some(CallbackError::Panic {
                kind: CallbackKind::Log,
                ..
            })
        ));
        assert!(!state.is_poisoned());
    }
}
