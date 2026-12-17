use std::ffi::CStr;
use std::ptr::null_mut;

use tracing::{event, event_enabled, warn, Level};

/// Set a no-op logging callback. This is different from passing `None`
/// as the callback, which would default to logging to stderr.
///
/// # Safety
///
/// Must not be called concurrently with any other llama.cpp function.
pub(crate) unsafe fn init_void() {
    // SAFETY: The logger function is correct and doesn't use the data
    // parameter (so it's fine to pass NULL there).
    //
    // Caller upholds that nothing is concurrently accessing the logger.
    unsafe {
        llama_cpp_sys_2::llama_log_set(Some(log_disabled), null_mut());
        #[cfg(feature = "mtmd")]
        llama_cpp_sys_2::mtmd_helper_log_set(Some(log_disabled), null_mut());
        llama_cpp_sys_2::ggml_log_set(Some(log_disabled), null_mut());
    }
}

/// Set a logging callback that forwards to `tracing`.
///
/// # Safety
///
/// Must not be called concurrently with any other llama.cpp function.
pub(crate) unsafe fn init_tracing() {
    // SAFETY: The logger function is correct and doesn't use the data
    // parameter (so it's fine to pass NULL there).
    //
    // Caller upholds that nothing is concurrently accessing the logger.
    unsafe {
        llama_cpp_sys_2::llama_log_set(Some(logs_to_tracing::<Llama>), null_mut());

        // There is both `mtmd_log_set` and `mtmd_helper_log_set`. We use the
        // helper, since we don't particularly want to differentiate these
        // two, and the helper calls the normal `mtmd_log_set` as well.
        #[cfg(feature = "mtmd")]
        llama_cpp_sys_2::mtmd_helper_log_set(Some(logs_to_tracing::<Mtmd>), null_mut());

        // GGML has to be set after llama since setting llama logs sets ggml logs as well.
        llama_cpp_sys_2::ggml_log_set(Some(logs_to_tracing::<Ggml>), null_mut());
    }
}

extern "C" fn log_disabled(
    _level: llama_cpp_sys_2::ggml_log_level,
    _text: *const ::std::os::raw::c_char,
    _data: *mut ::std::os::raw::c_void,
) {
    // Intentionally a no-op
}

unsafe extern "C" fn logs_to_tracing<M: Module>(
    level: llama_cpp_sys_2::ggml_log_level,
    text: *const ::std::os::raw::c_char,
    _data: *mut ::std::os::raw::c_void,
) {
    let level = as_tracing_level(level);

    // If the log level is disabled, we can just return early.
    if !M::enabled(level) {
        return;
    }

    // SAFETY: The text is guaranteed to be a valid C string for the duration
    // of this function.
    let text = unsafe { CStr::from_ptr(text) };
    let text = text.to_string_lossy();

    // If there is only a single trailing newline in the string, trim it, it
    // doesn't make sense to pass to `tracing`.
    let text = text.strip_suffix('\n').unwrap_or(&text);

    // Emit the log event.
    M::event(level, text);
}

fn as_tracing_level(level: llama_cpp_sys_2::ggml_log_level) -> Level {
    match level {
        // Unsure what level to map this to, probably doesn't matter that
        // much since it shouldn't be emitted regardless.
        llama_cpp_sys_2::GGML_LOG_LEVEL_NONE => Level::WARN,

        // Map `DEBUG` and `TRACE` llama.cpp levels to `TRACE` and `DEBUG`
        // respectively. This is a bit un-intuitive, but llama.cpp/ggml
        // doesn't have the concept of trace-level logs, and it's desirable to
        // keep the `INFO` log level free for application-level crates to use.
        llama_cpp_sys_2::GGML_LOG_LEVEL_DEBUG => Level::TRACE,
        llama_cpp_sys_2::GGML_LOG_LEVEL_INFO => Level::DEBUG,

        llama_cpp_sys_2::GGML_LOG_LEVEL_WARN => Level::WARN,
        llama_cpp_sys_2::GGML_LOG_LEVEL_ERROR => Level::ERROR,

        // We don't really handle `CONT` logs, we just dumbly map it to
        // `trace!`. That's not _ideal_, but the other solution would be to
        // buffer it and only emit once we get a `\n`, and that's brittle,
        // affects all the other logs (which would have to be buffered too)
        // and doesn't really get you want you want anyhow.
        //
        // This is probably fine regardless, `CONT` logs are only used as a
        // kind of "progress reporting" mechanism (the text is often just ".")
        // at least after https://github.com/ggml-org/llama.cpp/pull/34915.
        //
        // TODO: Maybe support logging this to stdout directly via options?
        // Or otherwise marking that it's a `CONT` event?
        llama_cpp_sys_2::GGML_LOG_LEVEL_CONT => Level::TRACE,

        _ => {
            warn!(?level, "unknown log level");
            Level::WARN
        }
    }
}

/// The high-level module that a log entry can originate from.
///
/// This has to be handled generically since [`tracing`] doesn't support
/// dynamic `target`s or `level`s.
trait Module {
    /// Calls [`event_enabled!`] with the target set for the module.
    fn enabled(level: Level) -> bool;

    /// Calls [`event!`] with the target set for the module.
    fn event(level: Level, text: &str);
}

const NAME: &str = "llama.cpp log event";

struct Llama;

impl Module for Llama {
    fn enabled(level: Level) -> bool {
        match level {
            Level::TRACE => event_enabled!(target: "llama.cpp", Level::TRACE),
            Level::DEBUG => event_enabled!(target: "llama.cpp", Level::DEBUG),
            Level::INFO => event_enabled!(target: "llama.cpp", Level::INFO),
            Level::WARN => event_enabled!(target: "llama.cpp", Level::WARN),
            Level::ERROR => event_enabled!(target: "llama.cpp", Level::ERROR),
        }
    }

    fn event(level: Level, text: &str) {
        match level {
            Level::TRACE => event!(name: NAME, target: "llama.cpp", Level::TRACE, "{text}"),
            Level::DEBUG => event!(name: NAME, target: "llama.cpp", Level::DEBUG, "{text}"),
            Level::INFO => event!(name: NAME, target: "llama.cpp", Level::INFO, "{text}"),
            Level::WARN => event!(name: NAME, target: "llama.cpp", Level::WARN, "{text}"),
            Level::ERROR => event!(name: NAME, target: "llama.cpp", Level::ERROR, "{text}"),
        }
    }
}

#[cfg(feature = "mtmd")]
struct Mtmd;

#[cfg(feature = "mtmd")]
impl Module for Mtmd {
    fn enabled(level: Level) -> bool {
        match level {
            Level::TRACE => event_enabled!(target: "mtmd", Level::TRACE),
            Level::DEBUG => event_enabled!(target: "mtmd", Level::DEBUG),
            Level::INFO => event_enabled!(target: "mtmd", Level::INFO),
            Level::WARN => event_enabled!(target: "mtmd", Level::WARN),
            Level::ERROR => event_enabled!(target: "mtmd", Level::ERROR),
        }
    }

    fn event(level: Level, text: &str) {
        match level {
            Level::TRACE => event!(name: NAME, target: "mtmd", Level::TRACE, "{text}"),
            Level::DEBUG => event!(name: NAME, target: "mtmd", Level::DEBUG, "{text}"),
            Level::INFO => event!(name: NAME, target: "mtmd", Level::INFO, "{text}"),
            Level::WARN => event!(name: NAME, target: "mtmd", Level::WARN, "{text}"),
            Level::ERROR => event!(name: NAME, target: "mtmd", Level::ERROR, "{text}"),
        }
    }
}

struct Ggml;

impl Module for Ggml {
    fn enabled(level: Level) -> bool {
        match level {
            Level::TRACE => event_enabled!(target: "ggml", Level::TRACE),
            Level::DEBUG => event_enabled!(target: "ggml", Level::DEBUG),
            Level::INFO => event_enabled!(target: "ggml", Level::INFO),
            Level::WARN => event_enabled!(target: "ggml", Level::WARN),
            Level::ERROR => event_enabled!(target: "ggml", Level::ERROR),
        }
    }

    fn event(level: Level, text: &str) {
        match level {
            Level::TRACE => event!(name: NAME, target: "ggml", Level::TRACE, "{text}"),
            Level::DEBUG => event!(name: NAME, target: "ggml", Level::DEBUG, "{text}"),
            Level::INFO => event!(name: NAME, target: "ggml", Level::INFO, "{text}"),
            Level::WARN => event!(name: NAME, target: "ggml", Level::WARN, "{text}"),
            Level::ERROR => event!(name: NAME, target: "ggml", Level::ERROR, "{text}"),
        }
    }
}
