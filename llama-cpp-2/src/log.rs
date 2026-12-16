use std::cell::RefCell;
use std::ffi::CStr;
use std::ptr::null_mut;
use std::thread::LocalKey;
use std::{borrow::Borrow, ptr::null};

use llama_cpp_sys_2::{ggml_log_level, GGML_LOG_LEVEL_NONE};
use tracing_core::{callsite, field, identify_callsite, Interest, Kind, Metadata};

/// # Safety
///
/// Must not be called concurrently with any other llama.cpp function.
pub(crate) unsafe fn init(disabled: bool) {
    if disabled {
        // Set a no-op logging callback. This is different from passing `None`
        // as the callback, which would default to logging to stderr.
        //
        // SAFETY: The logger function is correct, doesn't use the data
        // parameter (so it's fine to pass NULL there).
        //
        // Caller upholds that nothing is concurrently accessing the logger.
        unsafe {
            llama_cpp_sys_2::llama_log_set(Some(log_disabled), null_mut());
            #[cfg(feature = "mtmd")]
            llama_cpp_sys_2::mtmd_helper_log_set(Some(log_disabled), null_mut());
            llama_cpp_sys_2::ggml_log_set(Some(log_disabled), null_mut());
        }
        return;
    }

    // SAFETY: The logger function is correct, and doesn't use the data
    // parameter (so it's fine to pass NULL there).
    //
    // Caller upholds that nothing is concurrently accessing the logger.
    unsafe {
        llama_cpp_sys_2::llama_log_set(Some(llama_logs_to_tracing), null_mut());

        // There is both `mtmd_log_set` and `mtmd_helper_log_set`. We use the
        // helper, since we don't particularly want to differentiate these
        // two, and the helper calls the normal `mtmd_log_set` as well.
        #[cfg(feature = "mtmd")]
        llama_cpp_sys_2::mtmd_helper_log_set(Some(mtmd_logs_to_tracing), null_mut());

        // GGML has to be set after llama since setting llama logs sets ggml logs as well.
        llama_cpp_sys_2::ggml_log_set(Some(ggml_logs_to_tracing), null_mut());
    }
}

extern "C" fn log_disabled(
    _level: llama_cpp_sys_2::ggml_log_level,
    _text: *const ::std::os::raw::c_char,
    _data: *mut ::std::os::raw::c_void,
) {
    // Intentionally a no-op
}

// We set up separate and thread-scoped log states for each backend to make
// sure that CONT logs between them don't interfere with each other.
//
// In other words, if llama.cpp emits a log without a trailing newline and
// calls a GGML function, or there's two llama.cpp functions running
// concurrently, the logs won't be weirdly intermixed and instead the
// llama.cpp logs will CONT previous llama.cpp logs and GGML logs will CONT
// previous ggml logs.
thread_local! {
    static LLAMA_STATE: RefCell<State> = const { RefCell::new(State::new(Module::LlamaCpp)) };
    #[allow(unused)]
    static MTMD_STATE: RefCell<State> = const { RefCell::new(State::new(Module::Mtmd)) };
    static GGML_STATE: RefCell<State> = const { RefCell::new(State::new(Module::GGML)) };
}

extern "C" fn llama_logs_to_tracing(
    level: llama_cpp_sys_2::ggml_log_level,
    text: *const ::std::os::raw::c_char,
    _data: *mut ::std::os::raw::c_void,
) {
    LLAMA_STATE.with_borrow_mut(|state| state.emit(level, text));
}

extern "C" fn mtmd_logs_to_tracing(
    level: llama_cpp_sys_2::ggml_log_level,
    text: *const ::std::os::raw::c_char,
    _data: *mut ::std::os::raw::c_void,
) {
    MTMD_STATE.with_borrow_mut(|state| state.emit(level, text));
}

extern "C" fn ggml_logs_to_tracing(
    level: llama_cpp_sys_2::ggml_log_level,
    text: *const ::std::os::raw::c_char,
    _data: *mut ::std::os::raw::c_void,
) {
    GGML_STATE.with_borrow_mut(|state| state.emit(level, text));
}

static FIELD_NAMES: &[&str] = &["message", "module"];

struct OverridableFields {
    message: tracing::field::Field,
    target: tracing::field::Field,
}

macro_rules! log_cs {
    ($level:expr, $cs:ident, $meta:ident, $fields:ident, $ty:ident) => {
        struct $ty;
        static $cs: $ty = $ty;
        static $meta: Metadata<'static> = Metadata::new(
            "log event",
            "llama-cpp-2",
            $level,
            ::core::option::Option::None,
            ::core::option::Option::None,
            ::core::option::Option::None,
            field::FieldSet::new(FIELD_NAMES, identify_callsite!(&$cs)),
            Kind::EVENT,
        );
        static $fields: std::sync::LazyLock<OverridableFields> = std::sync::LazyLock::new(|| {
            let fields = $meta.fields();
            OverridableFields {
                message: fields.field("message").unwrap(),
                target: fields.field("module").unwrap(),
            }
        });

        impl callsite::Callsite for $ty {
            fn set_interest(&self, _: Interest) {}
            fn metadata(&self) -> &'static Metadata<'static> {
                &$meta
            }
        }
    };
}
log_cs!(
    tracing_core::Level::DEBUG,
    DEBUG_CS,
    DEBUG_META,
    DEBUG_FIELDS,
    DebugCallsite
);
log_cs!(
    tracing_core::Level::INFO,
    INFO_CS,
    INFO_META,
    INFO_FIELDS,
    InfoCallsite
);
log_cs!(
    tracing_core::Level::WARN,
    WARN_CS,
    WARN_META,
    WARN_FIELDS,
    WarnCallsite
);
log_cs!(
    tracing_core::Level::ERROR,
    ERROR_CS,
    ERROR_META,
    ERROR_FIELDS,
    ErrorCallsite
);

#[derive(Clone, Copy)]
enum Module {
    GGML,
    LlamaCpp,
    /// Multimodal
    Mtmd,
}

impl Module {
    const fn name(&self) -> &'static str {
        match self {
            Module::GGML => "ggml",
            Module::LlamaCpp => "llama.cpp",
            Module::Mtmd => "mtmd",
        }
    }
}

fn meta_for_level(
    level: llama_cpp_sys_2::ggml_log_level,
) -> (&'static Metadata<'static>, &'static OverridableFields) {
    match level {
        llama_cpp_sys_2::GGML_LOG_LEVEL_DEBUG => (&DEBUG_META, &DEBUG_FIELDS),
        llama_cpp_sys_2::GGML_LOG_LEVEL_INFO => (&INFO_META, &INFO_FIELDS),
        llama_cpp_sys_2::GGML_LOG_LEVEL_WARN => (&WARN_META, &WARN_FIELDS),
        llama_cpp_sys_2::GGML_LOG_LEVEL_ERROR => (&ERROR_META, &ERROR_FIELDS),
        _ => {
            unreachable!("Illegal log level to be called here")
        }
    }
}

struct State {
    module: Module,
    buffered: Option<(llama_cpp_sys_2::ggml_log_level, String)>,
    previous_level: ggml_log_level,
    is_buffering: bool,
}

impl State {
    const fn new(module: Module) -> Self {
        Self {
            module,
            buffered: None,
            previous_level: GGML_LOG_LEVEL_NONE,
            is_buffering: false,
        }
    }

    fn emit(&mut self, level: llama_cpp_sys_2::ggml_log_level, text: *const std::os::raw::c_char) {
        // If the log level is disabled, we can just return early
        if !self.is_enabled_for_level(level) {
            self.update_previous_level_for_disabled_log(level);
            return;
        }

        // SAFETY: The text is guaranteed to be a valid C string for the duration
        // of this function.
        let text = unsafe { CStr::from_ptr(text) };

        let text = text.to_string_lossy();
        let text: &str = text.borrow();

        // As best I can tell llama.cpp / ggml require all log format strings at call sites to have the '\n'.
        // If it's missing, it means that you expect more logs via CONT (or there's a typo in the codebase). To
        // distinguish typo from intentional support for CONT, we have to buffer until the next message comes in
        // to know how to flush it.

        if level == llama_cpp_sys_2::GGML_LOG_LEVEL_CONT {
            self.cont_buffered_log(text);
        } else if text.ends_with('\n') {
            self.emit_non_cont_line(level, text);
        } else {
            self.buffer_non_cont(level, text);
        }
    }

    fn generate_log(target: Module, level: llama_cpp_sys_2::ggml_log_level, text: &str) {
        // Annoying but tracing requires that the provided target name is a string literal and
        // even &'static str isn't enough so we have to duplicate the generation AND we can't even
        // extract the interrior module within llama.cpp/ggml to be able to propagate it forward.
        // This happens because the target is part of a static variable injected by the macro that's
        // initialized with said target.

        let (module, text) = text
            .char_indices()
            .take_while(|(_, c)| c.is_ascii_lowercase() || *c == '_')
            .last()
            .and_then(|(pos, _)| {
                let next_two = text.get(pos + 1..pos + 3);
                if next_two == Some(": ") {
                    let (sub_module, text) = text.split_at(pos + 1);
                    let text = text.split_at(2).1;
                    Some((Some(format!("{}::{sub_module}", target.name())), text))
                } else {
                    None
                }
            })
            .unwrap_or((None, text));

        let (meta, fields) = meta_for_level(level);

        tracing::dispatcher::get_default(|dispatcher| {
            dispatcher.event(&tracing::Event::new(
                meta,
                &meta.fields().value_set(&[
                    (&fields.message, Some(&text as &dyn tracing::field::Value)),
                    (
                        &fields.target,
                        module.as_ref().map(|s| s as &dyn tracing::field::Value),
                    ),
                ]),
            ));
        });
    }

    /// Append more text to the previously buffered log. The text may or may not end with a newline.
    fn cont_buffered_log(&mut self, text: &str) {
        if let Some((previous_log_level, mut buffer)) = self.buffered.take() {
            buffer.push_str(text);
            if buffer.ends_with('\n') {
                self.is_buffering = false;
                Self::generate_log(self.module, previous_log_level, buffer.as_str());
            } else {
                self.buffered = Some((previous_log_level, buffer));
            }
        } else {
            tracing::warn!(
                inferred_level = self.previous_level,
                text = text,
                origin = "crate",
                "llma.cpp sent out a CONT log without any previously buffered message"
            );
            self.buffered = Some((self.previous_level, text.to_string()));
        }
    }

    /// Start buffering a message. Not the CONT log level and text is missing a newline.
    fn buffer_non_cont(&mut self, level: llama_cpp_sys_2::ggml_log_level, text: &str) {
        debug_assert!(!text.ends_with('\n'));
        debug_assert_ne!(level, llama_cpp_sys_2::GGML_LOG_LEVEL_CONT);

        if let Some((previous_log_level, buffer)) = self.buffered.replace((level, text.to_string()))
        {
            tracing::warn!(
                level = previous_log_level,
                text = &buffer,
                origin = "crate",
                "Message buffered unnnecessarily due to missing newline and not followed by a CONT"
            );
            Self::generate_log(self.module, previous_log_level, buffer.as_str())
        }

        self.is_buffering = true;
        self.previous_level = level;
    }

    // Emit a normal unbuffered log message (not the CONT log level and the text ends with a newline).
    fn emit_non_cont_line(&mut self, level: llama_cpp_sys_2::ggml_log_level, text: &str) {
        debug_assert!(text.ends_with('\n'));
        debug_assert_ne!(level, llama_cpp_sys_2::GGML_LOG_LEVEL_CONT);

        if self.is_buffering {
            if let Some((buf_level, buf_text)) = self.buffered.take() {
                // This warning indicates a bug within llama.cpp
                tracing::warn!(level = buf_level, text = buf_text, origin = "crate", "llama.cpp message buffered spuriously due to missing \\n and being followed by a non-CONT message!");
                Self::generate_log(self.module, buf_level, buf_text.as_str());
            }
            self.is_buffering = false;
        }

        self.previous_level = level;

        let (text, newline) = text.split_at(text.len() - 1);
        debug_assert_eq!(newline, "\n");

        match level {
            llama_cpp_sys_2::GGML_LOG_LEVEL_NONE => {
                // TODO: Support logging this to stdout directly via options?
                tracing::info!(no_log_level = true, text);
            }
            llama_cpp_sys_2::GGML_LOG_LEVEL_DEBUG
            | llama_cpp_sys_2::GGML_LOG_LEVEL_INFO
            | llama_cpp_sys_2::GGML_LOG_LEVEL_WARN
            | llama_cpp_sys_2::GGML_LOG_LEVEL_ERROR => Self::generate_log(self.module, level, text),
            llama_cpp_sys_2::GGML_LOG_LEVEL_CONT => unreachable!(),
            _ => {
                tracing::warn!(
                    level = level,
                    text = text,
                    origin = "crate",
                    "Unknown llama.cpp log level"
                )
            }
        }
    }

    fn update_previous_level_for_disabled_log(&mut self, level: llama_cpp_sys_2::ggml_log_level) {
        if level != llama_cpp_sys_2::GGML_LOG_LEVEL_CONT {
            self.previous_level = level;
        }
    }

    /// Checks whether the given log level is enabled by the current tracing subscriber.
    fn is_enabled_for_level(&self, level: llama_cpp_sys_2::ggml_log_level) -> bool {
        // CONT logs do not need to check if they are enabled.
        let level = if level == llama_cpp_sys_2::GGML_LOG_LEVEL_CONT {
            self.previous_level
        } else {
            level
        };
        let (meta, _) = meta_for_level(level);
        tracing::dispatcher::get_default(|dispatcher| dispatcher.enabled(meta))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use tracing::subscriber::DefaultGuard;
    use tracing_subscriber::util::SubscriberInitExt;

    use super::*;

    struct Logger {
        #[allow(unused)]
        guard: DefaultGuard,
        logs: Arc<Mutex<Vec<String>>>,
    }

    #[derive(Clone)]
    struct VecWriter(Arc<Mutex<Vec<String>>>);

    impl std::io::Write for VecWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let log_line = String::from_utf8(buf.to_vec()).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "Invalid UTF-8")
            })?;
            self.0.lock().unwrap().push(log_line);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn create_logger(max_level: tracing::Level) -> Logger {
        let logs = Arc::new(Mutex::new(vec![]));
        let writer = VecWriter(logs.clone());

        Logger {
            guard: tracing_subscriber::fmt()
                .with_max_level(max_level)
                .with_ansi(false)
                .without_time()
                .with_file(false)
                .with_line_number(false)
                .with_level(false)
                .with_target(false)
                .with_writer(move || writer.clone())
                .finish()
                .set_default(),
            logs,
        }
    }

    #[test]
    fn cont_disabled_log() {
        let logger = create_logger(tracing::Level::INFO);
        let mut log_state = Box::new(State::new(Module::LlamaCpp));

        log_state.emit(llama_cpp_sys_2::GGML_LOG_LEVEL_DEBUG, c"Hello ".as_ptr());
        log_state.emit(llama_cpp_sys_2::GGML_LOG_LEVEL_CONT, c"world\n".as_ptr());

        assert!(logger.logs.lock().unwrap().is_empty());

        log_state.emit(llama_cpp_sys_2::GGML_LOG_LEVEL_DEBUG, c"Hello ".as_ptr());
        log_state.emit(llama_cpp_sys_2::GGML_LOG_LEVEL_CONT, c"world".as_ptr());
        log_state.emit(llama_cpp_sys_2::GGML_LOG_LEVEL_CONT, c"\n".as_ptr());
    }

    #[test]
    fn cont_enabled_log() {
        let logger = create_logger(tracing::Level::INFO);
        let mut log_state = Box::new(State::new(Module::LlamaCpp));

        log_state.emit(llama_cpp_sys_2::GGML_LOG_LEVEL_INFO, c"Hello ".as_ptr());
        log_state.emit(llama_cpp_sys_2::GGML_LOG_LEVEL_CONT, c"world\n".as_ptr());

        // Not sure where the extra \n comes from.
        assert_eq!(*logger.logs.lock().unwrap(), vec!["Hello world\n\n"]);
    }
}
