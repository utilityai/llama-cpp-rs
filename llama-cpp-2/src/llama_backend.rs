//! Representation of an initialized llama backend

use std::sync::atomic::{AtomicBool, Ordering};

use tracing::debug_span;

use crate::log;

/// A builder for [`LlamaBackend`].
///
/// This allows configuring logging and the NUMA strategy.
///
/// The default is for logs to be sent to `tracing`. Note that for these logs
/// to be visible anywhere, you have to install a `tracing` subscriber, such
/// as with `tracing_subscriber::fmt::init()`.
#[derive(Debug, Clone)]
#[must_use]
pub struct LlamaBackendBuilder {
    void_logging: bool,
    stderr_logging: bool,
    numa_strategy: NumaStrategy,
}

impl Default for LlamaBackendBuilder {
    #[inline]
    fn default() -> Self {
        Self {
            void_logging: false,
            stderr_logging: false,
            numa_strategy: NumaStrategy::DISABLED,
        }
    }
}

impl LlamaBackendBuilder {
    /// Whether to install a logging callback that does nothing.
    ///
    /// This can be used as a last resort if logging is found to have has a
    /// performance impact.
    ///
    /// Default is `false`.
    #[inline]
    pub fn with_void_logging(mut self, void_logging: bool) -> Self {
        self.void_logging = void_logging;
        self
    }

    /// Whether to use llama.cpp's default logging function, which just sends
    /// to `stderr`.
    ///
    /// Default is `false`.
    ///
    /// If both this and `void_logging` is set, the void logger takes
    /// precedence.
    #[inline]
    pub fn with_stderr_logging(mut self, stderr_logging: bool) -> Self {
        self.stderr_logging = stderr_logging;
        self
    }

    /// The NUMA strategy to pass to `llama_numa_init`.
    ///
    /// Default is [`NumaStrategy::DISABLED`].
    #[inline]
    pub fn with_numa_strategy(mut self, numa_strategy: NumaStrategy) -> Self {
        self.numa_strategy = numa_strategy;
        self
    }

    /// Initialize the global llama.cpp state.
    ///
    /// # Errors
    ///
    /// The backend can only be initialized once, which means that calling
    /// this function twice throws an error.
    pub fn init(self) -> Result<LlamaBackend, AlreadyInitializedError> {
        // Ensure initialization is only done once.
        static INITIALIZED: AtomicBool = AtomicBool::new(false);
        // TODO: Relax the ordering requirements here maybe?
        match INITIALIZED.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => {}
            Err(_) => return Err(AlreadyInitializedError(())),
        }

        let _span = debug_span!("llama_backend_init").entered();

        if self.void_logging {
            // SAFETY: We're not yet initialized, and all other functionality
            // require `LlamaBackend` (which we haven't yet given out), so we
            // know that nothing else is running concurrently.
            unsafe { log::init_void() };
        } else if self.stderr_logging {
            // Intentionally don't do anything here.
        } else {
            // Default to tracing.
            // SAFETY: Same as above.
            unsafe { log::init_tracing() };
        }

        // SAFETY: This is done once, before anything else has a chance to
        // start accessing the global variables.
        unsafe { llama_cpp_sys_2::llama_backend_init() };

        // SAFETY: Done right after `llama_backend_init`.
        unsafe { llama_cpp_sys_2::llama_numa_init(self.numa_strategy.into()) };

        Ok(LlamaBackend { _priv: () })
    }
}

/// Representation of an initialized llama backend.
///
/// This is required as a parameter for most llama functions as the backend
/// must be initialized before any llama functions are called.
///
/// This type is proof of said initialization.
///
/// # Examples
///
/// Construct a backend behind a [`LazyLock`][std::sync::LazyLock]:
///
/// ```
/// use std::sync::LazyLock;
/// use llama_cpp_2::llama_backend::LlamaBackend;
/// use llama_cpp_2::model::LlamaModel;
/// use llama_cpp_2::model::params::LlamaModelParams;
///
/// const BACKEND: LazyLock<LlamaBackend> = LazyLock::new(|| {
///     // Configure the global backend, for example by disabling logging.
///     LlamaBackend::builder().with_void_logging(true).init().unwrap()
/// });
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> { // Needed for process separation
/// # let backend = &*BACKEND;
/// # if false {
/// // Construct models etc. from the global now-initialized backend.
/// let model = LlamaModel::load_from_file(&BACKEND, "./model.gguf", &LlamaModelParams::default())?;
/// # }
/// # Ok(())
/// # }
/// ```
///
/// Initializing twice gives an error, as that would be unsound.
///
/// ```
/// use llama_cpp_2::llama_backend::LlamaBackend;
///
/// # fn main() { // Needed for process separation
/// // First time succeeds.
/// assert!(LlamaBackend::init().is_ok());
///
/// // The second time throws an error.
/// assert!(LlamaBackend::init().is_err());
/// # }
/// ```
#[derive(Eq, PartialEq, Debug)]
pub struct LlamaBackend {
    _priv: (),
}

impl LlamaBackend {
    /// A convenience function for initializing the backend.
    ///
    /// # Errors
    ///
    /// The backend can only be initialized once, which means that calling
    /// this function twice throws an error.
    pub fn init() -> Result<Self, AlreadyInitializedError> {
        Self::builder().init()
    }

    /// Construct a [`LlamaBackendBuilder`] which can be used for configuring
    /// the initialization of the backend.
    pub fn builder() -> LlamaBackendBuilder {
        LlamaBackendBuilder::default()
    }

    /// Was the code built for a GPU backend & is a supported one available.
    pub fn supports_gpu_offload(&self) -> bool {
        unsafe { llama_cpp_sys_2::llama_supports_gpu_offload() }
    }

    /// Does this platform support loading the model via mmap.
    pub fn supports_mmap(&self) -> bool {
        unsafe { llama_cpp_sys_2::llama_supports_mmap() }
    }

    /// Does this platform support locking the model in RAM.
    pub fn supports_mlock(&self) -> bool {
        unsafe { llama_cpp_sys_2::llama_supports_mlock() }
    }
}

/// The backend was already initialized.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("the backend was already initialized")]
pub struct AlreadyInitializedError(());

/// A rusty wrapper around `ggml_numa_strategy`.
#[derive(Debug, Eq, PartialEq, Copy, Clone)]
pub enum NumaStrategy {
    /// The numa strategy is disabled.
    DISABLED,
    /// help wanted: what does this do?
    DISTRIBUTE,
    /// help wanted: what does this do?
    ISOLATE,
    /// help wanted: what does this do?
    NUMACTL,
    /// help wanted: what does this do?
    MIRROR,
    /// help wanted: what does this do?
    COUNT,
}

/// An invalid numa strategy was provided.
#[derive(Debug, Eq, PartialEq, Copy, Clone)]
pub struct InvalidNumaStrategy(
    /// The invalid numa strategy that was provided.
    pub llama_cpp_sys_2::ggml_numa_strategy,
);

impl TryFrom<llama_cpp_sys_2::ggml_numa_strategy> for NumaStrategy {
    type Error = InvalidNumaStrategy;

    fn try_from(value: llama_cpp_sys_2::ggml_numa_strategy) -> Result<Self, Self::Error> {
        match value {
            llama_cpp_sys_2::GGML_NUMA_STRATEGY_DISABLED => Ok(Self::DISABLED),
            llama_cpp_sys_2::GGML_NUMA_STRATEGY_DISTRIBUTE => Ok(Self::DISTRIBUTE),
            llama_cpp_sys_2::GGML_NUMA_STRATEGY_ISOLATE => Ok(Self::ISOLATE),
            llama_cpp_sys_2::GGML_NUMA_STRATEGY_NUMACTL => Ok(Self::NUMACTL),
            llama_cpp_sys_2::GGML_NUMA_STRATEGY_MIRROR => Ok(Self::MIRROR),
            llama_cpp_sys_2::GGML_NUMA_STRATEGY_COUNT => Ok(Self::COUNT),
            value => Err(InvalidNumaStrategy(value)),
        }
    }
}

impl From<NumaStrategy> for llama_cpp_sys_2::ggml_numa_strategy {
    fn from(value: NumaStrategy) -> Self {
        match value {
            NumaStrategy::DISABLED => llama_cpp_sys_2::GGML_NUMA_STRATEGY_DISABLED,
            NumaStrategy::DISTRIBUTE => llama_cpp_sys_2::GGML_NUMA_STRATEGY_DISTRIBUTE,
            NumaStrategy::ISOLATE => llama_cpp_sys_2::GGML_NUMA_STRATEGY_ISOLATE,
            NumaStrategy::NUMACTL => llama_cpp_sys_2::GGML_NUMA_STRATEGY_NUMACTL,
            NumaStrategy::MIRROR => llama_cpp_sys_2::GGML_NUMA_STRATEGY_MIRROR,
            NumaStrategy::COUNT => llama_cpp_sys_2::GGML_NUMA_STRATEGY_COUNT,
        }
    }
}

/// Drops the llama backend.
impl Drop for LlamaBackend {
    fn drop(&mut self) {
        // FIXME(madsmtm): This might be unsound, there might be models or
        // contexts etc. still loaded while dropping the backend.
        unsafe { llama_cpp_sys_2::llama_backend_free() }
    }
}

/// Load GGML backend modules from the given directory.
///
/// Call this before [`LlamaBackend::init`] to enable runtime hardware selection
/// (Vulkan, CPU-AVX512, CPU-AVX2, etc.) when built with the `dynamic-backends` feature.
#[cfg(feature = "dynamic-backends")]
pub fn load_backends_from_path(path: &std::path::Path) {
    let s = std::ffi::CString::new(path.to_str().expect("path must be valid UTF-8"))
        .expect("path must not contain null bytes");
    unsafe { llama_cpp_sys_2::ggml_backend_load_all_from_path(s.as_ptr()) }
}

/// Load GGML backend modules from the compile-time default directory ([`BACKENDS_DIR`]).
///
/// This is a no-op when `BACKENDS_DIR` is `None` (static builds or development builds
/// that have not set `GGML_BACKENDS_DIR`).
#[cfg(feature = "dynamic-backends")]
pub fn load_backends() {
    if let Some(dir) = llama_cpp_sys_2::BACKENDS_DIR {
        load_backends_from_path(std::path::Path::new(dir));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numa_from_and_to() {
        let numas = [
            NumaStrategy::DISABLED,
            NumaStrategy::DISTRIBUTE,
            NumaStrategy::ISOLATE,
            NumaStrategy::NUMACTL,
            NumaStrategy::MIRROR,
            NumaStrategy::COUNT,
        ];

        for numa in &numas {
            let from = llama_cpp_sys_2::ggml_numa_strategy::from(*numa);
            let to = NumaStrategy::try_from(from).expect("Failed to convert from and to");
            assert_eq!(*numa, to);
        }
    }

    #[test]
    fn check_invalid_numa() {
        let invalid = 800;
        let invalid = NumaStrategy::try_from(invalid);
        assert_eq!(invalid, Err(InvalidNumaStrategy(invalid.unwrap_err().0)));
    }
}
