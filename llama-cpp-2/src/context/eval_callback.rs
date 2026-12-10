//! Watch the tensors a context computes, through llama.cpp's `cb_eval`.

use std::ffi::{c_char, c_void, CStr};
use std::fmt::{self, Debug, Formatter};
use std::panic::RefUnwindSafe;

use crate::ggml_type::GgmlType;

/// Sees the tensors a context computes, set with
/// [`LlamaContextParams::with_eval_callback`](super::params::LlamaContextParams::with_eval_callback).
///
/// Both methods run on the thread that decodes, in the middle of computing a graph.
/// A panic in either aborts the process.
pub trait EvalCallback: Send + Sync + Debug + RefUnwindSafe + 'static {
    /// Whether to see `tensor` once it is computed. Asked for every tensor of every
    /// graph, so keep it cheap.
    ///
    /// Answer `true` sparingly, as each one slows the decode. A backend is normally
    /// handed a whole graph at once, which lets it merge neighbouring operations and,
    /// on a GPU, queue up the work without waiting for the results. Each `true` cuts
    /// the graph at `tensor`, and llama.cpp waits for the backend to finish everything
    /// up to the cut before it hands over the rest. A few tensors per graph cost
    /// little, but wanting most of them can slow decoding considerably. GPU backends
    /// lose the most; the CPU computes each tensor before moving on anyway, so it
    /// loses little.
    fn wants_tensor(&self, tensor: &EvalTensorInfo<'_>) -> bool;

    /// Called with each tensor [`Self::wants_tensor`] asked for, once it is computed.
    fn tensor_computed(&self, tensor: &EvalTensor<'_>);
}

/// What a tensor is, without its values, which llama.cpp may not have computed yet.
/// Valid only during the [`EvalCallback`] call it is passed to.
pub struct EvalTensorInfo<'a> {
    raw: &'a llama_cpp_sys_2::ggml_tensor,
}

impl Debug for EvalTensorInfo<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("EvalTensorInfo")
            .field("name", &self.name())
            .field("shape", &self.shape())
            .field("strides", &self.strides())
            .field("type_name", &self.type_name())
            .field("op_name", &self.op_name())
            .finish()
    }
}

impl<'a> EvalTensorInfo<'a> {
    pub(crate) fn new(raw: &'a llama_cpp_sys_2::ggml_tensor) -> Self {
        Self { raw }
    }

    /// The name llama.cpp gave the tensor, such as `l_out-12` for layer 12's output.
    /// Where it gave none, ggml fills in some other name.
    /// [`None`] if the name isn't NUL-terminated UTF-8.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        let name = &self.raw.name;
        // SAFETY: `c_char` is `i8` or `u8`, and both are one byte with every value valid.
        let bytes = unsafe { std::slice::from_raw_parts(name.as_ptr().cast::<u8>(), name.len()) };
        CStr::from_bytes_until_nul(bytes).ok()?.to_str().ok()
    }

    /// The number of elements along each of the four dimensions, innermost first.
    #[must_use]
    pub fn shape(&self) -> [i64; 4] {
        self.raw.ne
    }

    /// The number of bytes from one element to the next along each dimension, so that
    /// element `(i0, i1, i2, i3)` starts `i0 * s[0] + i1 * s[1] + i2 * s[2] + i3 * s[3]`
    /// bytes into the tensor's values. A view can step in other ways than its shape
    /// alone would give.
    #[must_use]
    pub fn strides(&self) -> [usize; 4] {
        self.raw.nb
    }

    /// The type of the tensor's elements.
    #[must_use]
    pub fn ggml_type(&self) -> GgmlType {
        GgmlType::from(self.raw.type_)
    }

    /// ggml's name for the type of the tensor's elements, such as `f32`, `f16` or `i32`,
    /// or [`None`] if ggml has no name for it.
    #[must_use]
    pub fn type_name(&self) -> Option<&'static str> {
        let type_ = self.raw.type_;
        if type_ >= llama_cpp_sys_2::GGML_TYPE_COUNT {
            return None;
        }
        // SAFETY: `type_` is inside ggml's table of types.
        static_name(unsafe { llama_cpp_sys_2::ggml_type_name(type_) })
    }

    /// ggml's name for the operation that computes the tensor, such as `MUL_MAT` or `ADD`,
    /// or [`None`] if ggml has no name for it.
    #[must_use]
    pub fn op_name(&self) -> Option<&'static str> {
        let op = self.raw.op;
        if op >= llama_cpp_sys_2::GGML_OP_COUNT {
            return None;
        }
        // SAFETY: `op` is inside ggml's table of ops.
        static_name(unsafe { llama_cpp_sys_2::ggml_op_name(op) })
    }
}

/// A name from one of ggml's static tables, or [`None`] if the entry is empty or not UTF-8.
fn static_name(name: *const c_char) -> Option<&'static str> {
    if name.is_null() {
        return None;
    }
    // SAFETY: ggml's name tables hold NUL-terminated string literals.
    unsafe { CStr::from_ptr(name) }.to_str().ok()
}

/// A tensor llama.cpp has just computed, valid only during
/// [`EvalCallback::tensor_computed`].
#[derive(Debug)]
pub struct EvalTensor<'a>(EvalTensorInfo<'a>);

impl<'a> EvalTensor<'a> {
    /// # Safety
    ///
    /// `info` must be of a tensor that ggml made and a backend has computed, as llama.cpp
    /// passes to `cb_eval` when it isn't asking.
    pub(crate) unsafe fn new(info: EvalTensorInfo<'a>) -> Self {
        Self(info)
    }

    /// What the tensor is: its name, shape, strides, type and op.
    #[must_use]
    pub fn info(&self) -> &EvalTensorInfo<'a> {
        &self.0
    }

    /// The size of the tensor's values in bytes.
    #[must_use]
    pub fn n_bytes(&self) -> usize {
        // SAFETY: by `Self::new`, `raw` is a tensor ggml made.
        unsafe { llama_cpp_sys_2::ggml_nbytes(self.0.raw) }
    }

    /// Fill `bytes` with the tensor's values starting `offset` bytes in, copying them
    /// off the backend that computed them. Returns `false`, leaving `bytes` as it was,
    /// if that reaches past [`Self::n_bytes`].
    ///
    /// The bytes are as ggml stores them: elements of [`EvalTensorInfo::type_name`] in
    /// native byte order, laid out by [`EvalTensorInfo::strides`].
    #[must_use]
    pub fn read_into(&self, offset: usize, bytes: &mut [u8]) -> bool {
        let in_range = offset
            .checked_add(bytes.len())
            .is_some_and(|end| end <= self.n_bytes());
        if !in_range {
            return false;
        }
        // SAFETY: by `Self::new`, the tensor is computed. The range lies inside it, and
        // `bytes` holds all of the range.
        unsafe {
            llama_cpp_sys_2::ggml_backend_tensor_get(
                self.0.raw,
                bytes.as_mut_ptr().cast::<c_void>(),
                offset,
                bytes.len(),
            );
        }
        true
    }
}
