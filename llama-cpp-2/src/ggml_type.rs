//! The types ggml stores values as.

/// A rusty wrapper around `ggml_type`, the type ggml stores a tensor's values as.
#[allow(non_camel_case_types, missing_docs)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GgmlType {
    /// Represents an unknown or not-yet-mapped `ggml_type` and carries the raw value.
    /// When passed through FFI, the raw value is used as-is (if llama.cpp supports it,
    /// the runtime will operate with that type).
    /// This variant preserves API compatibility when new `ggml_type` values are
    /// introduced in the future.
    Unknown(llama_cpp_sys_2::ggml_type),
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    IQ2_XXS,
    IQ2_XS,
    IQ3_XXS,
    IQ1_S,
    IQ4_NL,
    IQ3_S,
    IQ2_S,
    IQ4_XS,
    I8,
    I16,
    I32,
    I64,
    F64,
    IQ1_M,
    BF16,
    TQ1_0,
    TQ2_0,
    MXFP4,
}

impl From<GgmlType> for llama_cpp_sys_2::ggml_type {
    fn from(value: GgmlType) -> Self {
        match value {
            GgmlType::Unknown(raw) => raw,
            GgmlType::F32 => llama_cpp_sys_2::GGML_TYPE_F32,
            GgmlType::F16 => llama_cpp_sys_2::GGML_TYPE_F16,
            GgmlType::Q4_0 => llama_cpp_sys_2::GGML_TYPE_Q4_0,
            GgmlType::Q4_1 => llama_cpp_sys_2::GGML_TYPE_Q4_1,
            GgmlType::Q5_0 => llama_cpp_sys_2::GGML_TYPE_Q5_0,
            GgmlType::Q5_1 => llama_cpp_sys_2::GGML_TYPE_Q5_1,
            GgmlType::Q8_0 => llama_cpp_sys_2::GGML_TYPE_Q8_0,
            GgmlType::Q8_1 => llama_cpp_sys_2::GGML_TYPE_Q8_1,
            GgmlType::Q2_K => llama_cpp_sys_2::GGML_TYPE_Q2_K,
            GgmlType::Q3_K => llama_cpp_sys_2::GGML_TYPE_Q3_K,
            GgmlType::Q4_K => llama_cpp_sys_2::GGML_TYPE_Q4_K,
            GgmlType::Q5_K => llama_cpp_sys_2::GGML_TYPE_Q5_K,
            GgmlType::Q6_K => llama_cpp_sys_2::GGML_TYPE_Q6_K,
            GgmlType::Q8_K => llama_cpp_sys_2::GGML_TYPE_Q8_K,
            GgmlType::IQ2_XXS => llama_cpp_sys_2::GGML_TYPE_IQ2_XXS,
            GgmlType::IQ2_XS => llama_cpp_sys_2::GGML_TYPE_IQ2_XS,
            GgmlType::IQ3_XXS => llama_cpp_sys_2::GGML_TYPE_IQ3_XXS,
            GgmlType::IQ1_S => llama_cpp_sys_2::GGML_TYPE_IQ1_S,
            GgmlType::IQ4_NL => llama_cpp_sys_2::GGML_TYPE_IQ4_NL,
            GgmlType::IQ3_S => llama_cpp_sys_2::GGML_TYPE_IQ3_S,
            GgmlType::IQ2_S => llama_cpp_sys_2::GGML_TYPE_IQ2_S,
            GgmlType::IQ4_XS => llama_cpp_sys_2::GGML_TYPE_IQ4_XS,
            GgmlType::I8 => llama_cpp_sys_2::GGML_TYPE_I8,
            GgmlType::I16 => llama_cpp_sys_2::GGML_TYPE_I16,
            GgmlType::I32 => llama_cpp_sys_2::GGML_TYPE_I32,
            GgmlType::I64 => llama_cpp_sys_2::GGML_TYPE_I64,
            GgmlType::F64 => llama_cpp_sys_2::GGML_TYPE_F64,
            GgmlType::IQ1_M => llama_cpp_sys_2::GGML_TYPE_IQ1_M,
            GgmlType::BF16 => llama_cpp_sys_2::GGML_TYPE_BF16,
            GgmlType::TQ1_0 => llama_cpp_sys_2::GGML_TYPE_TQ1_0,
            GgmlType::TQ2_0 => llama_cpp_sys_2::GGML_TYPE_TQ2_0,
            GgmlType::MXFP4 => llama_cpp_sys_2::GGML_TYPE_MXFP4,
        }
    }
}

impl From<llama_cpp_sys_2::ggml_type> for GgmlType {
    fn from(value: llama_cpp_sys_2::ggml_type) -> Self {
        match value {
            x if x == llama_cpp_sys_2::GGML_TYPE_F32 => GgmlType::F32,
            x if x == llama_cpp_sys_2::GGML_TYPE_F16 => GgmlType::F16,
            x if x == llama_cpp_sys_2::GGML_TYPE_Q4_0 => GgmlType::Q4_0,
            x if x == llama_cpp_sys_2::GGML_TYPE_Q4_1 => GgmlType::Q4_1,
            x if x == llama_cpp_sys_2::GGML_TYPE_Q5_0 => GgmlType::Q5_0,
            x if x == llama_cpp_sys_2::GGML_TYPE_Q5_1 => GgmlType::Q5_1,
            x if x == llama_cpp_sys_2::GGML_TYPE_Q8_0 => GgmlType::Q8_0,
            x if x == llama_cpp_sys_2::GGML_TYPE_Q8_1 => GgmlType::Q8_1,
            x if x == llama_cpp_sys_2::GGML_TYPE_Q2_K => GgmlType::Q2_K,
            x if x == llama_cpp_sys_2::GGML_TYPE_Q3_K => GgmlType::Q3_K,
            x if x == llama_cpp_sys_2::GGML_TYPE_Q4_K => GgmlType::Q4_K,
            x if x == llama_cpp_sys_2::GGML_TYPE_Q5_K => GgmlType::Q5_K,
            x if x == llama_cpp_sys_2::GGML_TYPE_Q6_K => GgmlType::Q6_K,
            x if x == llama_cpp_sys_2::GGML_TYPE_Q8_K => GgmlType::Q8_K,
            x if x == llama_cpp_sys_2::GGML_TYPE_IQ2_XXS => GgmlType::IQ2_XXS,
            x if x == llama_cpp_sys_2::GGML_TYPE_IQ2_XS => GgmlType::IQ2_XS,
            x if x == llama_cpp_sys_2::GGML_TYPE_IQ3_XXS => GgmlType::IQ3_XXS,
            x if x == llama_cpp_sys_2::GGML_TYPE_IQ1_S => GgmlType::IQ1_S,
            x if x == llama_cpp_sys_2::GGML_TYPE_IQ4_NL => GgmlType::IQ4_NL,
            x if x == llama_cpp_sys_2::GGML_TYPE_IQ3_S => GgmlType::IQ3_S,
            x if x == llama_cpp_sys_2::GGML_TYPE_IQ2_S => GgmlType::IQ2_S,
            x if x == llama_cpp_sys_2::GGML_TYPE_IQ4_XS => GgmlType::IQ4_XS,
            x if x == llama_cpp_sys_2::GGML_TYPE_I8 => GgmlType::I8,
            x if x == llama_cpp_sys_2::GGML_TYPE_I16 => GgmlType::I16,
            x if x == llama_cpp_sys_2::GGML_TYPE_I32 => GgmlType::I32,
            x if x == llama_cpp_sys_2::GGML_TYPE_I64 => GgmlType::I64,
            x if x == llama_cpp_sys_2::GGML_TYPE_F64 => GgmlType::F64,
            x if x == llama_cpp_sys_2::GGML_TYPE_IQ1_M => GgmlType::IQ1_M,
            x if x == llama_cpp_sys_2::GGML_TYPE_BF16 => GgmlType::BF16,
            x if x == llama_cpp_sys_2::GGML_TYPE_TQ1_0 => GgmlType::TQ1_0,
            x if x == llama_cpp_sys_2::GGML_TYPE_TQ2_0 => GgmlType::TQ2_0,
            x if x == llama_cpp_sys_2::GGML_TYPE_MXFP4 => GgmlType::MXFP4,
            _ => GgmlType::Unknown(value),
        }
    }
}
