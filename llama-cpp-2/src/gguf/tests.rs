use std::path::Path;

use super::*;

const FIXTURE: &str = "src/gguf/ggml-vocab-bert-bge.gguf";

#[test]
fn opens_valid_file() {
    assert!(GgufContext::from_file(Path::new(FIXTURE)).is_some());
}

#[test]
fn returns_none_for_missing_file() {
    assert!(GgufContext::from_file(Path::new("nonexistent.gguf")).is_none());
}

#[test]
fn kv_count() {
    let ctx = GgufContext::from_file(Path::new(FIXTURE)).unwrap();
    assert_eq!(ctx.n_kv(), 20);
}

#[test]
fn no_tensors_in_vocab_file() {
    let ctx = GgufContext::from_file(Path::new(FIXTURE)).unwrap();
    assert_eq!(ctx.n_tensors(), 0);
}

#[test]
fn find_known_key() {
    let ctx = GgufContext::from_file(Path::new(FIXTURE)).unwrap();
    let idx = ctx.find_key("general.architecture");
    assert!(idx >= 0);
    assert_eq!(ctx.val_str(idx), Some("bert"));
}

#[test]
fn find_missing_key() {
    let ctx = GgufContext::from_file(Path::new(FIXTURE)).unwrap();
    assert_eq!(ctx.find_key("does.not.exist"), -1);
}

#[test]
fn key_at_first() {
    let ctx = GgufContext::from_file(Path::new(FIXTURE)).unwrap();
    assert_eq!(ctx.key_at(0), Some("general.architecture"));
}

#[test]
fn read_u32_value() {
    let ctx = GgufContext::from_file(Path::new(FIXTURE)).unwrap();
    let idx = ctx.find_key("bert.block_count");
    assert!(idx >= 0);
    assert_eq!(ctx.val_u32(idx), 12);
}

#[test]
fn kv_type_string() {
    let ctx = GgufContext::from_file(Path::new(FIXTURE)).unwrap();
    let idx = ctx.find_key("general.architecture");
    assert_eq!(ctx.kv_type(idx), llama_cpp_sys_2::GGUF_TYPE_STRING);
}

#[test]
fn kv_type_uint32() {
    let ctx = GgufContext::from_file(Path::new(FIXTURE)).unwrap();
    let idx = ctx.find_key("bert.block_count");
    assert_eq!(ctx.kv_type(idx), llama_cpp_sys_2::GGUF_TYPE_UINT32);
}

#[test]
fn no_tensor_info_out_of_range() {
    let ctx = GgufContext::from_file(Path::new(FIXTURE)).unwrap();
    assert_eq!(ctx.tensor_name(0), None);
    assert_eq!(ctx.tensor_size(0), None);
    assert_eq!(ctx.tensor_name(-1), None);
}

/// Write a GGUF file holding one f32 tensor of `n_elements`, named `name`.
fn write_single_tensor_gguf(path: &Path, name: &CStr, n_elements: i64) {
    let c_path = CString::new(path.to_str().unwrap()).unwrap();
    unsafe {
        let ggml_ctx = llama_cpp_sys_2::ggml_init(llama_cpp_sys_2::ggml_init_params {
            mem_size: 1024 * 1024,
            mem_buffer: std::ptr::null_mut(),
            no_alloc: false,
        });
        let tensor = llama_cpp_sys_2::ggml_new_tensor_1d(
            ggml_ctx,
            llama_cpp_sys_2::GGML_TYPE_F32,
            n_elements,
        );
        llama_cpp_sys_2::ggml_set_name(tensor, name.as_ptr());
        let gguf_ctx = llama_cpp_sys_2::gguf_init_empty();
        llama_cpp_sys_2::gguf_add_tensor(gguf_ctx, tensor);
        assert!(llama_cpp_sys_2::gguf_write_to_file(
            gguf_ctx,
            c_path.as_ptr(),
            false
        ));
        llama_cpp_sys_2::gguf_free(gguf_ctx);
        llama_cpp_sys_2::ggml_free(ggml_ctx);
    }
}

#[test]
fn reads_tensor_name_and_size() {
    let path = std::env::temp_dir().join(format!("gguf-tensor-info-{}.gguf", std::process::id()));
    write_single_tensor_gguf(&path, c"blk.0.weight", 8);

    let ctx = GgufContext::from_file(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(ctx.n_tensors(), 1);
    assert_eq!(ctx.tensor_name(0), Some("blk.0.weight"));
    assert_eq!(ctx.tensor_size(0), Some(8 * std::mem::size_of::<f32>()));
    assert_eq!(ctx.tensor_name(1), None);
    assert_eq!(ctx.tensor_size(1), None);
}
