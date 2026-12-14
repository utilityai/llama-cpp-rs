//! Generate `llama-cpp-sys-2/patches/ggml-metal-device.m` by applying
//! `allow-placing-model-in-static.diff` to llama.cpp's original. It is
//! compiled instead of the original so that the submodule stays unmodified.
//!
//! The patch removes the assertion that all Metal buffers have been freed at
//! exit, which fails if a model / context is stored in a Rust `static`. Filed
//! upstream as <https://github.com/ggml-org/llama.cpp/pull/28395>, though
//! unlikely to be accepted as it doesn't affect C++ in the same way (since
//! C++ has static destructors, and Rust doesn't).

use std::fs;
use std::path::Path;

fn main() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../llama-cpp-sys-2");
    let original =
        fs::read_to_string(dir.join("llama.cpp/ggml/src/ggml-metal/ggml-metal-device.m")).unwrap();
    // Undo Git's CRLF conversion on Windows.
    let original = original.replace("\r\n", "\n");
    let diff = fs::read_to_string(dir.join("patches/allow-placing-model-in-static.diff")).unwrap();
    let patched = diffy::apply(&original, &diffy::Patch::from_str(&diff).unwrap())
        .expect("allow-placing-model-in-static.diff no longer applies");
    fs::write(dir.join("patches/ggml-metal-device.m"), patched).unwrap();
}
