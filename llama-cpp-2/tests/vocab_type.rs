//! Checks `LlamaVocab` on the bundled `bert-bge` vocabulary (a WordPiece tokenizer).

use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaModel, VocabType};

#[test]
fn bge_vocab_type_and_empty_detokenize() {
    let backend = LlamaBackend::init().unwrap();
    let params = LlamaModelParams::default().with_vocab_only(true);
    let model =
        LlamaModel::load_from_file(&backend, "src/gguf/ggml-vocab-bert-bge.gguf", &params).unwrap();
    let vocab = model.vocab();

    // BERT-style embedding models use a WordPiece vocabulary; this used to
    // panic with "invalid vocab type" because only BPE and SPM were mapped.
    assert_eq!(vocab.vocab_type(), VocabType::WPM);

    // An empty generation is a normal input; the size estimate used to underflow.
    assert!(vocab.detokenize(&[], true, true).is_empty());
    assert!(vocab.detokenize(&[], false, false).is_empty());
}
