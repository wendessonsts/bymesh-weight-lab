//! bymesh-moe-runtime: expert-residency runtime for lossless Q6_K MoE models.
//!
//! Components, following the phased plan in `docs/research-notes.pt.md`:
//! - `gguf`: header/catalog parsing and the ExpertMap (phase 0);
//! - `io`: persistent parallel-pread pool with F_NOCACHE (phase 1);
//! - `cache`: pinned+LRU expert cache with a hard byte budget (phase 2);
//! - `decoder`, `q6`, `ops`, `tensor`, `trace`: the lossless Qwen3-MoE
//!   decoder, kernels and routing telemetry (phases 3–4);
//! - `scheduler`: union-aware micro-batch planning (phase 6 groundwork).

pub mod cache;
pub mod decoder;
pub mod gguf;
pub mod io;
pub mod ops;
pub mod q6;
pub mod scheduler;
pub mod tensor;
pub mod trace;
