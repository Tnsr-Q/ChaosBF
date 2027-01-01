//! Experimental Rust/WASM interpreter for ChaosBF.
//!
//! The Python v3 quick start exercises a separate interpreter. This crate uses
//! the same 22 symbols with differences in costs, output and program edits.
//! Energy is simulated. The branch metric records hit frequency for `{` trials,
//! independent of Lyapunov analysis. Replications count genome bank copies.
//!
//! Phase 1 is under review. Temporal descriptor training and divergence-based
//! routing remain open Phase 2 work. Window write accounting is opt-in.
//! See the [release tracker](https://github.com/Tnsr-Q/ChaosBF/issues/11)
//! for the verification status of the runtime and browser demo.

#![allow(clippy::manual_range_contains)]
#![allow(clippy::unnecessary_cast)]
#![allow(clippy::assign_op_pattern)]
#![allow(clippy::get_first)]
#![allow(clippy::manual_is_multiple_of)]
#![allow(clippy::or_fun_call)]
#![allow(clippy::missing_const_for_thread_local)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::unwrap_or_default)]

pub mod rng;
pub mod state;
pub mod ops;
pub mod thermo;
pub mod aurora;
pub mod lyapunov;
pub mod edge_band;
pub mod island;
pub mod critic;
pub mod repro;
pub mod wasm_api;

// Re-export the frozen WASM API
pub use crate::wasm_api::*;
