//! Timing model of the maix2027. It runs the instruction streams of an `.axmodel` and
//! predicts the time of the kernel. It does not compute tensor data.

pub mod cost;
mod dram;
mod engine;
mod stream;
pub(crate) mod unit;

pub use cost::{Costs, Launch};
pub use engine::{simulate, simulate_passes, simulate_path, Programs, Report};
pub use unit::UnitKind;

/// Whether each conditional branch and jump of a run went to its target, by core and program.
pub type Branches = Vec<Vec<Vec<bool>>>;
