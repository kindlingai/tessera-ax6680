//! Generates assembly modules for the maix2027 from kernel descriptions.

mod ahead;
mod channel;
mod footprint;
mod function;
mod fused;
mod kernel;
mod lang;
mod matmul;
mod schedule;
mod stream;
mod vector;

pub use fused::{Fused, Stage};
pub use lang::{flatten, Command, Commands, Flag, Param, Part, Source};
pub use matmul::{CodeTable, FloatType, Format, Group, MatMul, ScaleOrder, ScaleType, Weights};
