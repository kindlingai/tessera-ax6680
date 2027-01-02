//! Assembly text for whole kernels.
//!
//! A `Module` holds the instructions of a kernel and the declarations that the container
//! needs. It converts to and from text, and to and from an `.axmodel`, without loss.

mod container;
mod flow;
mod image;
mod inst;
mod link;
mod read;
mod text;
mod write;

use crate::isa::{EuId, Inst};
use crate::unit::UnitKind;
use std::ops::Range;

pub use container::{count_buffers, pointer_names, CORE_SHARED_MEMORY, PARAMS};
pub use image::{read_image, CoreImage, Image, Region};
pub use inst::{parse_inst, print_inst};
pub use link::{parse_link, print_link, AddressHalf, Channel, ChipAddress, Link, LinkStatement};
pub use read::{read_arguments, read_axmodel};
pub use text::{parse, print};
pub use write::{module_programs, write_axmodel, CodeCopy, ModuleProgram};

/// Bytes in one line of an instruction FIFO.
pub const LINE_BYTES: usize = 32;
pub const LINE_INSTS: usize = LINE_BYTES / 8;

macro_rules! elements {
    ($($name:ident = $onnx:literal, $bits:literal;)*) => {
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum ElementType { $($name,)* }

        impl ElementType {
            pub const ALL: &'static [Self] = &[$(Self::$name,)*];

            pub fn name(self) -> &'static str {
                match self { $(Self::$name => stringify!($name),)* }
            }

            /// Number of the type in the ONNX format.
            pub fn onnx(self) -> u64 {
                match self { $(Self::$name => $onnx,)* }
            }

            pub fn bits(self) -> u64 {
                match self { $(Self::$name => $bits,)* }
            }
        }
    };
}

elements! {
    FP32 = 1, 32;
    U8 = 2, 8;
    S8 = 3, 8;
    U16 = 4, 16;
    S16 = 5, 16;
    S32 = 6, 32;
    BF16 = 16, 16;
    FP8_E4M3 = 17, 8;
    FP4_E2M1 = 23, 4;
    FP8_E8M0 = 24, 8;
}

/// A tensor in DRAM that the caller supplies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Argument {
    pub name: String,
    pub element: ElementType,
    pub shape: Vec<u32>,
}

impl Argument {
    pub fn bytes(&self) -> u64 {
        let elements: u64 = self.shape.iter().map(|&n| u64::from(n)).product();
        (elements * self.element.bits()).div_ceil(8)
    }
}

/// Memory that the runtime supplies and that the caller does not see.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedRegion {
    pub name: String,
    pub bytes: u64,
    pub kind: u8,
}

/// Constant data that has its own DRAM pointer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixedData {
    pub name: String,
    pub bytes: Vec<u8>,
}

/// A value that the assembler calculates for the immediate field of an instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Symbol {
    /// Offset of the compressed code in the microcode of the core.
    Source(String),
    PackedLenM1(String),
    RawLenM1(String),
    PackedCrc(String),
    RawCrc(String),
    /// OCM address of a copy of a code section.
    Ocm(Copy),
    /// OCM address of a stream in a copy of its section, in FIFO lines.
    Line(Copy),
    /// Length of a stream, in FIFO lines minus one.
    LinesM1(String),
    /// Distance to a label, in instructions. The instruction gives the direction.
    Offset(String),
}

impl Symbol {
    /// Whether the value is about the code in a file, and not about its copy in OCM.
    fn is_only_in_file(&self) -> bool {
        use Symbol::{PackedCrc, PackedLenM1, RawCrc, RawLenM1, Source};
        matches!(
            self,
            Source(_) | PackedLenM1(_) | RawLenM1(_) | PackedCrc(_) | RawCrc(_)
        )
    }
}

/// A code section or a stream, and which of the OCM addresses of its section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Copy {
    pub name: String,
    pub place: usize,
}

/// A dispatcher instruction. A symbol replaces its immediate field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Statement {
    pub label: Option<String>,
    pub inst: Inst,
    pub symbol: Option<Symbol>,
}

impl Statement {
    pub fn with_symbol(inst: Inst, symbol: Symbol) -> Self {
        Self {
            label: None,
            inst,
            symbol: Some(symbol),
        }
    }
}

impl From<Inst> for Statement {
    fn from(inst: Inst) -> Self {
        Self {
            label: None,
            inst,
            symbol: None,
        }
    }
}

/// Instructions for one stream of a unit. The assembler fills the last FIFO line with `nop`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamCode {
    pub label: String,
    pub eu: EuId,
    pub slot: usize,
    pub insts: Vec<Inst>,
}

impl StreamCode {
    pub fn kind(&self) -> Result<UnitKind, String> {
        UnitKind::of(self.eu)
    }

    pub fn lines(&self) -> usize {
        self.insts.len().div_ceil(LINE_INSTS)
    }
}

/// Streams that a dispatcher program copies to OCM together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Code {
    pub name: String,
    /// The addresses that a program copies the section to.
    pub ocm: Vec<u32>,
    /// Do not compress the section. The device decodes it in less time, but the file is larger.
    pub stored: bool,
    pub streams: Vec<StreamCode>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub vnpu: u8,
    pub statements: Vec<Statement>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Core {
    pub code: Vec<Code>,
    pub programs: Vec<Program>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Module {
    pub name: String,
    /// OCM for tensors.
    pub ocm: Range<u32>,
    pub inputs: Vec<Argument>,
    pub outputs: Vec<Argument>,
    pub shared: Vec<SharedRegion>,
    pub constants: Vec<u8>,
    /// Constants other than `params`, by name.
    pub fixed: Vec<FixedData>,
    /// Order of the DRAM pointers, if it is not the usual one.
    pub pointers: Option<Vec<String>>,
    pub cores: Vec<Core>,
    pub link: Option<Link>,
}

/// DRAM pointers of an argument: its data, and the byte offset in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArgumentPointers {
    pub data: u32,
    pub offset: u32,
}

impl Module {
    /// Index of a DRAM pointer in the table that the runtime writes at OCM address 0.
    pub fn pointer(&self, name: &str) -> Result<u32, String> {
        let names = container::pointer_names(self);
        let index = names.iter().position(|n| n == name);
        let index = index.ok_or_else(|| format!("the kernel has no DRAM pointer {name}"))?;
        Ok(index as u32)
    }

    pub fn argument_pointers(&self, argument: &Argument) -> Result<ArgumentPointers, String> {
        Ok(ArgumentPointers {
            data: self.pointer(&argument.name)?,
            offset: self.pointer(&container::offset_name(argument))?,
        })
    }
}
