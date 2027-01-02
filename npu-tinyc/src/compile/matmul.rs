//! Lowers `out[batch, outputs] = a[batch, inputs] * w[outputs, inputs]` with 4-bit weights to
//! the jobs of each core. The weights can be codes of a table.

use super::fused::{Fused, Stage};
use super::kernel::{
    Arrange, ArrangeJob, ConvJob, DramAddress, Job, Kernel, LookupJob, Loop, Pass, Read, Tensor,
    TensorId, View, Write, BEAT_BYTES, POINTER_BYTES,
};
use crate::asm::{Argument, ArgumentPointers, ElementType, Module};
use crate::axmodel::crc32_mpeg2;
use crate::isa::EuId;

/// Four 4-bit weights for each value of a code byte. The first weight is in the low bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodeTable(pub [u16; 256]);

impl CodeTable {
    fn bytes(&self) -> Vec<u8> {
        self.0
            .iter()
            .flat_map(|entry| entry.to_le_bytes())
            .collect()
    }
}

/// Type of the results of a product with BF16 activations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatType {
    Bf16,
    Fp32,
}

/// Number formats of a matmul.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Format {
    /// S8 activations and results, and S4 weights. The scale is the activation scale times the
    /// weight scale, divided by the output scale.
    S8 { scale: f32 },
    /// Weights with a scale for each group of weights of an output.
    Groups {
        weights: Weights,
        group: Group,
        scale: ScaleType,
        order: ScaleOrder,
        results: FloatType,
    },
    /// BF16 activations, FP4 weights, and an FP8 scale for each 16 weights of an output.
    Nvfp4 { results: FloatType },
    /// BF16 activations and weights.
    Bf16 { results: FloatType },
}

/// Weights with group scales, and the activations that they are for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    /// BF16 activations. A weight selects one of 16 FP8 values. `DEFAULT_S4_LUT_FP8_E4M3` has the
    /// values of S4 weights.
    Table([u32; 8]),
    /// S8 activations and S4 weights.
    S4,
    /// BF16 activations and FP4 weights. The scales are powers of two.
    Mxfp4,
    /// BF16 activations and FP8 weights.
    Fp8,
    /// The same, but the scales are powers of two.
    Mxfp8,
}

/// Weights of an output that one scale is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    Of16 = 1,
    Of32,
    Of64,
    Of128,
}

impl Group {
    pub fn inputs(self) -> u32 {
        8 << self as u32
    }

    pub fn of(inputs: u32) -> Option<Self> {
        [Self::Of16, Self::Of32, Self::Of64, Self::Of128]
            .into_iter()
            .find(|group| group.inputs() == inputs)
    }
}

/// Type of a group scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleType {
    Fp32,
    Bf16,
    Fp8,
    /// Only an exponent, with a bias of 127.
    E8m0,
}

impl ScaleType {
    pub fn element(self) -> ElementType {
        match self {
            Self::Fp32 => ElementType::FP32,
            Self::Bf16 => ElementType::BF16,
            Self::Fp8 => ElementType::FP8_E4M3,
            Self::E8m0 => ElementType::FP8_E8M0,
        }
    }
}

/// Order of the group scales in the scale argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleOrder {
    /// `[outputs, groups]`. The kernel changes the order.
    Outputs,
    /// The order of the CONV units: `[outputs / 128, groups, 128]`.
    Units,
}

/// Group scales of an output.
#[derive(Clone, Copy)]
struct Scales {
    element: ElementType,
    /// Weights that one scale is for.
    group: u32,
}

impl Format {
    /// BF16 activations, weights from a table, and an FP32 scale for each 128 weights.
    pub const fn group128(values: [u32; 8], results: FloatType) -> Self {
        Self::Groups {
            weights: Weights::Table(values),
            group: Group::Of128,
            scale: ScaleType::Fp32,
            order: ScaleOrder::Outputs,
            results,
        }
    }

    /// The same weights, and an FP8 scale for each 16 weights.
    pub const fn group16(values: [u32; 8], results: FloatType) -> Self {
        Self::Groups {
            weights: Weights::Table(values),
            group: Group::Of16,
            scale: ScaleType::Fp8,
            order: ScaleOrder::Units,
            results,
        }
    }

    /// The format for a name such as `nvfp4`, `mxfp4`, `g16_fp32` or `s8_g128_fp8`. The scales have
    /// the order of the CONV units, but not for `nvfp4`. `values` is for weights from a table.
    pub fn named(name: &str, values: [u32; 8], results: FloatType) -> Option<Self> {
        let (weights, group, scale) = match name {
            "nvfp4" => return Some(Self::Nvfp4 { results }),
            "g16" => return Some(Self::group16(values, results)),
            "mxfp4" => (Weights::Mxfp4, Group::Of32, ScaleType::E8m0),
            "mxfp8" => (Weights::Mxfp8, Group::Of16, ScaleType::E8m0),
            _ => {
                let (weights, groups) = match name.split_once('_')? {
                    ("s8", groups) => (Weights::S4, groups),
                    ("fp8", groups) => (Weights::Fp8, groups),
                    _ => (Weights::Table(values), name),
                };
                let (group, scale) = groups.strip_prefix('g')?.split_once('_')?;
                let scale = match scale {
                    "fp32" => ScaleType::Fp32,
                    "bf16" => ScaleType::Bf16,
                    "fp8" => ScaleType::Fp8,
                    _ => return None,
                };
                (weights, Group::of(group.parse().ok()?)?, scale)
            }
        };
        let format = Self::Groups {
            weights,
            group,
            scale,
            order: ScaleOrder::Units,
            results,
        };
        format.is_known().then_some(format)
    }

    /// The CONV units are known to calculate products with these scales.
    fn is_known(&self) -> bool {
        let Self::Groups {
            weights,
            group,
            scale,
            ..
        } = self
        else {
            return true;
        };
        let scales: &[ScaleType] = match (weights, group) {
            (Weights::Table(_), Group::Of16) => &[ScaleType::Fp32, ScaleType::Bf16, ScaleType::Fp8],
            (Weights::Table(_) | Weights::S4, Group::Of128) | (Weights::Fp8, Group::Of32) => {
                &[ScaleType::Fp32, ScaleType::Fp8]
            }
            (Weights::Table(_), Group::Of32) | (Weights::S4, Group::Of32 | Group::Of64) => {
                &[ScaleType::Fp8]
            }
            (Weights::Fp8, Group::Of128) => &[ScaleType::Fp32],
            (Weights::Mxfp4, Group::Of32) | (Weights::Mxfp8, Group::Of16) => &[ScaleType::E8m0],
            _ => &[],
        };
        scales.contains(scale)
    }

    pub(super) fn input(&self) -> ElementType {
        match self {
            Self::S8 { .. }
            | Self::Groups {
                weights: Weights::S4,
                ..
            } => ElementType::S8,
            Self::Groups { .. } | Self::Nvfp4 { .. } | Self::Bf16 { .. } => ElementType::BF16,
        }
    }

    pub(super) fn output(&self) -> ElementType {
        match self {
            Self::S8 { .. } => ElementType::S8,
            Self::Groups { results, .. } | Self::Nvfp4 { results } | Self::Bf16 { results } => {
                match results {
                    FloatType::Bf16 => ElementType::BF16,
                    FloatType::Fp32 => ElementType::FP32,
                }
            }
        }
    }

    fn scales(&self) -> Option<Scales> {
        let (element, group) = match self {
            Self::S8 { .. } | Self::Bf16 { .. } => return None,
            Self::Groups { group, scale, .. } => (scale.element(), group.inputs()),
            Self::Nvfp4 { .. } => (ElementType::FP8_E4M3, Group::Of16.inputs()),
        };
        Some(Scales { element, group })
    }

    /// The input channels of a product are a multiple of this: full weight lines and full groups.
    pub(super) fn input_step(&self) -> u32 {
        let line = self.line_inputs();
        self.scales().map_or(line, |scales| line.max(scales.group))
    }

    /// The scale argument has a row for each output, and not the order of the CONV units.
    fn transposes_scales(&self) -> bool {
        match self {
            Self::S8 { .. } | Self::Bf16 { .. } => false,
            Self::Groups { order, .. } => *order == ScaleOrder::Outputs,
            Self::Nvfp4 { .. } => true,
        }
    }

    /// Bytes of the scales for `inputs` channels of one output, in the parameters of a product.
    pub(super) fn scale_bytes(&self, inputs: u32) -> u32 {
        match self.scales() {
            Some(scales) => MatMul::scale_row_bytes(scales, inputs),
            None => size_of::<f32>() as u32,
        }
    }

    /// Input channels of one weight line.
    pub(super) fn line_inputs(&self) -> u32 {
        let bits = match self {
            Self::Groups {
                weights: Weights::Fp8 | Weights::Mxfp8,
                ..
            } => 8,
            Self::Bf16 { .. } => 16,
            Self::S8 { .. } | Self::Groups { .. } | Self::Nvfp4 { .. } => 4,
        };
        BEAT_BYTES * 8 / bits
    }

    /// Input channels and output channels in one block of the array.
    pub(super) fn block(&self) -> (u32, u32) {
        match self {
            Self::S8 { .. }
            | Self::Nvfp4 { .. }
            | Self::Groups {
                weights: Weights::S4 | Weights::Mxfp4,
                ..
            } => (32, 16),
            // For a table, the unit keeps the FP8 value of each weight.
            Self::Groups {
                weights: Weights::Table(_) | Weights::Fp8 | Weights::Mxfp8,
                ..
            } => (16, 16),
            Self::Bf16 { .. } => (16, 8),
        }
    }

    /// Input channels that one CONV bank holds the weights and the parameters of, for
    /// `JOB_OUTPUTS` outputs.
    pub(super) fn bank_inputs(&self) -> u32 {
        /// Pairs of an input block and an output block that one half of the weight memory holds. A
        /// product can use both halves only if the unit has no other product.
        const BANK_BLOCKS: u32 = 384;
        /// Size of the parameter buffer: the offsets and the scales.
        const PARAMS_BUFFER_BYTES: u32 = 16 << 10;
        let (inputs, outputs) = self.block();
        let weights = BANK_BLOCKS * outputs / JOB_OUTPUTS * inputs;
        if self.scales().is_none() {
            return weights;
        }
        let step = self.input_step();
        let scale_bytes = PARAMS_BUFFER_BYTES / JOB_OUTPUTS - size_of::<f32>() as u32;
        weights.min(scale_bytes / self.scale_bytes(step) * step)
    }
}

fn bytes_of(element: ElementType) -> u32 {
    element.bits() as u32 / 8
}

/// Product of activations and 4-bit weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatMul {
    pub cores: u32,
    pub batch: u32,
    pub inputs: u32,
    pub outputs: u32,
    pub format: Format,
    /// With a table, each byte of the weight argument is a code for four weights. Without a
    /// table, it holds two weights.
    pub codes: Option<CodeTable>,
}

/// Output channels of one CONV product. The array computes them together.
pub(super) const JOB_OUTPUTS: u32 = 128;
/// Output channels that one store writes: the results of two CONV units.
const TILE_OUTPUTS: u32 = 2 * JOB_OUTPUTS;
/// Input channels of one line of 4-bit weights.
pub(super) const LINE_INPUTS: u32 = 64;
/// The CONV registers are known for passes of this many input channels or more.
pub(super) const MIN_PASS_INPUTS: u32 = 512;
/// Input channels of a row in the transpose of group scales, and of a pass that uses it. The
/// last pass can have fewer channels, and then uses only the first scales of each row.
const GROUP_PASS_INPUTS: u32 = 512;
/// Rows that the batch field of the CONV registers can hold.
pub(super) const MAX_ROWS: u32 = 1 << 10;
/// The array writes the partial sums of this many rows or more.
const PARTIAL_ROWS: u32 = 8;
/// Partial sum tensors for each CONV unit: one in use, and one for the next outputs.
const PARTIALS_PER_UNIT: u32 = 2;
/// Output channels that one TENG job looks up.
const LOOKUP_ROWS: u32 = 64;

pub(super) const DAU_UNITS: [EuId; 4] = [EuId::Dau0, EuId::Dau1, EuId::Dau2, EuId::Dau3];
pub(super) const CONV_UNITS: [EuId; 4] = [EuId::Conv3, EuId::Conv2, EuId::Conv1, EuId::Conv0];
pub(super) const TENG_UNITS: [EuId; 4] = [EuId::Teng0, EuId::Teng1, EuId::Teng2, EuId::Teng3];
pub(super) const SDMA_UNITS: [EuId; 2] = [EuId::Sdma1, EuId::Sdma0];

/// Where a matmul finds its activations.
#[derive(Clone, Copy)]
pub(super) enum Input {
    Dram {
        pointers: ArgumentPointers,
        /// The load starts when this tensor is complete.
        after: Option<TensorId>,
        /// Later segments also use the loaded activations.
        keep: bool,
    },
    Ocm(Tensor),
}

/// Where the data of a matmul is.
pub(super) struct Places {
    pub input: Input,
    pub weights: ArgumentPointers,
    pub scales: Option<ArgumentPointers>,
    /// None if the kernel has no constants.
    pub constants: Option<u32>,
    /// Start of the data of this matmul in the constants.
    pub constants_at: u32,
    /// Later segments use the results in OCM.
    pub keep: bool,
    pub output: Option<ArgumentPointers>,
}

/// The activations and the results of a matmul in OCM.
pub(super) struct InOcm {
    pub input: Tensor,
    /// One tensor with all results, if later jobs use it.
    pub output: Option<Tensor>,
}

/// A value in DRAM and the tensor that holds its loaded byte offset.
#[derive(Clone, Copy)]
pub(super) struct Placed {
    pointers: ArgumentPointers,
    pub offset: Tensor,
}

impl Placed {
    pub fn address(&self) -> DramAddress {
        DramAddress {
            pointer_at: self.pointers.data * POINTER_BYTES,
            offset_at: Some(self.offset.address),
            start: None,
            crc: 0,
        }
    }
}

/// Rows of the batch that one segment calculates.
#[derive(Clone, Copy)]
pub(super) struct Rows {
    pub first: u32,
    pub count: u32,
}

/// OCM for the weights of one CONV product, and for their codes and scales.
struct Bank {
    weights: Tensor,
    codes: Option<Tensor>,
    scales: Option<BankScales>,
}

struct BankScales {
    loaded: Tensor,
    passes: Vec<PassScales>,
}

/// The scales of one pass after each DAU job.
struct PassScales {
    packed: Option<Tensor>,
    transposed: Option<Tensor>,
    params: Tensor,
}

impl MatMul {
    pub(super) fn check(&self) -> Result<(), String> {
        // The container format is known for these two only.
        if self.cores != 1 && self.cores != 4 {
            return Err(format!(
                "{} cores are not supported: use 1 or 4",
                self.cores
            ));
        }
        if self.format.line_inputs() != LINE_INPUTS {
            return Err("a matmul needs 4-bit weights".into());
        }
        if !self.format.is_known() {
            return Err("the CONV units are not known to support these scales".into());
        }
        if self.has_scales() {
            let step = self.format.input_step();
            if self.inputs == 0 || !self.inputs.is_multiple_of(step) {
                return Err(format!("inputs must be a multiple of {step}"));
            }
        } else if self.inputs < MIN_PASS_INPUTS || !self.inputs.is_multiple_of(LINE_INPUTS) {
            return Err(format!(
                "inputs must be a multiple of {LINE_INPUTS}, and {MIN_PASS_INPUTS} or more"
            ));
        }
        let step = TILE_OUTPUTS * self.cores;
        if self.outputs == 0 || !self.outputs.is_multiple_of(step) {
            return Err(format!("outputs must be a multiple of {step}"));
        }
        if self.batch == 0 {
            return Err("batch must be 1 or more".into());
        }
        if let Format::Groups {
            group,
            scale,
            order: ScaleOrder::Outputs,
            ..
        } = self.format
        {
            if (group, scale) != (Group::Of128, ScaleType::Fp32) {
                return Err("scales of this type must be in the order of the CONV units".into());
            }
        }
        if let Format::S8 { scale } = self.format {
            if !scale.is_finite() || scale <= 0.0 {
                return Err("scale must be a positive number".into());
            }
        }
        Ok(())
    }

    pub(super) fn has_scales(&self) -> bool {
        self.format.scales().is_some()
    }

    fn input_row_bytes(&self) -> u32 {
        self.inputs * bytes_of(self.format.input())
    }

    fn output_bytes(&self) -> u32 {
        bytes_of(self.format.output())
    }

    /// Bytes of 4-bit weights for one output channel.
    fn weight_row_bytes(&self) -> u32 {
        self.inputs / 2
    }

    /// Bytes of the weight argument for one output channel.
    fn argument_row_bytes(&self) -> u32 {
        match self.codes {
            Some(_) => self.inputs / 4,
            None => self.weight_row_bytes(),
        }
    }

    /// Bytes of the group scales for `inputs` channels of one output.
    fn scale_row_bytes(scales: Scales, inputs: u32) -> u32 {
        inputs / scales.group * bytes_of(scales.element)
    }

    /// Zero offsets, then scales, for the channels of one CONV product.
    pub(super) fn params(scale: f32) -> Vec<u8> {
        let mut out = Vec::new();
        for value in [0.0, scale] {
            for _ in 0..JOB_OUTPUTS {
                out.extend(value.to_le_bytes());
            }
        }
        out
    }

    /// The kernel as an assembly module with the inputs `a`, `w` and `scales`, and the output
    /// `out`. Only a format with group scales has the input `scales`.
    pub fn module(&self) -> Result<Module, String> {
        let stage = Stage {
            matmul: *self,
            input: "a".into(),
            weights: "w".into(),
            scales: self.format.scales().map(|_| "scales".into()),
            output: "out".into(),
        };
        let fused = Fused {
            name: "matmul".into(),
            stages: vec![stage],
            outputs: vec!["out".into()],
        };
        fused.module()
    }

    /// The code table, then the parameters of the products.
    pub(super) fn constants(&self) -> Vec<u8> {
        let mut constants = self.codes.map_or(Vec::new(), |table| table.bytes());
        if let Format::S8 { scale } = self.format {
            constants.extend(Self::params(scale));
        }
        constants
    }

    pub(super) fn input_argument(&self, name: &str) -> Argument {
        Argument {
            name: name.into(),
            element: self.format.input(),
            shape: vec![self.batch, self.inputs],
        }
    }

    pub(super) fn weights_argument(&self, name: &str) -> Argument {
        Argument {
            name: name.into(),
            element: ElementType::U8,
            shape: vec![self.outputs, self.argument_row_bytes()],
        }
    }

    /// Input channels that the scale argument has space for. A transpose reads complete rows.
    fn scale_inputs(&self) -> u32 {
        match self.format.transposes_scales() {
            true => self.inputs.next_multiple_of(GROUP_PASS_INPUTS),
            false => self.inputs,
        }
    }

    /// The argument for the group scales, if the format has them.
    pub(super) fn scales_argument(&self, name: &str) -> Option<Argument> {
        self.format.scales().map(|scales| Argument {
            name: name.into(),
            element: scales.element,
            shape: match (self.outputs, self.scale_inputs() / scales.group) {
                (outputs, groups) if self.format.transposes_scales() => vec![outputs, groups],
                (outputs, groups) => vec![outputs / JOB_OUTPUTS, groups, JOB_OUTPUTS],
            },
        })
    }

    pub(super) fn output_argument(&self, name: &str) -> Argument {
        Argument {
            name: name.into(),
            element: self.format.output(),
            shape: vec![self.batch, self.outputs],
        }
    }

    /// Start and width of the input channels of each pass.
    fn passes(&self) -> Vec<(u32, u32)> {
        if self.has_scales() {
            let most = match self.format.transposes_scales() {
                true => GROUP_PASS_INPUTS,
                false => self.format.bank_inputs(),
            };
            let starts = (0..self.inputs).step_by(most as usize);
            return starts
                .map(|start| (start, most.min(self.inputs - start)))
                .collect();
        }
        let mut passes = Vec::new();
        let mut start = 0;
        while start < self.inputs {
            let left = self.inputs - start;
            let mut width = left.min(self.format.bank_inputs());
            // Leave sufficient channels for the last pass.
            if left > width && left - width < MIN_PASS_INPUTS {
                width = left - MIN_PASS_INPUTS;
            }
            passes.push((start, width));
            start += width;
        }
        passes
    }

    /// Products of one core. Each has `JOB_OUTPUTS` outputs.
    fn products(&self) -> u32 {
        self.outputs / self.cores / JOB_OUTPUTS
    }

    /// Partial sum tensors that a core uses.
    fn partials(&self) -> u32 {
        if self.passes().len() == 1 {
            return 0;
        }
        self.products()
            .min(PARTIALS_PER_UNIT * CONV_UNITS.len() as u32)
    }

    /// Divide the batch into parts that fit in `free` bytes of OCM together with the weights.
    pub(super) fn row_tiles(&self, free: u32) -> Result<Vec<Rows>, String> {
        let output_row = self.outputs / self.cores * self.output_bytes();
        let row = self.input_row_bytes() + output_row;
        let data = |rows: u32| {
            let rows_bytes = (rows * row).next_multiple_of(BEAT_BYTES);
            rows_bytes + self.partials() * partial_bytes(rows)
        };
        let bank: u32 = self.bank_sizes().iter().sum();
        let constants = self.constants().len() as u32;
        let smallest = self.batch.min(PARTIAL_ROWS);
        // Use as many banks as the CONV units need to load and compute at the same time.
        let mut banks = self.products().min(2 * CONV_UNITS.len() as u32);
        while banks > 1 && constants + banks * bank + data(smallest) > free {
            banks /= 2;
        }
        let used = constants + banks * bank;
        if used + data(smallest) > free {
            let needed = used + data(smallest);
            return Err(format!(
                "a matmul needs {needed} bytes of OCM, but {free} are available"
            ));
        }
        let mut most = self.batch.min(MAX_ROWS);
        if used + data(most) > free {
            most = (free - used) / data(PARTIAL_ROWS) * PARTIAL_ROWS;
        }
        let parts = self.batch.div_ceil(most);
        // Only the last part can have an incomplete group of rows.
        let count = self.batch.div_ceil(parts).next_multiple_of(PARTIAL_ROWS);
        let mut tiles = Vec::new();
        for first in (0..self.batch).step_by(count as usize) {
            let count = count.min(self.batch - first);
            tiles.push(Rows { first, count });
        }
        Ok(tiles)
    }

    /// Add the jobs that calculate the outputs of one core to the open segment.
    pub(super) fn lower(
        &self,
        kernel: &mut Kernel,
        places: &Places,
        rows: Rows,
        core: u32,
    ) -> Result<InOcm, String> {
        let batch = rows.count;
        let output_bytes = self.output_bytes();
        let input = match places.input {
            Input::Ocm(tensor) => tensor,
            Input::Dram {
                pointers,
                after,
                keep,
            } => {
                let activations = place(kernel, SDMA_UNITS[1], pointers)?;
                self.load_input(kernel, activations, rows, after, keep)?
            }
        };
        let (constants, mut constants_at) = (places.constants, places.constants_at);
        let mut table = None;
        if let Some(codes) = self.codes {
            let bytes = codes.bytes();
            table = Some(load_constant(kernel, constants, constants_at, &bytes)?);
            constants_at += bytes.len() as u32;
        }
        let params = match self.format {
            Format::S8 { scale } => {
                let params = Self::params(scale);
                Some(load_constant(kernel, constants, constants_at, &params)?)
            }
            Format::Groups { .. } | Format::Nvfp4 { .. } | Format::Bf16 { .. } => None,
        };
        let weights = place(kernel, SDMA_UNITS[0], places.weights)?;
        let scales = match places.scales {
            Some(pointers) => Some(place(kernel, SDMA_UNITS[0], pointers)?),
            None => None,
        };
        let passes = self.passes();

        let tiles = self.outputs / self.cores / TILE_OUTPUTS;
        let first_tile = core * tiles;
        let products = self.products();
        let mut results = Vec::new();
        let mut kept = None;
        let tile_bytes = TILE_OUTPUTS * output_bytes;
        let job_bytes = JOB_OUTPUTS * output_bytes;
        let mut result_stride = tile_bytes;
        if places.keep {
            let all = kernel.kept_tensor(batch * self.outputs * output_bytes)?;
            for tile in 0..tiles {
                let address = all.address + (first_tile + tile) * tile_bytes;
                results.push(Tensor { address, ..all });
            }
            result_stride = self.outputs * output_bytes;
            kept = Some(all);
        } else {
            for _ in 0..tiles {
                results.push(kernel.tensor(batch * tile_bytes)?);
            }
        }
        let partial_bytes = partial_bytes(batch);
        let mut partials = Vec::new();
        for _ in 0..self.partials() {
            partials.push(kernel.tensor(partial_bytes)?);
        }
        let banks = self.banks(kernel, products)?;

        for product in 0..products {
            let bank = &banks[product as usize % banks.len()];
            let index = 2 * first_tile + product;
            self.load_weights(kernel, weights, index, bank);
            if let (Some(table), Some(codes)) = (&table, bank.codes) {
                self.look_up(kernel, table, codes, bank.weights, index);
            }
            if let (Some(scales), Some(tensors)) = (scales, &bank.scales) {
                self.load_scales(kernel, scales, index, tensors.loaded);
                self.arrange_scales(kernel, index, tensors);
            }
            let result = results[product as usize / 2];
            let address = result.address + product % 2 * job_bytes;
            let result = Write {
                tensor: result.id,
                view: View::rows(address, job_bytes, result_stride, batch),
            };
            let unit = pick(&CONV_UNITS, product);
            for (index, &(start, width)) in passes.iter().enumerate() {
                let (pass, output) = if passes.len() == 1 {
                    (Pass::Whole, result.clone())
                } else {
                    let sums = partials[product as usize % partials.len()];
                    let view = View::line(sums.address, partial_bytes);
                    let (tensor, at) = (sums.id, view.clone());
                    let partial = Write { tensor, view };
                    if index == 0 {
                        (Pass::First, partial)
                    } else if index + 1 < passes.len() {
                        (Pass::Middle, partial)
                    } else {
                        let sums = Read { tensor, view: at };
                        (Pass::Last { sums }, result.clone())
                    }
                };
                let params = match (&params, &bank.scales) {
                    (Some(params), _) => params.clone(),
                    (None, Some(scales)) => {
                        let Tensor { id, address } = scales.passes[index].params;
                        let view = View::line(address, self.params_bytes(width));
                        Read { tensor: id, view }
                    }
                    (None, None) => return Err("a product has no scales".into()),
                };
                let input_bytes = bytes_of(self.format.input());
                let job = ConvJob {
                    format: self.format,
                    pass,
                    weights: Read {
                        tensor: bank.weights.id,
                        view: weight_order(
                            bank.weights.address + start / 2,
                            self.weight_row_bytes(),
                            width / LINE_INPUTS,
                        ),
                    },
                    params,
                    input: Read {
                        tensor: input.id,
                        view: View::rows(
                            input.address + start * input_bytes,
                            width * input_bytes,
                            self.input_row_bytes(),
                            batch,
                        ),
                    },
                    output,
                    batch,
                    input_channels: width,
                    output_channels: JOB_OUTPUTS,
                };
                kernel.push(unit, Job::Conv(job));
            }
        }

        let in_ocm = InOcm {
            input,
            output: kept,
        };
        // An SDMA unit runs its jobs in order. A store that waits for a product must not
        // delay the load of other weights.
        let Some(output) = places.output else {
            return Ok(in_ocm);
        };
        let output = place(kernel, SDMA_UNITS[0], output)?;
        for (tile, result) in results.iter().enumerate() {
            let row = self.outputs * output_bytes;
            let start = rows.first * row + (first_tile + tile as u32) * tile_bytes;
            let store = Job::Store {
                from: Read {
                    tensor: result.id,
                    view: View::rows(result.address, tile_bytes, result_stride, batch),
                },
                to: output.address(),
                offset: Some(output.offset.id),
                after: None,
                target: View::rows(start, tile_bytes, row, batch),
            };
            kernel.push(pick(&SDMA_UNITS, tile as u32), store);
        }
        Ok(in_ocm)
    }

    /// Bytes of the zero offsets and the group scales of one pass.
    fn params_bytes(&self, inputs: u32) -> u32 {
        let row = |scales| Self::scale_row_bytes(scales, inputs);
        let zeros = size_of::<f32>() as u32;
        JOB_OUTPUTS * (zeros + self.format.scales().map_or(0, row))
    }

    /// Sizes of the tensors of a bank: the weights, the codes, and the scales after each step.
    fn bank_sizes(&self) -> Vec<u32> {
        let mut sizes = vec![JOB_OUTPUTS * self.weight_row_bytes()];
        if self.codes.is_some() {
            sizes.push(JOB_OUTPUTS * self.code_stride());
        }
        if let Some(scales) = self.format.scales() {
            sizes.push(JOB_OUTPUTS * Self::scale_row_bytes(scales, self.scale_inputs()));
            let row = Self::scale_row_bytes(scales, GROUP_PASS_INPUTS);
            for (_, inputs) in self.passes() {
                if self.format.transposes_scales() {
                    if row < BEAT_BYTES {
                        sizes.push(JOB_OUTPUTS * row);
                    }
                    sizes.push(JOB_OUTPUTS * row);
                }
                sizes.push(self.params_bytes(inputs));
            }
        }
        sizes
    }

    /// Bytes that a load gets from the weight argument for one product.
    fn product_bytes(&self) -> u32 {
        JOB_OUTPUTS * self.argument_row_bytes()
    }

    /// Bytes of the scale argument for one product.
    fn product_scale_bytes(&self) -> u32 {
        let row = |scales| Self::scale_row_bytes(scales, self.scale_inputs());
        JOB_OUTPUTS * self.format.scales().map_or(0, row)
    }

    /// Tensors for the weights of `products`, or of as many as fit. Later products use them
    /// again.
    fn banks(&self, kernel: &mut Kernel, products: u32) -> Result<Vec<Bank>, String> {
        let free = kernel.free_bytes();
        let mut banks = Vec::new();
        for group in kernel.groups_that_fit(&self.bank_sizes(), products, free)? {
            let mut tensors = group.into_iter();
            let mut next = || tensors.next().ok_or("a bank has too few tensors");
            let weights = next()?;
            let codes = self.codes.map(|_| next()).transpose()?;
            let mut scales = None;
            if let Some(format) = self.format.scales() {
                let loaded = next()?;
                let mut passes = Vec::new();
                let row = Self::scale_row_bytes(format, GROUP_PASS_INPUTS);
                let transposes = self.format.transposes_scales();
                for _ in self.passes() {
                    passes.push(PassScales {
                        packed: (transposes && row < BEAT_BYTES)
                            .then(&mut next)
                            .transpose()?,
                        transposed: transposes.then(&mut next).transpose()?,
                        params: next()?,
                    });
                }
                scales = Some(BankScales { loaded, passes });
            }
            banks.push(Bank {
                weights,
                codes,
                scales,
            });
        }
        Ok(banks)
    }

    /// Load the group scales of a product.
    fn load_scales(&self, kernel: &mut Kernel, from: Placed, index: u32, loaded: Tensor) {
        let bytes = self.product_scale_bytes();
        let load = Job::Load {
            from: from.address(),
            offset: Some(from.offset.id),
            after: None,
            source: View::line(index * bytes, bytes),
            to: Write {
                tensor: loaded.id,
                view: View::line(loaded.address, bytes),
            },
        };
        kernel.push(pick(&SDMA_UNITS, index), load);
    }

    /// Put the group scales of each pass of one product in the order of the CONV units.
    fn arrange_scales(&self, kernel: &mut Kernel, index: u32, tensors: &BankScales) {
        /// Outputs that are next to each other in one beat after the transpose.
        const NEXT_OUTPUTS: u32 = 16;
        let Some(scales) = self.format.scales() else {
            return;
        };
        let loaded = tensors.loaded;
        let stride = Self::scale_row_bytes(scales, self.scale_inputs());
        let passes = self.passes();
        for (pass, (&(start, inputs), step)) in passes.iter().zip(&tensors.passes).enumerate() {
            let unit = pick(&DAU_UNITS, index * passes.len() as u32 + pass as u32);
            let row = Self::scale_row_bytes(scales, GROUP_PASS_INPUTS);
            let bytes = JOB_OUTPUTS * row;
            let mut arrange = |arrange, input: (Tensor, View), output: (Tensor, View)| {
                let input = Read {
                    tensor: input.0.id,
                    view: input.1,
                };
                let output = Write {
                    tensor: output.0.id,
                    view: output.1,
                };
                let job = ArrangeJob {
                    arrange,
                    input,
                    output,
                };
                kernel.push(unit, Job::Arrange(job));
            };
            let used = JOB_OUTPUTS * Self::scale_row_bytes(scales, inputs);
            let params = View::line(step.params.address, self.params_bytes(inputs));
            let params = (step.params, params);
            let before = Self::scale_row_bytes(scales, start);
            let Some(to) = step.transposed else {
                let at = loaded.address + JOB_OUTPUTS * before;
                arrange(Arrange::AddZeros, (loaded, View::line(at, used)), params);
                continue;
            };
            let at = loaded.address + before;
            let mut data = (loaded, View::rows(at, row, stride, JOB_OUTPUTS));
            if let Some(packed) = step.packed {
                let rows = View::rows(packed.address, row, row, JOB_OUTPUTS);
                arrange(Arrange::Pack, data, (packed, rows));
                data = (packed, View::line(packed.address, bytes));
            }
            // A transpose reads one block of outputs, and writes a beat to each block of groups.
            let block = NEXT_OUTPUTS.min(BEAT_BYTES / bytes_of(scales.element));
            let blocks = JOB_OUTPUTS / block;
            let transposed = View {
                address: to.address,
                line_bytes: BEAT_BYTES,
                loops: vec![
                    Loop {
                        stride: blocks * BEAT_BYTES,
                        count: block * row / BEAT_BYTES,
                    },
                    Loop {
                        stride: BEAT_BYTES,
                        count: blocks,
                    },
                ],
            };
            arrange(Arrange::Transpose(scales.element), data, (to, transposed));
            let data = (to, View::line(to.address, used));
            arrange(Arrange::AddZeros, data, params);
        }
    }

    /// Bytes from one row of codes to the next in OCM.
    fn code_stride(&self) -> u32 {
        self.argument_row_bytes().next_multiple_of(BEAT_BYTES)
    }

    /// Load the activations. Both SDMA units share the rows of a batch.
    pub(super) fn load_input(
        &self,
        kernel: &mut Kernel,
        activations: Placed,
        rows: Rows,
        after: Option<TensorId>,
        keep: bool,
    ) -> Result<Tensor, String> {
        let start = rows.first * self.input_row_bytes();
        let bytes = rows.count * self.input_row_bytes();
        let input = if keep {
            kernel.kept_tensor(bytes)?
        } else {
            kernel.tensor(bytes)?
        };
        let parts = SDMA_UNITS.len() as u32;
        let part_bytes = if rows.count == 1 {
            bytes
        } else {
            rows.count.div_ceil(parts) * self.input_row_bytes()
        };
        for part in 0..bytes.div_ceil(part_bytes) {
            let at = part * part_bytes;
            let bytes = part_bytes.min(bytes - at);
            let load = Job::Load {
                from: activations.address(),
                offset: Some(activations.offset.id),
                after,
                source: View::line(start + at, bytes),
                to: Write {
                    tensor: input.id,
                    view: View::line(input.address + at, bytes),
                },
            };
            kernel.push(pick(&SDMA_UNITS, part), load);
        }
        Ok(input)
    }

    /// Load the weights of a product, or their codes.
    fn load_weights(&self, kernel: &mut Kernel, weights: Placed, index: u32, bank: &Bank) {
        let row = self.argument_row_bytes();
        let start = index * self.product_bytes();
        let (source, to) = match bank.codes {
            Some(codes) => {
                let view = View::rows(codes.address, row, self.code_stride(), JOB_OUTPUTS);
                let source = View::rows(start, row, row, JOB_OUTPUTS);
                (
                    source,
                    Write {
                        tensor: codes.id,
                        view,
                    },
                )
            }
            None => {
                let view = View::line(bank.weights.address, JOB_OUTPUTS * row);
                let tensor = bank.weights.id;
                (View::line(start, JOB_OUTPUTS * row), Write { tensor, view })
            }
        };
        let load = Job::Load {
            from: weights.address(),
            offset: Some(weights.offset.id),
            after: None,
            source,
            to,
        };
        kernel.push(pick(&SDMA_UNITS, index), load);
    }

    /// Replace the codes of one product with weights. Two TENG units share the rows.
    fn look_up(
        &self,
        kernel: &mut Kernel,
        table: &Read,
        codes: Tensor,
        weights: Tensor,
        index: u32,
    ) {
        let parts = JOB_OUTPUTS / LOOKUP_ROWS;
        for part in 0..parts {
            let first = part * LOOKUP_ROWS;
            let rows = |address, line, stride| {
                View::rows(address + first * stride, line, stride, LOOKUP_ROWS)
            };
            let row = self.weight_row_bytes();
            let job = LookupJob {
                table: table.clone(),
                codes: Read {
                    tensor: codes.id,
                    view: rows(codes.address, self.argument_row_bytes(), self.code_stride()),
                },
                output: Write {
                    tensor: weights.id,
                    view: rows(weights.address, row, row),
                },
            };
            let unit = pick(&TENG_UNITS, index * parts + part);
            kernel.push(unit, Job::Lookup(job));
        }
    }
}

/// The array takes one line of input channels for 16 output channels at a time. `row` is the
/// distance between output channels in bytes.
pub(super) fn weight_order(address: u32, row: u32, lines: u32) -> View {
    const GROUP: u32 = 16;
    const LINE: u32 = BEAT_BYTES;
    View {
        address,
        line_bytes: LINE,
        loops: vec![
            Loop {
                stride: row,
                count: GROUP,
            },
            Loop {
                stride: LINE,
                count: lines,
            },
            Loop {
                stride: row * GROUP,
                count: JOB_OUTPUTS / GROUP,
            },
        ],
    }
}

/// The order for BF16 weights: 8 output channels at a time.
pub(super) fn wide_weight_order(address: u32, row: u32, lines: u32) -> View {
    const GROUP: u32 = 8;
    let level = |stride, count| Loop { stride, count };
    let mut loops = vec![
        level(row, GROUP),
        level(BEAT_BYTES, lines),
        level(row * GROUP, JOB_OUTPUTS / GROUP),
    ];
    // The unit does not permit an outer loop after a loop with one iteration.
    loops.retain(|l| l.count > 1);
    View {
        address,
        line_bytes: BEAT_BYTES,
        loops,
    }
}

/// Bytes of the partial sums of one product.
pub(super) fn partial_bytes(rows: u32) -> u32 {
    JOB_OUTPUTS * rows.next_multiple_of(PARTIAL_ROWS) * size_of::<f32>() as u32
}

pub(super) fn pick(units: &[EuId], index: u32) -> EuId {
    units[index as usize % units.len()]
}

/// Load the byte offset that the runtime supplies for an argument.
pub(super) fn place(
    kernel: &mut Kernel,
    unit: EuId,
    pointers: ArgumentPointers,
) -> Result<Placed, String> {
    const BYTES: u32 = 4;
    let offset = kernel.tensor(BYTES)?;
    let load = Job::Load {
        from: DramAddress {
            pointer_at: pointers.offset * POINTER_BYTES,
            offset_at: None,
            start: None,
            crc: 0,
        },
        offset: None,
        after: None,
        source: View::line(0, BYTES),
        to: Write {
            tensor: offset.id,
            view: View::line(offset.address, BYTES),
        },
    };
    kernel.push(unit, load);
    Ok(Placed { pointers, offset })
}

/// Load `data`, which is at `start` in the constants.
pub(super) fn load_constant(
    kernel: &mut Kernel,
    pointer: Option<u32>,
    start: u32,
    data: &[u8],
) -> Result<Read, String> {
    let pointer = pointer.ok_or("the kernel has no constants")?;
    let bytes = data.len() as u32;
    let tensor = kernel.tensor(bytes)?;
    let view = View::line(tensor.address, bytes);
    let load = Job::Load {
        from: DramAddress {
            pointer_at: pointer * POINTER_BYTES,
            offset_at: None,
            start: None,
            crc: crc32_mpeg2(data),
        },
        offset: None,
        after: None,
        source: View::line(start, bytes),
        to: Write {
            tensor: tensor.id,
            view: view.clone(),
        },
    };
    kernel.push(SDMA_UNITS[1], load);
    Ok(Read {
        tensor: tensor.id,
        view,
    })
}
