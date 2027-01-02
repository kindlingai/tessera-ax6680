//! Operations of the kernel language. Each one makes one job for a unit.

use super::parse::{Element, Job as Call};
use super::run::Machine;
use super::value::{copy_views, whole_bytes, Place, RowsOf, Selection, Slice};
use crate::asm::{ElementType, PARAMS};
use crate::compile::error::Result;
use crate::compile::function::{Function, TABLE_BYTES};
use crate::compile::fused::pointers;
use crate::compile::kernel::{
    Arrange, ArrangeJob, ConvJob, DramAddress, FunctionJob, Job, Join, LookupJob, Loop, Pass, Read,
    SelectedRows, TensorId, VectorJob, VectorOp, View, Write, BEAT_BYTES, POINTER_BYTES,
};
use crate::compile::matmul::{
    load_constant, partial_bytes, place, weight_order, wide_weight_order, FloatType, Format,
    MatMul, Weights, CONV_UNITS, DAU_UNITS, JOB_OUTPUTS, MAX_ROWS, MIN_PASS_INPUTS, SDMA_UNITS,
    TENG_UNITS,
};
use crate::compile::vector::function_table;
use crate::{pack_lut_fp8_e4m3, DEFAULT_S4_LUT_FP8_E4M3};

pub(super) const S32: Element = Element::Whole(ElementType::S32);
const U8: Element = Element::Whole(ElementType::U8);
const BF16: Element = Element::Whole(ElementType::BF16);
const FP32: Element = Element::Whole(ElementType::FP32);
const FP8: Element = Element::Whole(ElementType::FP8_E4M3);
/// Bytes of the zero offsets before the scales of a product.
const ZERO_BYTES: u32 = JOB_OUTPUTS * size_of::<f32>() as u32;
/// Input channels that a transpose arranges the scales of.
const TRANSPOSE_INPUTS: u32 = 512;
/// Bytes of a table with 256 entries of 16 bits.
const LOOKUP_TABLE_BYTES: u32 = 512;
/// A TENG unit counts the codes of a row with 16 bits.
const LOOKUP_ROW_BYTES: u32 = 1 << 16;

/// The data of a constant, and the type of the tensor that a load of it gives.
pub(super) fn constant(function: &str, operands: &[f64]) -> Result<(Vec<u8>, Element, Vec<u32>)> {
    let table = function
        .strip_prefix("teng.")
        .and_then(|name| name.strip_suffix("_table"));
    if let (Some(function), []) = (table.and_then(Function::parse), operands) {
        return Ok((function_table(function), U8, vec![TABLE_BYTES]));
    }
    if let ("sdma.words", [_, ..]) = (function, operands) {
        let mut data = Vec::new();
        for &operand in operands {
            let word = operand as i32;
            if f64::from(word) != operand {
                return Err(format!("{operand} is not an s32 value").into());
            }
            data.extend(word.to_le_bytes());
        }
        data.resize(data.len().next_multiple_of(BEAT_BYTES as usize), 0);
        return Ok((data, S32, vec![operands.len() as u32]));
    }
    let operands: Vec<f32> = operands.iter().map(|&operand| operand as f32).collect();
    match (function, &operands[..]) {
        // One element has the same value in a full beat.
        ("teng.value", [value]) => {
            let bits = (value.to_bits() >> 16) as u16;
            if f32::from_bits(u32::from(bits) << 16) != *value {
                return Err(format!("bf16 cannot hold {value}").into());
            }
            let beat = BEAT_BYTES as usize / size_of::<u16>();
            Ok((bits.to_le_bytes().repeat(beat), BF16, vec![1]))
        }
        ("teng.fp32", [value]) => {
            let beat = BEAT_BYTES as usize / size_of::<f32>();
            Ok((value.to_le_bytes().repeat(beat), FP32, vec![1]))
        }
        // Row r of the results of a product with this input is row r of the transposed weights.
        ("conv.identity", [size]) => square(*size, |row, column| row == column),
        // An output of a product with these weights is the sum of the inputs up to its position.
        ("conv.ones", [size]) => square(*size, |_, _| true),
        ("conv.running_sum", [size]) => square(*size, |row, column| column <= row),
        ("conv.scale", [scale]) => {
            if !scale.is_finite() || *scale <= 0.0 {
                return Err("a scale must be a positive number".into());
            }
            Ok((MatMul::params(*scale), FP32, vec![2, JOB_OUTPUTS]))
        }
        _ => Err(format!("no constant {function} has {} arguments", operands.len()).into()),
    }
}

/// A bf16 matrix that has 1 where `is_one(row, column)`, and 0 at other positions.
fn square(size: f32, is_one: impl Fn(u32, u32) -> bool) -> Result<(Vec<u8>, Element, Vec<u32>)> {
    let columns = size as u32;
    if columns as f32 != size || columns == 0 || !columns.is_multiple_of(16) {
        return Err(format!("{size} columns are not full beats of bf16").into());
    }
    let mut data = Vec::new();
    for row in 0..JOB_OUTPUTS {
        for column in 0..columns {
            let value: f32 = if is_one(row, column) { 1.0 } else { 0.0 };
            data.extend(&value.to_le_bytes()[2..]);
        }
    }
    Ok((data, BF16, vec![JOB_OUTPUTS, columns]))
}

fn read(slice: &Slice, view: View) -> Result<Read> {
    let tensor = slice.ocm()?;
    Ok(Read { tensor, view })
}

fn write(slice: &Slice, view: View) -> Result<Write> {
    let tensor = slice.ocm()?;
    Ok(Write { tensor, view })
}

fn expect_shape(name: &str, slice: &Slice, element: Element, shape: &[u32]) -> Result<()> {
    // A size of 1 does not change the data.
    let used = |shape: &[u32]| -> Vec<u32> { shape.iter().copied().filter(|&n| n > 1).collect() };
    if slice.element != element || used(&slice.shape()) != used(shape) {
        return Err(format!(
            "{name} is {}{:?}, but this job needs {}{shape:?}",
            slice.element.name(),
            slice.shape(),
            element.name()
        )
        .into());
    }
    Ok(())
}

/// The join that the last word of a job name gives.
fn join(op: &str) -> Result<Join> {
    match op.rsplit(['.', '_']).next() {
        Some("add") => Ok(Join::Add),
        Some("sub") => Ok(Join::Subtract),
        Some("min") => Ok(Join::Minimum),
        Some("max") => Ok(Join::Maximum),
        _ => Err(format!("{op} does not join two values").into()),
    }
}

/// The function between points that a job name starts with.
fn curve(op: &str) -> Result<Function> {
    match op.split(['.', '_']).nth(1) {
        Some("silu") => Ok(Function::Silu),
        Some("sigmoid") => Ok(Function::Sigmoid),
        _ => Err(format!("{op} is not a function between points").into()),
    }
}

impl Machine<'_> {
    /// Add one job. Its results go to `target`, or to a new tensor.
    pub fn job(&mut self, call: &Call, target: Option<Slice>, keep: bool) -> Result<Slice> {
        let op = call.op.as_str();
        let (tensors, values) = match call.operands.split_last() {
            Some((last, tensors)) if op.starts_with("conv.") => match self.list(last)? {
                Some(values) => (tensors, Some(weight_values(op, &values)?)),
                None => (call.operands.as_slice(), None),
            },
            _ => (call.operands.as_slice(), None),
        };
        let mut operands = Vec::new();
        for operand in tensors {
            operands.push(self.operand(operand)?);
        }
        match (op, operands.as_slice()) {
            ("load", [from]) => self.load(call, from, target, keep),
            ("store", [from]) => {
                let target = target.ok_or("the target of a store must be a part of an output")?;
                self.store(call, from, target)
            }
            ("dau.pack", [input]) => self.pack(call, input, target, keep),
            ("dau.transpose", [input]) => self.transpose(call, input, target, keep),
            ("dau.add_zeros", [input]) => self.add_zeros(call, input, target, keep),
            ("teng.mul", _) => self.vector(call, VectorOp::Multiply, &operands, target, keep),
            ("teng.div", _) => self.vector(call, VectorOp::Divide, &operands, target, keep),
            ("teng.add" | "teng.sub" | "teng.min" | "teng.max", _) => {
                self.vector(call, VectorOp::Join(join(op)?), &operands, target, keep)
            }
            ("teng.mul_add" | "teng.mul_sub" | "teng.mul_min" | "teng.mul_max", _) => {
                let op = VectorOp::MultiplyJoin(join(op)?);
                self.vector(call, op, &operands, target, keep)
            }
            ("teng.sqrt", _) => self.vector(call, VectorOp::SquareRoot, &operands, target, keep),
            ("teng.reciprocal", _) => {
                self.vector(call, VectorOp::Reciprocal, &operands, target, keep)
            }
            ("teng.sum", _) => {
                self.reduce(call, VectorOp::JoinRow(Join::Add), &operands, target, keep)
            }
            ("teng.row_min" | "teng.row_max", _) => {
                self.reduce(call, VectorOp::JoinRow(join(op)?), &operands, target, keep)
            }
            ("teng.sum_squares", _) => {
                self.reduce(call, VectorOp::SumSquares, &operands, target, keep)
            }
            ("teng.silu" | "teng.sigmoid", [table, input]) => {
                self.function(call, curve(op)?, [table, input], [None; 2], target, keep)
            }
            // The bound is for the value of the function.
            (
                "teng.silu_min" | "teng.silu_max" | "teng.sigmoid_min" | "teng.sigmoid_max",
                [table, input, bound],
            ) => {
                let more = [None, Some(bound)];
                self.function(call, curve(op)?, [table, input], more, target, keep)
            }
            ("teng.lookup", [table, codes]) => self.look_up(call, [table, codes], target, keep),
            // The input of exp2 is the product of the last two operands.
            ("teng.exp2", [table, input, factor]) => self.function(
                call,
                Function::Exp2,
                [table, input],
                [Some(factor), None],
                target,
                keep,
            ),
            ("teng.log2", [table, input]) => self.function(
                call,
                Function::Log2,
                [table, input],
                [None; 2],
                target,
                keep,
            ),
            _ => match op.strip_prefix("conv.") {
                Some(kind) => {
                    let target = target.ok_or("a product needs a target, such as y[..] = ...")?;
                    self.conv(call, kind, &operands, values, target)
                }
                None => Err(format!("no job {op} has {} operands", operands.len()).into()),
            },
        }
    }

    /// The target of a job, or a new tensor with the type and shape of the results.
    fn target(
        &mut self,
        target: Option<Slice>,
        element: Element,
        shape: &[u32],
        keep: bool,
    ) -> Result<Slice> {
        match target {
            Some(target) => {
                expect_shape("the target", &target, element, shape)?;
                Ok(target)
            }
            None => self.allocate(element, shape, keep),
        }
    }

    fn load(
        &mut self,
        call: &Call,
        from: &Slice,
        target: Option<Slice>,
        keep: bool,
    ) -> Result<Slice> {
        let module = self.module.ok_or("a load must be in a segment")?;
        let argument = match from.whole().place {
            Place::Dram(argument) | Place::From(RowsOf::Dram(argument), ..) => Some(argument),
            Place::At(..) | Place::From(RowsOf::At(..), ..) => None,
            Place::From(RowsOf::Constant(_), ..) => None,
            Place::Constant(index)
                if from.place != Place::Constant(index)
                    || (from.element, from.shape()) != self.constant_type(index)
                    || target.is_some()
                    || keep =>
            {
                None
            }
            Place::Constant(index) => {
                let constant = self.constant(index).clone();
                let pointer = Some(module.pointer(PARAMS)?);
                let loaded =
                    load_constant(&mut self.kernel, pointer, constant.start, &constant.data)?;
                return Ok(Slice {
                    place: Place::Ocm(loaded.tensor),
                    start_bits: u64::from(loaded.view.address) * 8,
                    ..from.clone()
                });
            }
            Place::OnChip(..) => return Err("only a channel can use another chip".into()),
            Place::Selected(_) | Place::Ocm(_) => return Err("the data is in OCM already".into()),
        };
        let is_output = argument.is_some_and(|a| a >= module.inputs.len());
        if argument.is_some_and(|a| self.stored.contains(&a)) {
            return Err("a segment cannot load an output that it stores".into());
        }
        let unit = self.unit("sdma", &SDMA_UNITS, call.unit.as_ref())?;
        // Another core can write the data at a loaded address.
        let loaded = match from.whole().place {
            Place::At(..) | Place::From(RowsOf::At(..), ..) => !self.is_fixed(from),
            _ => false,
        };
        let after = self.exchanged.filter(|_| is_output || loaded);
        let to = self.target(target, from.element, &from.shape(), keep)?;
        let (mut source, view) = copy_views(from, &to)?;
        let to_view = write(&to, view)?;
        let job = if let Place::Selected(selection) = from.place {
            Job::Gather {
                rows: self.selected_rows(from, selection)?,
                after,
                to: to_view,
            }
        } else {
            let (address, offset, first) = self.dram_address(from)?;
            source.address += first;
            Job::Load {
                from: address,
                offset,
                after,
                source,
                to: to_view,
            }
        };
        self.kernel.push(unit, job);
        if is_output && self.exchanged.is_some() {
            self.agreed.insert(to.ocm()?);
        }
        Ok(to)
    }

    /// Whether the data is in an input that no kernel of a resident block writes.
    fn is_fixed(&self, slice: &Slice) -> bool {
        let place = match slice.whole().place {
            Place::From(rows_of, ..) => rows_of.place(),
            place => place,
        };
        let row = self.bound.as_ref().and_then(|bound| bound.row(place));
        row.is_some_and(|row| self.header.fixed.contains(&row))
    }

    fn store(&mut self, call: &Call, from: &Slice, target: Slice) -> Result<Slice> {
        let module = self.module.ok_or("a store must be in a segment")?;
        let argument = match target.whole().place {
            Place::Dram(argument) | Place::From(RowsOf::Dram(argument), ..)
                if argument >= module.inputs.len() =>
            {
                Some(argument)
            }
            Place::At(..) | Place::From(RowsOf::At(..), ..) => None,
            _ => return Err("the target of a store must be a part of an output".into()),
        };
        let unit = self.unit("store", &SDMA_UNITS, call.unit.as_ref())?;
        let (source, view) = copy_views(from, &target)?;
        let from = read(from, source)?;
        let job = if let Place::Selected(selection) = target.place {
            let rows = self.selected_rows(&target, selection)?;
            let after = self.exchanged;
            Job::Scatter { from, rows, after }
        } else {
            let (address, offset, _) = self.dram_address(&target)?;
            Job::Store {
                from,
                to: address,
                offset,
                // Another core can still load the data that this replaces.
                after: self.exchanged,
                target: view,
            }
        };
        self.kernel.push(unit, job);
        self.stored.extend(argument);
        Ok(target)
    }

    fn selected_rows(&mut self, slice: &Slice, selection: Selection) -> Result<SelectedRows> {
        let (row, row_bytes, stride) = slice.selected_row()?;
        let (base, offset, first) = self.dram_address(&slice.whole())?;
        let order = View {
            address: selection.order_at,
            line_bytes: selection.count * S32.bits() / 8,
            loops: Vec::new(),
        };
        Ok(SelectedRows {
            order: Read {
                tensor: selection.order,
                view: order,
            },
            base,
            offset,
            first: first + row,
            row_bytes,
            stride,
            total: selection.total,
        })
    }

    /// The address of a tensor in DRAM, the tensor that the address depends on, and the number of
    /// bytes from the address to the data.
    fn dram_address(&mut self, slice: &Slice) -> Result<(DramAddress, Option<TensorId>, u32)> {
        match slice.place {
            Place::From(rows_of, start, start_at) => {
                let (address, tensor, first) = self.dram_address(&Slice {
                    place: rows_of.place(),
                    ..slice.clone()
                })?;
                let start = Some((start, start_at));
                Ok((DramAddress { start, ..address }, tensor, first))
            }
            Place::Dram(argument) => {
                let placed = self.placed(argument)?;
                Ok((placed.address(), Some(placed.offset.id), 0))
            }
            Place::At(tensor, pointer_at) => {
                let address = DramAddress {
                    pointer_at,
                    offset_at: None,
                    start: None,
                    crc: 0,
                };
                Ok((address, Some(tensor), 0))
            }
            Place::Constant(index) => {
                let module = self.module.ok_or("a load must be in a segment")?;
                let address = DramAddress {
                    pointer_at: module.pointer(PARAMS)? * POINTER_BYTES,
                    offset_at: None,
                    start: None,
                    crc: 0,
                };
                Ok((address, None, self.constant(index).start))
            }
            _ => Err("the data is not in DRAM".into()),
        }
    }

    /// The byte offset of a DRAM tensor. The first use in a segment loads it.
    fn placed(&mut self, argument: usize) -> Result<crate::compile::matmul::Placed> {
        if let Some(placed) = self.placed.get(&argument) {
            return Ok(*placed);
        }
        let module = self.module.ok_or("a load must be in a segment")?;
        let pointers = pointers(module, self.argument_name(argument))?;
        let unit = SDMA_UNITS[usize::from(argument == 0)];
        let placed = place(&mut self.kernel, unit, pointers)?;
        self.placed.insert(argument, placed);
        Ok(placed)
    }

    fn arrange(&mut self, call: &Call, arrange: Arrange, input: Read, output: Write) -> Result<()> {
        let unit = self.unit("dau", &DAU_UNITS, call.unit.as_ref())?;
        let job = ArrangeJob {
            arrange,
            input,
            output,
        };
        self.kernel.push(unit, Job::Arrange(job));
        Ok(())
    }

    fn pack(
        &mut self,
        call: &Call,
        input: &Slice,
        target: Option<Slice>,
        keep: bool,
    ) -> Result<Slice> {
        let from = input.rows()?;
        if from.line_bytes >= BEAT_BYTES || !BEAT_BYTES.is_multiple_of(from.line_bytes) {
            return Err(format!("only rows shorter than {BEAT_BYTES} bytes need a pack").into());
        }
        let to = self.target(target, input.element, &input.shape(), keep)?;
        // The unit copies lines. The steps of the output address close the gaps.
        let view = View::rows(
            to.line()?.address,
            from.line_bytes,
            from.line_bytes,
            from.lines(),
        );
        let (from, view) = (read(input, from)?, write(&to, view)?);
        self.arrange(call, Arrange::Pack, from, view)?;
        Ok(to)
    }

    fn transpose(
        &mut self,
        call: &Call,
        input: &Slice,
        target: Option<Slice>,
        keep: bool,
    ) -> Result<Slice> {
        /// Outputs that are next to each other in one beat of the results.
        const NEXT_OUTPUTS: u32 = 16;
        if input.element == BF16 {
            return self.transpose_bf16(call, input, target, keep);
        }
        let group = match input.element {
            FP32 => 128,
            FP8 => 16,
            other => return Err(format!("a transpose of {} is not known", other.name()).into()),
        };
        let groups = TRANSPOSE_INPUTS / group;
        expect_shape("the input", input, input.element, &[JOB_OUTPUTS, groups])?;
        let to = self.target(target, input.element, &[groups, JOB_OUTPUTS], keep)?;
        let element_bytes = input.element.bits() / 8;
        let row = groups * element_bytes;
        let block = NEXT_OUTPUTS.min(BEAT_BYTES / element_bytes);
        let blocks = JOB_OUTPUTS / block;
        let view = View {
            address: to.line()?.address,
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
        let from = match row < BEAT_BYTES {
            true => input.line().map_err(|e| format!("{e}: use dau.pack"))?,
            false => input.rows()?,
        };
        let (from, view) = (read(input, from)?, write(&to, view)?);
        let element = input.element.whole().ok_or("scales have full bytes")?;
        self.arrange(call, Arrange::Transpose(element), from, view)?;
        Ok(to)
    }

    /// Changes `[128, 16 * n]` to `[16 * n, 128]`. A job exchanges blocks of 16 rows and 16 columns.
    fn transpose_bf16(
        &mut self,
        call: &Call,
        input: &Slice,
        target: Option<Slice>,
        keep: bool,
    ) -> Result<Slice> {
        const BLOCK: u32 = BEAT_BYTES / 2;
        let columns = input.shape().last().map_or(0, |&n| n);
        if columns == 0 || !columns.is_multiple_of(BLOCK) {
            return Err(format!(
                "a transpose of bf16 needs a multiple of {BLOCK} columns, not {columns}"
            )
            .into());
        }
        expect_shape("the input", input, BF16, &[JOB_OUTPUTS, columns])?;
        let to = self.target(target, BF16, &[columns, JOB_OUTPUTS], keep)?;
        let parts = columns / BLOCK;
        let (rows, results) = (input.rows()?, to.rows()?);
        let (&[from_row], &[to_row]) = (&rows.loops[..], &results.loops[..]) else {
            return Err("a transpose needs rows with one stride".into());
        };
        let loops = |loops: &[(u32, u32)]| {
            let used = loops.iter().filter(|(_, count)| *count > 1);
            used.map(|&(stride, count)| Loop { stride, count })
                .collect()
        };
        let from = View {
            address: rows.address,
            line_bytes: BEAT_BYTES,
            loops: loops(&[(from_row.stride, JOB_OUTPUTS), (BEAT_BYTES, parts)]),
        };
        let view = View {
            address: results.address,
            line_bytes: BEAT_BYTES,
            loops: loops(&[
                (to_row.stride, BLOCK),
                (BEAT_BYTES, JOB_OUTPUTS / BLOCK),
                (BLOCK * to_row.stride, parts),
            ]),
        };
        let (from, view) = (read(input, from)?, write(&to, view)?);
        self.arrange(call, Arrange::Transpose(ElementType::BF16), from, view)?;
        Ok(to)
    }

    fn add_zeros(
        &mut self,
        call: &Call,
        input: &Slice,
        target: Option<Slice>,
        keep: bool,
    ) -> Result<Slice> {
        let from = input.line()?;
        let bytes = ZERO_BYTES + from.line_bytes;
        let to = self.target(target, U8, &[bytes], keep)?;
        let (from, view) = (read(input, from)?, write(&to, to.line()?)?);
        self.arrange(call, Arrange::AddZeros, from, view)?;
        Ok(to)
    }

    fn vector(
        &mut self,
        call: &Call,
        op: VectorOp,
        inputs: &[Slice],
        target: Option<Slice>,
        keep: bool,
    ) -> Result<Slice> {
        if inputs.len() != op.ports().len() {
            return Err(format!("{} needs {} operands", call.op, op.ports().len()).into());
        }
        let largest = inputs.iter().max_by_key(|i| i.elements());
        let largest = target.as_ref().or(largest);
        let shape = largest.ok_or("a job needs an operand")?.shape();
        let to = match target {
            Some(target) => target,
            None if inputs.iter().all(|i| i.element == BF16) => {
                self.allocate(BF16, &shape, keep)?
            }
            None => return Err("a job with fp32 operands needs a target".into()),
        };
        let row_bytes = to.rows()?.line_bytes;
        let whole = |slice: &Slice| slice.elements() == to.elements() && slice.line().is_ok();
        let single = |slice: &Slice| slice.elements() == 1;
        // Data without gaps is one row, because the unit reads full beats.
        let joined = row_bytes < BEAT_BYTES
            && whole(&to)
            && inputs.iter().all(|input| whole(input) || single(input));
        let mut reads = Vec::new();
        for input in inputs {
            let read = match joined && whole(input) {
                true => read(input, input.line()?)?,
                false => vector_operand(input, &shape)?,
            };
            reads.push((float(input)?, read));
        }
        let view = if joined { to.line()? } else { to.rows()? };
        let job = VectorJob {
            op,
            inputs: reads,
            output: (float(&to)?, write(&to, view)?),
        };
        let unit = self.unit("teng", &TENG_UNITS, call.unit.as_ref())?;
        self.kernel.push(unit, Job::Vector(job));
        Ok(to)
    }

    /// One value for each row.
    fn reduce(
        &mut self,
        call: &Call,
        op: VectorOp,
        inputs: &[Slice],
        target: Option<Slice>,
        keep: bool,
    ) -> Result<Slice> {
        let [input] = inputs else {
            return Err(format!("{} needs one operand", call.op).into());
        };
        let mut view = input.rows()?;
        let lines = view.lines();
        let beats = Loop {
            stride: BEAT_BYTES,
            count: view.line_bytes / BEAT_BYTES,
        };
        if view.loops.len() != 1 || beats.count == 0 {
            return Err(format!("{} needs two rows or more of full beats", call.op).into());
        }
        view.line_bytes = BEAT_BYTES;
        view.loops.push(beats);
        let to = self.target(target, FP32, &[lines, 1], keep)?;
        let job = VectorJob {
            op,
            inputs: vec![(float(input)?, read(input, view)?)],
            output: (FloatType::Fp32, write(&to, to.line()?)?),
        };
        let unit = self.unit("teng", &TENG_UNITS, call.unit.as_ref())?;
        self.kernel.push(unit, Job::Vector(job));
        Ok(to)
    }

    /// Replace each byte with the 4 weights of its entry in a table.
    fn look_up(
        &mut self,
        call: &Call,
        [table, codes]: [&Slice; 2],
        target: Option<Slice>,
        keep: bool,
    ) -> Result<Slice> {
        const WEIGHTS: u32 = 4;
        expect_shape("the table", table, U8, &[LOOKUP_TABLE_BYTES])?;
        let mut shape = codes.shape();
        expect_shape("the codes", codes, U8, &shape)?;
        let row = shape.last_mut().ok_or("the codes must have a row")?;
        *row *= WEIGHTS;
        let to = self.target(target, Element::Fp4, &shape, keep)?;
        // Data without gaps is one row, because each row has a fixed cost.
        let views = match (codes.line(), to.line()) {
            (Ok(from), Ok(into)) if from.line_bytes <= LOOKUP_ROW_BYTES => (from, into),
            _ => (codes.rows()?, to.rows()?),
        };
        let job = LookupJob {
            table: read(table, table.line()?)?,
            codes: read(codes, views.0)?,
            output: write(&to, views.1)?,
        };
        let unit = self.unit("teng", &TENG_UNITS, call.unit.as_ref())?;
        self.kernel.push(unit, Job::Lookup(job));
        Ok(to)
    }

    fn function(
        &mut self,
        call: &Call,
        function: Function,
        [table, input]: [&Slice; 2],
        [factor, bound]: [Option<&Slice>; 2],
        target: Option<Slice>,
        keep: bool,
    ) -> Result<Slice> {
        expect_shape("the table", table, U8, &[TABLE_BYTES])?;
        let to = match target {
            Some(to) if function.has_fractions() => {
                expect_shape("the target", &to, to.element, &input.shape())?;
                to
            }
            target => {
                expect_shape("the input", input, BF16, &input.shape())?;
                self.target(target, BF16, &input.shape(), keep)?
            }
        };
        if factor.is_some_and(|factor| factor.elements() != 1) {
            return Err("the factor of a function must be one element".into());
        }
        if bound.is_some_and(|bound| bound.elements() != 1) {
            return Err("the bound of a function must be one element".into());
        }
        let mut views = [input.rows()?, to.rows()?];
        // Data without gaps is one row, because the unit reads full beats.
        if let (true, Ok(from), Ok(into)) =
            (views[0].line_bytes < BEAT_BYTES, input.line(), to.line())
        {
            views = [from, into];
        }
        let [from, into] = views;
        let job = FunctionJob {
            function,
            table: read(table, table.line()?)?,
            input: (float(input)?, read(input, from)?),
            factor: match factor {
                Some(factor) => Some((float(factor)?, read(factor, factor.rows()?)?)),
                None => None,
            },
            bound: match bound {
                Some(bound) => Some((
                    join(&call.op)?,
                    (float(bound)?, read(bound, bound.rows()?)?),
                )),
                None => None,
            },
            output: (float(&to)?, write(&to, into)?),
        };
        let unit = self.unit("teng", &TENG_UNITS, call.unit.as_ref())?;
        self.kernel.push(unit, Job::Function(job));
        Ok(to)
    }

    fn conv(
        &mut self,
        call: &Call,
        kind: &str,
        operands: &[Slice],
        values: Option<[u32; 8]>,
        target: Slice,
    ) -> Result<Slice> {
        let (format, position) = match kind.split_once('.') {
            Some((format, position)) => (format, position),
            None => (kind, "whole"),
        };
        let (input, weights, params, sums) = match (position, operands) {
            ("last", [input, weights, params, sums]) => (input, weights, params, Some(sums)),
            ("whole" | "first" | "middle", [input, weights, params]) => {
                (input, weights, params, None)
            }
            _ => return Err(format!("no job {} has {} operands", call.op, operands.len()).into()),
        };
        let [batch, inputs] = input.shape()[..] else {
            return Err("the input of a product must have the shape [rows, inputs]".into());
        };
        if batch > MAX_ROWS {
            return Err(format!("a product can have {MAX_ROWS} rows or fewer").into());
        }
        let has_sums = matches!(position, "first" | "middle");
        let results = match target.element {
            FP32 => FloatType::Fp32,
            _ => FloatType::Bf16,
        };
        let s8 = Element::Whole(ElementType::S8);
        // Without a list, the weights have the values of s4.
        let values = values.unwrap_or(DEFAULT_S4_LUT_FP8_E4M3);
        let format = match format {
            "s8" => Format::S8 { scale: 1.0 },
            "g128" => Format::group128(values, results),
            "bf16" => Format::Bf16 { results },
            name => Format::named(name, values, results)
                .ok_or_else(|| format!("{name} is not a format of a product"))?,
        };
        let input_type = Element::Whole(format.input());
        let output_type = match format {
            Format::S8 { .. } => s8,
            _ => target.element,
        };
        let weight_type = match format {
            Format::Bf16 { .. } => BF16,
            Format::Nvfp4 { .. }
            | Format::Groups {
                weights: Weights::Mxfp4,
                ..
            } => Element::Fp4,
            Format::Groups {
                weights: Weights::Fp8 | Weights::Mxfp8,
                ..
            } => FP8,
            Format::S8 { .. } | Format::Groups { .. } => Element::S4,
        };
        let line = format.line_inputs();
        let step = format.input_step();
        let least = match format {
            Format::S8 { .. } => MIN_PASS_INPUTS,
            _ => step,
        };
        let most = format.bank_inputs();
        if matches!(format, Format::Bf16 { .. }) && position != "whole" {
            return Err("a product of bf16 weights must have all inputs in one job".into());
        }
        if !(least..=most).contains(&inputs) || !inputs.is_multiple_of(step) {
            return Err(format!(
                "a product of this format has from {least} to {most} inputs, in steps of {step}"
            )
            .into());
        }
        expect_shape("the input", input, input_type, &[batch, inputs])?;
        expect_shape("the weights", weights, weight_type, &[JOB_OUTPUTS, inputs])?;
        let params_view = params.line()?;
        let params_bytes = ZERO_BYTES + JOB_OUTPUTS * format.scale_bytes(inputs);
        if params_view.line_bytes != params_bytes {
            return Err(format!(
                "the scales have {} bytes, but this product needs {params_bytes}",
                params_view.line_bytes
            )
            .into());
        }
        let sums_view = |slice: &Slice| {
            let view = slice.line()?;
            if view.line_bytes != partial_bytes(batch) {
                return Err(format!(
                    "partial sums of {batch} rows need {} bytes",
                    partial_bytes(batch)
                ));
            }
            Ok(view)
        };
        let output = if has_sums {
            write(&target, sums_view(&target)?)?
        } else {
            if ![BF16, FP32].contains(&output_type) && !matches!(format, Format::S8 { .. }) {
                return Err("the results must be bf16 or fp32".into());
            }
            expect_shape("the target", &target, output_type, &[batch, JOB_OUTPUTS])?;
            write(&target, target.rows()?)?
        };
        let pass = match (position, sums) {
            ("last", Some(sums)) => Pass::Last {
                sums: read(sums, sums_view(sums)?)?,
            },
            ("first", _) => Pass::First,
            ("middle", _) => Pass::Middle,
            _ => Pass::Whole,
        };
        // The rows of a weight tensor are next to each other, or in a larger tensor.
        let row = whole_bytes(weights.dims.first().map_or(0, |d| d.stride_bits))?;
        let order = match format {
            Format::Bf16 { .. } => wide_weight_order,
            _ => weight_order,
        };
        let job = ConvJob {
            format,
            pass,
            weights: read(weights, order(weights.address()?, row, inputs / line))?,
            params: read(params, params_view)?,
            input: read(input, input.rows()?)?,
            output,
            batch,
            input_channels: inputs,
            output_channels: JOB_OUTPUTS,
        };
        let unit = self.unit("conv", &CONV_UNITS, call.unit.as_ref())?;
        self.kernel.push(unit, Job::Conv(job));
        Ok(target)
    }
}

/// An operand of a vector job. It has the shape of the results, one row for all rows, one element
/// for each row, or one element.
fn vector_operand(input: &Slice, shape: &[u32]) -> Result<Read> {
    // The shape of one element can be empty.
    let size = |shape: &[u32]| match shape.split_last() {
        Some((&row, outer)) => (outer.iter().product(), row),
        None => (1, 1),
    };
    let (rows, row): (u32, u32) = size(shape);
    let own = size(&input.shape());
    let mut view = input.rows()?;
    if own == (1, row) && rows > 1 && row > 1 {
        view.loops.push(Loop {
            stride: 0,
            count: rows,
        });
    } else if own != (rows, 1) && own != (1, 1) {
        expect_shape("an operand", input, input.element, shape)?;
    }
    read(input, view)
}

fn float(slice: &Slice) -> Result<FloatType> {
    match slice.element {
        BF16 => Ok(FloatType::Bf16),
        FP32 => Ok(FloatType::Fp32),
        other => Err(format!("a vector job cannot use {}", other.name()).into()),
    }
}

/// The table for the 16 values of the weights of a product, from the code -8 to the code 7.
fn weight_values(op: &str, values: &[f32]) -> Result<[u32; 8]> {
    if !op.starts_with("conv.g") {
        return Err(format!("{op} does not use a list of weight values").into());
    }
    Ok(pack_lut_fp8_e4m3(values)?)
}
