//! Tensors, jobs and OCM allocation of a kernel for one core.

use super::ahead::{Ahead, Exit};
use super::function::Function;
use super::matmul::{FloatType, Format};
use crate::asm::ElementType;
use crate::isa::EuId;
use std::collections::BTreeMap;
use std::ops::Range;

pub const BEAT_BYTES: u32 = 32;
/// OCM for the compute microcode of one segment. The IO microcode is before it.
pub const PROGRAMS_START: u32 = 0xbc00;
/// OCM for tensors, if the kernel does not set the size of its programs.
pub const OCM_START: u32 = 0x65c00;
pub const OCM_END: u32 = 0x70_0000;
/// Space for the compute microcode, if the kernel does not set it.
pub const PROGRAM_BYTES: u32 = OCM_START - PROGRAMS_START;
/// Tensors that fit go in the last part of OCM, away from the weights.
const SMALL_START: u32 = 0x6f_8000;

pub const POINTER_BYTES: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DramAddress {
    /// OCM address of the 64-bit pointer, which is a physical address divided by 32. The table
    /// of DRAM pointers is at OCM address 0.
    pub pointer_at: u32,
    /// OCM address of a loaded byte offset that the runtime supplies.
    pub offset_at: Option<u32>,
    /// A 32-bit number of bytes in OCM that also adds to the address, and its tensor.
    pub start: Option<(TensorId, u32)>,
    pub crc: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loop {
    pub stride: u32,
    pub count: u32,
}

/// Lines of bytes in nested loops. The first loop is the innermost.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct View {
    pub address: u32,
    pub line_bytes: u32,
    pub loops: Vec<Loop>,
}

impl View {
    pub fn line(address: u32, bytes: u32) -> Self {
        Self {
            address,
            line_bytes: bytes,
            loops: Vec::new(),
        }
    }

    /// `rows` lines. A single row has no stride.
    pub fn rows(address: u32, line_bytes: u32, stride: u32, rows: u32) -> Self {
        let mut view = Self::line(address, line_bytes);
        if rows > 1 {
            view.loops.push(Loop {
                stride,
                count: rows,
            });
        }
        view
    }

    /// Address after the last byte.
    pub fn end(&self) -> u32 {
        let steps = self.loops.iter().map(|l| l.stride * (l.count - 1));
        self.address + steps.sum::<u32>() + self.line_bytes
    }

    /// The first byte of each line, in address order.
    fn starts(&self) -> Vec<u32> {
        let mut starts = vec![self.address];
        for l in &self.loops {
            let steps = (0..l.count).map(|i| i * l.stride);
            starts = steps
                .flat_map(|step| starts.iter().map(move |s| s + step))
                .collect();
        }
        starts.sort_unstable();
        starts
    }

    /// Parts of equal size that come one after the other: the iterations of the last loop, or the
    /// beats of a single line.
    fn parts(&self) -> Loop {
        let beats = Loop {
            stride: BEAT_BYTES,
            count: self.line_bytes / BEAT_BYTES,
        };
        self.loops.last().copied().unwrap_or(beats)
    }

    /// The first `count` parts, and the other parts.
    fn split_at(&self, count: u32) -> (Self, Self) {
        let parts = self.parts();
        let (mut first, mut rest) = (self.clone(), self.clone());
        rest.address = self.address.wrapping_add(parts.stride.wrapping_mul(count));
        match (first.loops.last_mut(), rest.loops.last_mut()) {
            (Some(first), Some(rest)) => (first.count, rest.count) = (count, rest.count - count),
            _ => {
                first.line_bytes = count * BEAT_BYTES;
                rest.line_bytes -= first.line_bytes;
            }
        }
        (first, rest)
    }

    /// Divide a copy from one view to another into two copies. The first one has at most `most`
    /// bytes. None if the views do not have the same parts, or if a copy has no data.
    pub fn split_copy(from: &Self, to: &Self, most: u32) -> Option<[(Self, Self); 2]> {
        let count = from.parts().count;
        let full_beats = |view: &Self| view.line_bytes.is_multiple_of(BEAT_BYTES);
        if count != to.parts().count || !full_beats(from) || !full_beats(to) {
            return None;
        }
        let first = most / (to.bytes() / count);
        if first == 0 || first >= count {
            return None;
        }
        let (from, to) = (from.split_at(first), to.split_at(first));
        Some([(from.0, to.0), (from.1, to.1)])
    }

    /// Whether the two views have a byte in common.
    pub fn overlaps(&self, other: &Self) -> bool {
        if self.end() <= other.address || other.end() <= self.address {
            return false;
        }
        let (ours, theirs) = (self.starts(), other.starts());
        let (mut i, mut j) = (0, 0);
        while i < ours.len() && j < theirs.len() {
            if ours[i] + self.line_bytes <= theirs[j] {
                i += 1;
            } else if theirs[j] + other.line_bytes <= ours[i] {
                j += 1;
            } else {
                return true;
            }
        }
        false
    }

    pub fn lines(&self) -> u32 {
        self.loops.iter().map(|l| l.count).product()
    }

    pub fn beats(&self) -> u32 {
        self.lines() * self.line_bytes.div_ceil(BEAT_BYTES)
    }

    pub fn bytes(&self) -> u32 {
        self.beats() * BEAT_BYTES
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TensorId(usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub id: TensorId,
    pub address: u32,
}

/// Data that a job reads from one OCM tensor.
#[derive(Clone, Debug)]
pub struct Read {
    pub tensor: TensorId,
    pub view: View,
}

#[derive(Clone, Debug)]
pub struct Write {
    pub tensor: TensorId,
    pub view: View,
}

/// Position of a product in the chain that covers all input channels of an output.
#[derive(Clone, Debug)]
pub enum Pass {
    /// The only product of its outputs.
    Whole,
    /// Writes partial sums.
    First,
    /// Adds to the partial sums in its output tensor.
    Middle,
    /// Adds the partial sums from OCM and writes the results.
    Last { sums: Read },
}

/// One weight bank of a CONV unit, then a product with it.
#[derive(Clone, Debug)]
pub struct ConvJob {
    pub format: Format,
    pub pass: Pass,
    pub weights: Read,
    pub params: Read,
    pub input: Read,
    pub output: Write,
    pub batch: u32,
    pub input_channels: u32,
    pub output_channels: u32,
}

/// Replaces each byte of `codes` with its 16-bit entry of `table`.
#[derive(Clone, Debug)]
pub struct LookupJob {
    pub table: Read,
    pub codes: Read,
    pub output: Write,
}

/// Arithmetic of the FP part of a TENG unit. The unit has three input ports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorOp {
    /// Port 0 times port 1.
    Multiply,
    /// Port 0 divided by port 1.
    Divide,
    /// Port 0 joined with port 2.
    Join(Join),
    /// Port 0 times port 1, joined with port 2.
    MultiplyJoin(Join),
    SquareRoot,
    Reciprocal,
    /// Joins all elements of each row. The view of the input gives one beat of each row before the
    /// next beat of the first row.
    JoinRow(Join),
    /// The sum of the squares in each row.
    SumSquares,
}

/// How a unit makes one value from two. The values are the codes of the unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Join {
    Add,
    Subtract,
    Minimum,
    Maximum,
}

impl VectorOp {
    /// Ports of the inputs, in their order.
    pub fn ports(self) -> &'static [usize] {
        match self {
            Self::Multiply | Self::Divide => &[0, 1],
            Self::Join(_) => &[0, 2],
            Self::MultiplyJoin(_) => &[0, 1, 2],
            Self::SquareRoot | Self::Reciprocal | Self::JoinRow(_) | Self::SumSquares => &[0],
        }
    }

    /// The operation gives one value for each row.
    pub fn is_reduction(self) -> bool {
        matches!(self, Self::JoinRow(_) | Self::SumSquares)
    }
}

/// Calculates one output from the elements at the same position of the inputs. An input with
/// only one element has the same value at all positions.
#[derive(Clone, Debug)]
pub struct VectorJob {
    pub op: VectorOp,
    pub inputs: Vec<(FloatType, Read)>,
    pub output: (FloatType, Write),
}

/// Replaces each element with the value of a function.
#[derive(Clone, Debug)]
pub struct FunctionJob {
    pub function: Function,
    pub table: Read,
    pub input: (FloatType, Read),
    /// The unit multiplies the input by this first.
    pub factor: Option<(FloatType, Read)>,
    /// The unit joins the value of the function with this.
    pub bound: Option<(Join, (FloatType, Read))>,
    pub output: (FloatType, Write),
}

impl FunctionJob {
    /// The inputs with their ports. A factor uses port 0.
    pub fn inputs(&self) -> Vec<(usize, &(FloatType, Read))> {
        let mut inputs = match &self.factor {
            Some(factor) => vec![(0, factor), (1, &self.input)],
            None => vec![(0, &self.input)],
        };
        inputs.extend(self.bound.iter().map(|(_, bound)| (2, bound)));
        inputs
    }
}

/// What a DAU job does with its input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arrange {
    /// Joins short lines into full beats.
    Pack,
    /// Changes `[outputs][groups]` scales of this type to the order of the CONV units.
    Transpose(ElementType),
    /// Writes 512 zero bytes before the data.
    AddZeros,
}

/// Changes the order of data in OCM.
#[derive(Clone, Debug)]
pub struct ArrangeJob {
    pub arrange: Arrange,
    pub input: Read,
    pub output: Write,
}

/// Rows of a DRAM tensor. A list in OCM has the number of each row as a 32-bit integer.
#[derive(Clone, Debug)]
pub struct SelectedRows {
    pub order: Read,
    pub base: DramAddress,
    /// The tensor that `base` depends on. A constant has none.
    pub offset: Option<TensorId>,
    /// Address of row 0. It adds to `base`.
    pub first: u32,
    pub row_bytes: u32,
    /// Bytes from one row to the next.
    pub stride: u32,
    /// Rows of the DRAM tensor.
    pub total: u32,
}

impl SelectedRows {
    pub fn count(&self) -> u32 {
        self.order.view.bytes() / size_of::<u32>() as u32
    }

    /// Bytes of all selected rows.
    pub fn bytes(&self) -> u32 {
        self.count() * self.row_bytes
    }
}

#[derive(Clone, Debug)]
pub enum Job {
    /// `offset` is the tensor that holds the loaded byte offset of `from`.
    /// The load starts when `after` is complete.
    Load {
        from: DramAddress,
        offset: Option<TensorId>,
        after: Option<TensorId>,
        source: View,
        to: Write,
    },
    /// The store starts when `after` is complete.
    Store {
        from: Read,
        to: DramAddress,
        offset: Option<TensorId>,
        after: Option<TensorId>,
        target: View,
    },
    /// Loads the rows in the order of the list, after `after` is complete.
    Gather {
        rows: SelectedRows,
        after: Option<TensorId>,
        to: Write,
    },
    /// Stores to the rows in the order of the list, after `after` is complete.
    Scatter {
        from: Read,
        rows: SelectedRows,
        after: Option<TensorId>,
    },
    Conv(ConvJob),
    Lookup(LookupJob),
    Vector(VectorJob),
    Function(FunctionJob),
    Arrange(ArrangeJob),
    Exchange(Exchange),
}

/// Waits until all cores have completed the segments before this one. Then other cores can use
/// the data that this core wrote to DRAM.
#[derive(Clone, Debug)]
pub struct Exchange {
    /// Index in the table of DRAM pointers of the base for the registers that cores share.
    pub base: u32,
    /// Shared sync register of this core.
    pub register: u16,
    pub other_registers: Vec<u16>,
    /// Number of this exchange. The first is 1.
    pub count: u16,
    /// Has no data. Jobs that depend on the exchange wait for it.
    pub done: TensorId,
    /// Shared sync register of this core to clear before the exchange.
    pub clear: Option<u16>,
    /// Also wait for all jobs before it. Then no core still loads data that another core
    /// replaces in the next iteration.
    pub after_all: bool,
}

/// Steps of a loop on more than one core. Each step has its own shared sync registers. A core
/// clears a register after all cores have used it, and before a core can use it again. With
/// fewer steps, a core can see the value from the last iteration.
const LOOP_STEPS: u16 = 3;

impl Exchange {
    /// The shared sync register for a step of a loop. Exchanges in the kernel are step 0.
    fn step_register(register: u16, step: u16) -> u16 {
        register - step % LOOP_STEPS
    }

    fn step(&self, step: u16, done: TensorId) -> Self {
        let register = |r| Self::step_register(r, step);
        Self {
            base: self.base,
            register: register(self.register),
            other_registers: self.other_registers.iter().map(|&r| register(r)).collect(),
            count: 1,
            done,
            clear: Some(Self::step_register(self.register, step + 1)),
            after_all: true,
        }
    }
}

/// Repeats all segments of a kernel.
#[derive(Clone, Copy, Debug)]
pub struct Repeat {
    pub times: u32,
    /// OCM address of a 32-bit value that a job writes. The kernel stops when it is 0.
    pub run: u32,
}

/// Segments that run only if a 32-bit value in OCM is not 0.
#[derive(Clone, Debug)]
pub struct When {
    pub word: u32,
    pub segments: Range<usize>,
}

/// Shared sync registers with which a core starts a channel and then waits for it. The one that
/// waits for a register sets it to 0 again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handshake {
    pub start: Option<u16>,
    pub complete: Option<u16>,
}

/// Jobs in segments. A segment starts when all jobs of the segment before it are complete.
#[derive(Clone, Debug)]
pub struct Kernel {
    /// The first OCM address for tensors. The compute microcode is before it.
    start: u32,
    /// Jobs with their units. The order must be valid for execution one by one.
    segments: Vec<Vec<(EuId, Job)>>,
    repeat: Option<Repeat>,
    /// Segments that run again until the 32-bit value at an OCM address is not 0.
    until: BTreeMap<usize, u32>,
    /// A range can be in another range, which is after it here.
    when: Vec<When>,
    /// Channels that run after this number of segments.
    channels: BTreeMap<usize, Vec<Handshake>>,
    stored: bool,
    late_copy: bool,
    tensors: usize,
    /// Bytes of the last part of OCM that one segment can use for small tensors.
    small_most: u32,
    small_used: u32,
    main_used: u32,
    kept: Kept,
    /// The tensors start at the other end of OCM.
    reversed: bool,
    /// Loads of a segment that can run during the segment before it.
    ahead: BTreeMap<usize, Ahead>,
    far: BTreeMap<usize, Vec<usize>>,
    exits: BTreeMap<usize, Exit>,
}

/// Bytes of the tensors that later segments can also use, at each end of the main part of OCM.
#[derive(Clone, Copy, Debug, Default)]
pub struct Kept {
    low: u32,
    high: u32,
}

fn programs_end(bytes: u32) -> Result<u32, String> {
    const STEP: u32 = 1 << 10;
    let most = SMALL_START - PROGRAMS_START;
    if bytes == 0 || bytes > most {
        return Err(format!("program_bytes must be from 1 to {most}"));
    }
    Ok((PROGRAMS_START + bytes).next_multiple_of(STEP))
}

impl Default for Kernel {
    fn default() -> Self {
        Self {
            start: OCM_START,
            segments: Vec::new(),
            repeat: None,
            until: BTreeMap::new(),
            when: Vec::new(),
            channels: BTreeMap::new(),
            stored: false,
            late_copy: false,
            tensors: 0,
            small_most: OCM_END - SMALL_START,
            small_used: 0,
            main_used: 0,
            kept: Kept::default(),
            reversed: false,
            ahead: BTreeMap::new(),
            far: BTreeMap::new(),
            exits: BTreeMap::new(),
        }
    }
}

impl Kernel {
    pub fn start(&self) -> u32 {
        self.start
    }

    /// Set the size of the OCM for the compute microcode of one segment. The tensors have the OCM
    /// after it.
    pub fn set_program_bytes(&mut self, bytes: u32) -> Result<(), String> {
        if self.tensors != 0 {
            return Err("program_bytes must be before all tensors".into());
        }
        self.start = programs_end(bytes)?;
        Ok(())
    }

    /// Check that a command has space for its compute microcode.
    pub fn check_program_bytes(&self, bytes: u32) -> Result<(), String> {
        if programs_end(bytes)? > self.start {
            return Err("program_bytes must be the same for all cores".into());
        }
        Ok(())
    }

    pub fn segments(&self) -> &[Vec<(EuId, Job)>] {
        &self.segments
    }

    pub fn repeat(&self) -> Option<Repeat> {
        self.repeat
    }

    pub fn until(&self) -> &BTreeMap<usize, u32> {
        &self.until
    }

    pub fn when(&self) -> &[When] {
        &self.when
    }

    pub fn channels(&self) -> &BTreeMap<usize, Vec<Handshake>> {
        &self.channels
    }

    /// Run a channel after the segments that the kernel has now, and before the next one.
    pub fn run_channel(&mut self, handshake: Handshake) {
        let at = self.segments.len();
        self.channels.entry(at).or_default().push(handshake);
    }

    /// Whether the microcode is not compressed.
    pub fn stored(&self) -> bool {
        self.stored
    }

    pub fn set_stored(&mut self, stored: bool) {
        self.stored = stored;
    }

    /// Whether the copy of the microcode of a segment starts only after the segment before it.
    pub fn late_copy(&self) -> bool {
        self.late_copy
    }

    pub fn set_late_copy(&mut self, late: bool) {
        self.late_copy = late;
    }

    /// Run the last segment again until the value at the OCM address `word` is not 0.
    pub fn set_until(&mut self, word: u32) {
        self.until.insert(self.segments.len() - 1, word);
    }

    /// Run the segments from `first` only if the value at the OCM address `word` is not 0.
    pub fn set_when(&mut self, word: u32, first: usize) {
        let segments = first..self.segments.len();
        self.when.push(When { word, segments });
    }

    /// Add a segment after `segment`, with the jobs that are left when the loads in `ahead` ran
    /// before it. The core runs one of the two segments.
    pub fn add_alternative(&mut self, segment: usize, ahead: Ahead, jobs: Vec<(EuId, Job)>) {
        let added = segment + 1;
        let moved = |at: usize| if at >= added { at + 1 } else { at };
        self.segments.insert(added, jobs);
        for when in &mut self.when {
            when.segments = moved(when.segments.start)..moved(when.segments.end);
        }
        fn move_keys<T>(map: &mut BTreeMap<usize, T>, moved: impl Fn(usize) -> usize) {
            let old = std::mem::take(map).into_iter();
            map.extend(old.map(|(at, value)| (moved(at), value)));
        }
        move_keys(&mut self.until, moved);
        move_keys(&mut self.channels, moved);
        move_keys(&mut self.ahead, moved);
        self.ahead.insert(added, ahead);
    }

    pub fn exits(&self) -> &BTreeMap<usize, Exit> {
        &self.exits
    }

    pub fn set_exit(&mut self, segment: usize, exit: Exit) {
        self.exits.insert(segment, exit);
    }

    /// Repeat all segments. If the cores exchange data, they also complete each iteration
    /// together, so all cores must stop after the same iteration.
    pub fn set_repeat(&mut self, repeat: Repeat) {
        self.repeat = Some(repeat);
        let mut jobs = self.segments.iter_mut().flatten();
        let first = jobs.find_map(|(eu, job)| match job {
            Job::Exchange(exchange) => Some((*eu, exchange)),
            _ => None,
        });
        let Some((eu, first)) = first else {
            return;
        };
        first.clear = Some(Exchange::step_register(first.register, 1));
        let first = first.clone();
        // These exchanges must also occur if the last segments do not run.
        let segments = self.segments.len();
        if self.when.last().is_some_and(|w| w.segments.end == segments) {
            self.next_segment();
        }
        for step in 1..LOOP_STEPS {
            let done = self.tensor_id();
            self.push(eu, Job::Exchange(first.step(step, done)));
        }
    }

    /// Start a segment. It can use the OCM of all tensors that are not kept.
    pub fn next_segment(&mut self) {
        self.segments.push(Vec::new());
        self.small_used = 0;
        self.main_used = 0;
    }

    pub fn push(&mut self, unit: EuId, job: Job) {
        let segment = self.segments.last_mut().expect("a segment is open");
        segment.push((unit, job));
    }

    pub fn tensor_id(&mut self) -> TensorId {
        let id = TensorId(self.tensors);
        self.tensors += 1;
        id
    }

    /// Loads that can run during the segment before. The key is the segment that the core runs
    /// after them, in place of the segment before the key.
    pub fn ahead(&self) -> &BTreeMap<usize, Ahead> {
        &self.ahead
    }

    /// Let `segment` also run the far loads of `ahead()[&key]`.
    pub fn set_far(&mut self, segment: usize, key: usize) {
        self.far.entry(segment).or_default().push(key);
    }

    /// The keys in `ahead()` of the far loads that each segment runs.
    pub fn far(&self) -> &BTreeMap<usize, Vec<usize>> {
        &self.far
    }

    /// Select the end of OCM where the next tensors start. Then the tensors of two segments can
    /// have different places.
    pub fn set_reversed(&mut self, reversed: bool) {
        self.reversed = reversed;
    }

    /// Let the next segments use only one half of the part for small tensors. Then two segments
    /// that start at different ends have different places for these tensors too.
    pub fn divide_small(&mut self, divided: bool) {
        self.small_most = (OCM_END - SMALL_START) / (1 + u32::from(divided));
    }

    /// The main part of OCM without the tensors that are kept.
    fn main(&self) -> Range<u32> {
        self.start + self.kept.low..SMALL_START - self.kept.high
    }

    /// Bytes of the main part of OCM that no tensor uses.
    pub fn free_bytes(&self) -> u32 {
        self.main().len() as u32 - self.main_used
    }

    fn check_main(&self) -> Result<(), String> {
        let needed = self.main_used + self.kept.low + self.kept.high;
        let available = SMALL_START - self.start;
        if needed > available {
            return Err(format!(
                "tensors need {needed} bytes of OCM, but {available} are available"
            ));
        }
        Ok(())
    }

    pub fn kept(&self) -> Kept {
        self.kept
    }

    /// Let the next segments use the OCM of the tensors kept after `kept` gave this value.
    pub fn release_kept(&mut self, kept: Kept) {
        self.kept = kept;
    }

    /// A tensor that later segments can also use.
    pub fn kept_tensor(&mut self, bytes: u32) -> Result<Tensor, String> {
        let bytes = bytes.next_multiple_of(BEAT_BYTES);
        let side = match self.reversed {
            true => &mut self.kept.low,
            false => &mut self.kept.high,
        };
        *side += bytes;
        self.check_main()?;
        Ok(Tensor {
            id: self.tensor_id(),
            address: match self.reversed {
                true => self.main().start - bytes,
                false => self.main().end,
            },
        })
    }

    pub fn tensor(&mut self, bytes: u32) -> Result<Tensor, String> {
        let bytes = bytes.next_multiple_of(BEAT_BYTES);
        let id = self.tensor_id();
        if self.small_used + bytes <= self.small_most {
            let address = self.next_address(SMALL_START..OCM_END, self.small_used, bytes);
            self.small_used += bytes;
            return Ok(Tensor { id, address });
        }
        self.main_used += bytes;
        self.check_main()?;
        let address = self.next_address(self.main(), self.main_used - bytes, bytes);
        Ok(Tensor { id, address })
    }

    /// The address of a tensor in a part of OCM that has `used` bytes of other tensors.
    fn next_address(&self, part: Range<u32>, used: u32, bytes: u32) -> u32 {
        match self.reversed {
            true => part.end - used - bytes,
            false => part.start + used,
        }
    }

    /// At most `count` groups of tensors with the sizes in `bytes`, as many as fit in `free` bytes
    /// of the main part of OCM. A job can write new data to a tensor again when no SDMA job reads the old
    /// data.
    pub fn groups_that_fit(
        &mut self,
        bytes: &[u32],
        count: u32,
        free: u32,
    ) -> Result<Vec<Vec<Tensor>>, String> {
        let group: u32 = bytes.iter().map(|b| b.next_multiple_of(BEAT_BYTES)).sum();
        let mut groups = Vec::new();
        for _ in 0..count.min((free / group).max(1)) {
            let tensors: Result<Vec<Tensor>, String> =
                bytes.iter().map(|&b| self.tensor(b)).collect();
            groups.push(tensors?);
        }
        Ok(groups)
    }
}

#[cfg(test)]
mod tests {
    use super::{Loop, View};

    #[test]
    fn a_copy_can_be_two_copies() {
        let from = View::rows(0, 64, 256, 8);
        let to = View {
            address: 0x1000,
            line_bytes: 32,
            loops: [(32, 2), (64, 8)]
                .map(|(stride, count)| Loop { stride, count })
                .into(),
        };
        let [first, rest] = View::split_copy(&from, &to, 200).expect("two copies");
        assert_eq!(first.0, View::rows(0, 64, 256, 3));
        assert_eq!(rest.0, View::rows(768, 64, 256, 5));
        assert_eq!((first.1.bytes(), rest.1.address), (192, 0x1000 + 192));
        assert!(View::split_copy(&from, &to, 32).is_none());

        let line = |address, bytes| (View::line(address, bytes), View::line(address, bytes));
        let (from, to) = line(0x40, 128);
        let copies = View::split_copy(&from, &to, 100).expect("two copies");
        assert_eq!(copies, [line(0x40, 96), line(0xa0, 32)]);
    }

    #[test]
    fn columns_of_the_same_rows_do_not_overlap() {
        let left = View::rows(0x100, 32, 128, 4);
        let right = View::rows(0x120, 96, 128, 4);
        assert!(!left.overlaps(&right) && !right.overlaps(&left));
        let both = View::rows(0x118, 16, 128, 4);
        assert!(left.overlaps(&both) && both.overlaps(&right));
    }
}
