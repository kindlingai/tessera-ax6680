//! Turns jobs into instruction streams, and streams into dispatcher programs.

use super::kernel::{
    Arrange, ArrangeJob, ConvJob, DramAddress, FunctionJob, Handshake, Job, Kernel, LookupJob,
    Pass, Read, Repeat, SelectedRows, TensorId, VectorJob, View, When, Write,
};
use super::kernel::{POINTER_BYTES, PROGRAMS_START};
use super::matmul::{Format, Group, ScaleType, Weights};
use super::stream::Stream;
use super::vector::{function_core, vector_core};
use crate::asm::{
    pointer_names, Code, Copy, Core, ElementType, Module, Program, Statement, StreamCode, Symbol,
    CORE_SHARED_MEMORY, LINE_BYTES,
};
use crate::isa::{AddType, EuId, Inst, SyncOp};
use crate::regs::{
    conv_core as conv_regs, dau_core, dispatcher, sdma_core as sdma_regs, teng_core, unit,
};
use crate::unit::UnitKind;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

/// Streams of a unit, in the order of `UnitKind::streams`.
const CONV_INPUT: usize = 0;
const CONV_SUMS: usize = 1;
const CONV_WEIGHTS: usize = 2;
const CONV_CORE: usize = 3;
const CONV_OUTPUT: usize = 4;
const TENG_INPUT: usize = 0;
const TENG_CORE: usize = 3;
const TENG_OUTPUT: usize = 4;
const SDMA_SOURCE: usize = 0;
const SDMA_OCM_SOURCE: usize = 1;
const SDMA_CORE: usize = 2;
const SDMA_TARGET: usize = 3;
const DAU_INPUT: usize = 0;
const DAU_CORE: usize = 1;
const DAU_OUTPUT: usize = 2;
/// Streams of a unit.
pub(super) const SLOTS: usize = 5;

/// Virtual NPUs of a core. Each one runs a dispatcher program.
const IO: u8 = 0;
const COMPUTE: u8 = 1;

/// The microcode of the IO program starts here, or after the DRAM pointers.
const IO_CODE_START: u32 = 0x800;

struct Unit {
    streams: [Stream; SLOTS],
    /// Jobs of this unit that wrote to OCM.
    writes_done: u16,
    conv_jobs: u32,
}

/// The jobs that use the data of a tensor. Each unit counts its writes, and a count
/// identifies a job.
#[derive(Default)]
struct Uses {
    /// The writes that complete the data, by unit.
    writers: BTreeMap<u8, u16>,
    /// The bytes of each of these writes, with its unit and count.
    written: Vec<(u8, u16, View)>,
    /// The writes that show that a job has read the data, by unit.
    readers: BTreeMap<u8, u16>,
    /// Streams keep a loaded pointer or offset, so its tensor cannot get new data.
    fixed: bool,
    /// SDMA units that read the data, with the number of their counted jobs before the read.
    /// The next count of such a unit shows that the read is complete.
    sdma_reads: BTreeMap<u8, u16>,
    /// The readers of the data that was in the tensor before.
    old_readers: BTreeMap<u8, u16>,
}

#[derive(Default)]
struct Scheduler {
    units: BTreeMap<u8, Unit>,
    uses: BTreeMap<TensorId, Uses>,
    dram_bytes: u32,
    /// The jobs are one segment alone, which can read tensors of earlier segments.
    alone: bool,
}

/// Each unit counts its completed OCM writes in its own sync register.
fn sync_reg(eu: u8) -> Result<u16, String> {
    match eu {
        1..=4 => Ok(2 + u16::from(eu)),
        5..=8 => Ok(2 * u16::from(eu) - 1),
        9..=10 => Ok(u16::from(eu) - 2),
        11..=14 => Ok(u16::from(eu) + 6),
        _ => Err(format!("unit {eu} has no sync register")),
    }
}

fn next_count(count: u16) -> Result<u16, String> {
    Ok(count.checked_add(1).ok_or("sync register overflow")?)
}

fn new_streams() -> [Stream; SLOTS] {
    std::array::from_fn(Stream::new)
}

impl Scheduler {
    fn unit(&mut self, eu: EuId) -> &mut Unit {
        self.units.entry(eu as u8).or_insert_with(|| Unit {
            streams: new_streams(),
            writes_done: 0,
            conv_jobs: 0,
        })
    }

    fn stream(&mut self, eu: EuId, slot: usize) -> &mut Stream {
        &mut self.unit(eu).streams[slot]
    }

    fn wait_for_all(
        &mut self,
        eu: EuId,
        slot: usize,
        jobs: BTreeMap<u8, u16>,
    ) -> Result<(), String> {
        for (unit, count) in jobs {
            self.stream(eu, slot).wait_for(sync_reg(unit)?, count);
        }
        Ok(())
    }

    /// The writes that complete a tensor, by unit.
    fn writers(&mut self, tensor: TensorId) -> Result<BTreeMap<u8, u16>, String> {
        let writers = self.uses.entry(tensor).or_default().writers.clone();
        if writers.is_empty() && !self.alone {
            return Err(format!("{tensor:?} is read before a job writes it"));
        }
        Ok(writers)
    }

    /// Make a stream wait for all writes to a tensor.
    fn await_tensor(&mut self, eu: EuId, slot: usize, tensor: TensorId) -> Result<(), String> {
        let writers = self.writers(tensor)?;
        self.wait_for_all(eu, slot, writers)
    }

    /// Before a write. The first write after a read starts new data. Each write of new data
    /// waits for the jobs that read the old data, and for writes of other units to the same bytes.
    fn await_earlier(&mut self, eu: EuId, slot: usize, write: &Write) -> Result<(), String> {
        let tensor = write.tensor;
        let uses = self.uses.entry(tensor).or_default();
        if uses.fixed {
            return Err(format!(
                "{tensor:?} has an address, so a job cannot write it again"
            ));
        }
        for (sdma, before) in std::mem::take(&mut uses.sdma_reads) {
            let sdma = EuId::from_index(sdma)?;
            let count = self.count_after(sdma, before)?;
            self.end_read(sdma, tensor, count);
        }
        let uses = self.uses.entry(tensor).or_default();
        if !uses.readers.is_empty() {
            uses.old_readers = std::mem::take(&mut uses.readers);
            uses.writers.clear();
            uses.written.clear();
        }
        let mut earlier = uses.old_readers.clone();
        for (unit, count, view) in &uses.written {
            let last = earlier.get(unit).is_some_and(|last| last >= count);
            if *unit != eu as u8 && !last && view.overlaps(&write.view) {
                earlier.insert(*unit, *count);
            }
        }
        self.wait_for_all(eu, slot, earlier)
    }

    fn post(&mut self, eu: EuId, slot: usize) -> Result<u16, String> {
        let unit = self.unit(eu);
        let count = next_count(unit.writes_done)?;
        unit.writes_done = count;
        unit.streams[slot].post(sync_reg(eu as u8)?, count);
        Ok(count)
    }

    /// The first count of an SDMA unit after `before`. Its target stream does the jobs in turn,
    /// so a count in this stream is also correct for a job that writes DRAM.
    fn count_after(&mut self, eu: EuId, before: u16) -> Result<u16, String> {
        if self.unit(eu).writes_done == before {
            let count = self.post(eu, SDMA_TARGET)?;
            self.stream(eu, SDMA_TARGET)
                .knows(sync_reg(eu as u8)?, count);
        }
        Ok(before + 1)
    }

    fn post_write(&mut self, eu: EuId, slot: usize, write: &Write) -> Result<u16, String> {
        let count = self.post_signal(eu, slot, write.tensor)?;
        let uses = self.uses.entry(write.tensor).or_default();
        uses.written.push((eu as u8, count, write.view.clone()));
        Ok(count)
    }

    /// Complete a tensor that has no data, or data that other jobs cannot write.
    fn post_signal(&mut self, eu: EuId, slot: usize, tensor: TensorId) -> Result<u16, String> {
        let count = self.post(eu, slot)?;
        let uses = self.uses.entry(tensor).or_default();
        uses.writers.insert(eu as u8, count);
        Ok(count)
    }

    /// The write `count` of a unit shows that it has read a tensor.
    fn end_read(&mut self, eu: EuId, tensor: TensorId, count: u16) {
        let uses = self.uses.entry(tensor).or_default();
        uses.readers.insert(eu as u8, count);
    }

    fn fix(&mut self, tensor: TensorId) {
        self.uses.entry(tensor).or_default().fixed = true;
    }

    fn sdma_read(&mut self, eu: EuId, tensor: TensorId) {
        let before = self.unit(eu).writes_done;
        let uses = self.uses.entry(tensor).or_default();
        uses.sdma_reads.insert(eu as u8, before);
    }

    fn read(&mut self, eu: EuId, slot: usize, read: &Read) -> Result<(), String> {
        self.await_tensor(eu, slot, read.tensor)?;
        self.stream(eu, slot).ocm_transfer(&read.view)
    }

    fn dram(
        &mut self,
        (eu, slot): (EuId, usize),
        at: &DramAddress,
        offset: Option<TensorId>,
        view: &View,
    ) -> Result<(), String> {
        if let Some(offset) = offset {
            self.await_tensor(eu, slot, offset)?;
            self.fix(offset);
        }
        if let Some((start, _)) = at.start {
            self.await_tensor(eu, slot, start)?;
            self.sdma_read(eu, start);
        }
        self.dram_bytes = self.dram_bytes.saturating_add(view.bytes());
        self.stream(eu, slot).dram_transfer(at, view)
    }

    /// Make the core stream of an SDMA unit wait for the offset of the rows, and for `after`.
    /// A core stream has no await instruction. It waits for a job instead, which copies the
    /// first word of OCM to its own address.
    fn prepare_rows(
        &mut self,
        eu: EuId,
        rows: &SelectedRows,
        after: Option<TensorId>,
    ) -> Result<(), String> {
        self.dram_bytes = self.dram_bytes.saturating_add(rows.bytes());
        let mut waits = Vec::new();
        let start = rows.base.start.map(|(tensor, _)| tensor);
        for tensor in [rows.offset, start, after].into_iter().flatten() {
            for (unit, count) in self.writers(tensor)? {
                waits.push((sync_reg(unit)?, count));
            }
        }
        if let Some(offset) = rows.offset {
            self.fix(offset);
        }
        if let Some(start) = start {
            self.sdma_read(eu, start);
        }
        let core = self.stream(eu, SDMA_CORE);
        waits.retain(|&(reg, count)| !core.has_waited_for(reg, count));
        if waits.is_empty() {
            return Ok(());
        }
        let word = View {
            address: 0,
            line_bytes: size_of::<u32>() as u32,
            loops: Vec::new(),
        };
        for (reg, count) in waits {
            self.stream(eu, SDMA_OCM_SOURCE).wait_for(reg, count);
            self.stream(eu, SDMA_CORE).knows(reg, count);
        }
        self.stream(eu, SDMA_OCM_SOURCE).ocm_transfer(&word)?;
        sdma_core(self.stream(eu, SDMA_CORE), FROM_OCM, &word, &word)?;
        self.stream(eu, SDMA_TARGET).system_ocm_transfer(&word)
    }

    fn job(&mut self, eu: EuId, job: &Job) -> Result<(), String> {
        match job {
            Job::Load {
                from,
                offset,
                after,
                source,
                to,
            } => {
                if let Some(after) = after {
                    self.await_tensor(eu, SDMA_SOURCE, *after)?;
                }
                self.dram((eu, SDMA_SOURCE), from, *offset, source)?;
                sdma_core(self.stream(eu, SDMA_CORE), FROM_DRAM, source, &to.view)?;
                self.await_earlier(eu, SDMA_TARGET, to)?;
                self.stream(eu, SDMA_TARGET).system_ocm_transfer(&to.view)?;
                self.post_write(eu, SDMA_TARGET, to)?;
                Ok(())
            }
            Job::Store {
                from,
                to,
                offset,
                target,
            } => {
                self.read(eu, SDMA_OCM_SOURCE, from)?;
                self.sdma_read(eu, from.tensor);
                sdma_core(self.stream(eu, SDMA_CORE), FROM_OCM, &from.view, target)?;
                self.dram((eu, SDMA_TARGET), to, *offset, target)
            }
            Job::Gather { rows, after, to } => {
                self.prepare_rows(eu, rows, *after)?;
                self.read(eu, SDMA_OCM_SOURCE, &rows.order)?;
                self.stream(eu, SDMA_SOURCE).selected_transfer();
                let core = self.stream(eu, SDMA_CORE);
                rows_core(core, rows, GATHER, [&to.view, &rows.order.view], &to.view);
                self.await_earlier(eu, SDMA_TARGET, to)?;
                self.stream(eu, SDMA_TARGET).system_ocm_transfer(&to.view)?;
                let count = self.post_write(eu, SDMA_TARGET, to)?;
                self.end_read(eu, rows.order.tensor, count);
                Ok(())
            }
            Job::Scatter { from, rows } => {
                self.prepare_rows(eu, rows, None)?;
                self.await_tensor(eu, SDMA_SOURCE, rows.order.tensor)?;
                let order = &rows.order.view;
                self.stream(eu, SDMA_SOURCE).system_ocm_transfer(order)?;
                self.sdma_read(eu, rows.order.tensor);
                self.read(eu, SDMA_OCM_SOURCE, from)?;
                self.sdma_read(eu, from.tensor);
                let core = self.stream(eu, SDMA_CORE);
                rows_core(core, rows, SCATTER, [order, &from.view], &from.view);
                self.stream(eu, SDMA_TARGET).selected_transfer();
                Ok(())
            }
            Job::Conv(conv) => self.conv(eu, conv),
            Job::Lookup(lookup) => {
                let reads = [(TENG_INPUT, &lookup.table), (TENG_INPUT, &lookup.codes)];
                self.teng(eu, &reads, &lookup.output, |core| lookup_core(core, lookup))
            }
            Job::Vector(vector) => self.vector(eu, vector),
            Job::Function(function) => self.function(eu, function),
            Job::Arrange(arrange) => self.arrange(eu, arrange),
            Job::Exchange(exchange) => {
                if exchange.after_all {
                    let units = self.units.iter().filter(|(_, unit)| unit.writes_done > 0);
                    let jobs = units.map(|(&eu, unit)| (eu, unit.writes_done)).collect();
                    self.wait_for_all(eu, SDMA_TARGET, jobs)?;
                }
                self.stream(eu, SDMA_TARGET).exchange(exchange);
                self.post_signal(eu, SDMA_TARGET, exchange.done)?;
                Ok(())
            }
        }
    }

    fn conv(&mut self, eu: EuId, conv: &ConvJob) -> Result<(), String> {
        let mut reads = vec![
            (CONV_INPUT, &conv.input),
            (CONV_WEIGHTS, &conv.weights),
            (CONV_WEIGHTS, &conv.params),
        ];
        if let Pass::Last { sums } = &conv.pass {
            reads.push((CONV_SUMS, sums));
        }
        for (slot, read) in &reads {
            if std::ptr::eq(*read, &conv.weights) && matches!(conv.format, Format::Bf16 { .. }) {
                self.await_tensor(eu, *slot, read.tensor)?;
                self.stream(eu, *slot).ocm_wide_weights(&read.view)?;
            } else {
                self.read(eu, *slot, read)?;
            }
        }
        let unit = self.unit(eu);
        let bank = unit.conv_jobs % 2;
        unit.conv_jobs += 1;
        conv_core(&mut unit.streams[CONV_CORE], conv, bank);

        let Write { tensor, view } = &conv.output;
        if let Pass::Middle = conv.pass {
            self.await_tensor(eu, CONV_OUTPUT, *tensor)?;
            self.stream(eu, CONV_OUTPUT).ocm_add(view)?;
        } else {
            self.await_earlier(eu, CONV_OUTPUT, &conv.output)?;
            self.stream(eu, CONV_OUTPUT).ocm_transfer(view)?;
        }
        let done = self.post_write(eu, CONV_OUTPUT, &conv.output)?;
        for (_, read) in reads {
            self.end_read(eu, read.tensor, done);
        }
        Ok(())
    }

    /// One TENG job. `reads` has the input port of each read.
    fn teng(
        &mut self,
        eu: EuId,
        reads: &[(usize, &Read)],
        output: &Write,
        core: impl FnOnce(&mut Stream) -> Result<(), String>,
    ) -> Result<(), String> {
        for (port, read) in reads {
            self.read(eu, *port, read)?;
        }
        core(self.stream(eu, TENG_CORE))?;
        self.await_earlier(eu, TENG_OUTPUT, output)?;
        self.stream(eu, TENG_OUTPUT).ocm_transfer(&output.view)?;
        let done = self.post_write(eu, TENG_OUTPUT, output)?;
        for (_, read) in reads {
            self.end_read(eu, read.tensor, done);
        }
        Ok(())
    }

    fn vector(&mut self, eu: EuId, job: &VectorJob) -> Result<(), String> {
        let mut reads = Vec::new();
        for (port, read) in job.op.ports().iter().zip(&job.inputs) {
            reads.push((TENG_INPUT + port, &read.1));
        }
        self.teng(eu, &reads, &job.output.1, |core| vector_core(core, job))
    }

    fn function(&mut self, eu: EuId, job: &FunctionJob) -> Result<(), String> {
        let mut reads = vec![(TENG_INPUT, &job.table)];
        reads.extend(
            job.inputs()
                .into_iter()
                .map(|(port, (_, read))| (TENG_INPUT + port, read)),
        );
        self.teng(eu, &reads, &job.output.1, |core| function_core(core, job))
    }
}

impl Scheduler {
    fn arrange(&mut self, eu: EuId, job: &ArrangeJob) -> Result<(), String> {
        self.read(eu, DAU_INPUT, &job.input)?;
        arrange_core(self.stream(eu, DAU_CORE), job)?;
        self.await_earlier(eu, DAU_OUTPUT, &job.output)?;
        self.stream(eu, DAU_OUTPUT).ocm_transfer(&job.output.view)?;
        let done = self.post_write(eu, DAU_OUTPUT, &job.output)?;
        self.end_read(eu, job.input.tensor, done);
        Ok(())
    }
}

/// Fields of the DAU core registers.
mod dau {
    pub const PACK: u32 = 0;
    pub const TRANSPOSE: u32 = 1;
    pub const ADD_ZEROS: u32 = 2;
    /// Lengths of the zeros and of the data, in units of 4 bits.
    pub const REG_ZEROS: [(u8, u32); 2] = [(0x3, 0), (0x4, 1)];
    pub const REG_ZEROS_LEN: u8 = 0x5;
    pub const REG_DATA_LEN: u8 = 0x6;
    pub const REG_ZEROS_AFTER: Range<u8> = 0x7..0x9;
    /// Pairs of index bits that a transpose exchanges.
    pub const REG_SWAPS: u8 = 0x9;
    pub const SWAPS: usize = 8;
    /// The vendor compiler sets these registers to 0 before the first job.
    pub const UNUSED: Range<u8> = 0x14..0x16;

    use std::ops::Range;
}

fn arrange_core(stream: &mut Stream, job: &ArrangeJob) -> Result<(), String> {
    let data = job.input.view.lines() * job.input.view.line_bytes;
    for addr in dau::UNUSED {
        stream.set(addr, 0);
    }
    let mode = match job.arrange {
        Arrange::Pack => dau::PACK,
        Arrange::Transpose(element) => {
            let swaps: &[u32] = match element {
                ElementType::FP32 => &[0x1b1, 0x1a0],
                // Both exchange units of 2 bytes.
                ElementType::FP8_E4M3 | ElementType::BF16 => &[0x1c7, 0x1b3, 0x1a1, 0x190],
                other => return Err(format!("a transpose of {other:?} is not known")),
            };
            for index in 0..dau::SWAPS {
                let swap = swaps.get(index).map_or(0, |&swap| swap);
                stream.set(dau::REG_SWAPS + index as u8, swap);
            }
            dau::TRANSPOSE
        }
        Arrange::AddZeros => {
            let zeros = job.output.view.line_bytes - data;
            for (addr, value) in dau::REG_ZEROS {
                stream.set(addr, value);
            }
            stream.set(dau::REG_ZEROS_LEN, 2 * zeros);
            stream.set(dau::REG_DATA_LEN, 2 * data);
            for addr in dau::REG_ZEROS_AFTER {
                stream.set(addr, 0);
            }
            dau::ADD_ZEROS
        }
    };
    stream.set(dau_core::MODE, mode);
    stream.set(dau_core::IN_BEATS_M1, job.input.view.beats() - 1);
    stream.set(dau_core::OUT_BEATS_M1, job.output.view.beats() - 1);
    stream.start(1);
    stream.wait_idle();
    Ok(())
}

/// Flags of an SDMA core.
const FROM_OCM: u32 = 1;
const FROM_DRAM: u32 = 2;
const GATHER: u32 = 0x20;
const SCATTER: u32 = 0x40;

fn sdma_core(stream: &mut Stream, source: u32, from: &View, to: &View) -> Result<(), String> {
    if from.beats() != to.beats() {
        return Err(format!(
            "a copy reads {} beats but writes {}",
            from.beats(),
            to.beats()
        ));
    }
    let beats = from.beats() - 1;
    let from_dram = source == FROM_DRAM;
    stream.set(sdma_regs::FLAGS, source);
    stream.set(sdma_regs::DRAM_BEATS_M1, if from_dram { beats } else { 0 });
    stream.set(sdma_regs::OCM_BEATS_M1, if from_dram { 0 } else { beats });
    stream.set(sdma_regs::OUT_BEATS_M1, beats);
    stream.set(sdma_regs::CRC, 0);
    stream.start(1);
    stream.wait_idle();
    Ok(())
}

/// Load or store selected rows. `inputs` are the data of the system stream and of the OCM stream.
fn rows_core(stream: &mut Stream, rows: &SelectedRows, mode: u32, inputs: [&View; 2], data: &View) {
    stream.set(sdma_regs::FLAGS, FROM_OCM | FROM_DRAM | mode);
    stream.set(sdma_regs::DRAM_BEATS_M1, inputs[0].beats() - 1);
    stream.set(sdma_regs::OCM_BEATS_M1, inputs[1].beats() - 1);
    stream.set(sdma_regs::OUT_BEATS_M1, data.beats() - 1);
    stream.set(sdma_regs::CRC, 0);
    stream.selected_rows(rows, mode == GATHER);
    stream.start(1);
    stream.wait_idle();
}

/// Fields of the TENG core registers for a table lookup.
mod lookup {
    pub const TABLE_ENTRIES: u32 = 256;
    pub const ENTRY_BYTES: u32 = 2;
    /// Flags: use input 0, and write the output.
    pub const READ: u32 = 0x28;
    pub const READ_AND_WRITE: u32 = 0x128;
    pub const LOAD_TABLE: u32 = 0x22_0000;
    pub const LOOK_UP: u32 = 0x24_0000;
    /// Registers of the arithmetic that a lookup does not use. They must be 0.
    pub const UNUSED: [Range<u8>; 3] = [0x8..0x11, 0x3a..0x3d, 0x4a..0x4b];
    /// The length minus one again, in the high half.
    pub const REG_LEN_HIGH: u8 = 0x3e;
    pub const REG_ENTRY_MODE: u8 = 0x3f;
    pub const ENTRY_16_BITS: u32 = 0x2000_0000;

    use std::ops::Range;
}

/// Load the table, then replace each byte of the codes with its entry.
fn lookup_core(stream: &mut Stream, job: &LookupJob) -> Result<(), String> {
    const TABLE_BYTES: u32 = lookup::TABLE_ENTRIES * lookup::ENTRY_BYTES;
    let codes = &job.codes.view;
    let output = &job.output.view;
    if job.table.view.line_bytes != TABLE_BYTES
        || output.line_bytes != codes.line_bytes * lookup::ENTRY_BYTES
        || output.lines() != codes.lines()
    {
        return Err("the sizes of a table lookup do not agree".into());
    }
    stream.set(teng_core::FLAGS, lookup::READ);
    for addr in lookup::UNUSED.into_iter().flatten() {
        stream.set(addr, 0);
    }
    for (addr, value) in [
        (teng_core::IN0_BEATS_M1, job.table.view.beats() - 1),
        (teng_core::LUT_MODE, lookup::LOAD_TABLE),
        (teng_core::LUT_LEN_M1, lookup::TABLE_ENTRIES - 1),
        (lookup::REG_LEN_HIGH, 0),
        (lookup::REG_ENTRY_MODE, 0),
        (teng_core::CRC, 0),
    ] {
        stream.set(addr, value);
    }
    stream.start(1);
    stream.wait_idle();
    for (addr, value) in [
        (teng_core::FLAGS, lookup::READ_AND_WRITE),
        (teng_core::IN0_BEATS_M1, codes.beats() - 1),
        (teng_core::OUT_BEATS_M1, output.beats() - 1),
        (teng_core::LUT_MODE, lookup::LOOK_UP),
        (teng_core::LUT_LEN_M1, codes.line_bytes - 1),
        (lookup::REG_LEN_HIGH, (codes.line_bytes - 1) << 16),
        (lookup::REG_ENTRY_MODE, lookup::ENTRY_16_BITS),
    ] {
        stream.set(addr, value);
    }
    stream.start(1);
    stream.wait_idle();
    Ok(())
}

/// Fields of the CONV core registers.
mod conv {
    pub const IGNORE_LOAD: u32 = 1;
    pub const IGNORE_COMPUTE: u32 = 2;
    pub const START_COMPUTE: u32 = 1;
    pub const START_LOAD: u32 = 2;
    /// Load flags: what to load, the bank, and the enable of the read port.
    pub const LOAD_WEIGHTS: u32 = 0x101;
    pub const LOAD_BANK: u32 = 7;
    /// Compute reads weights from bank 0 or 1.
    pub const COMPUTE_BANK: u32 = 30;
    /// Enables of the read ports: input and weights, and partial sums.
    pub const PORTS: u32 = 5;
    pub const SUMS_PORT: u32 = 2;
    /// Loads the parameters of a product: the zero offsets and the scales.
    pub const LOAD_PARAMS: u32 = 0x102;
    /// Position of the number of output blocks minus one in the mode.
    pub const OUTPUT_BLOCKS: u32 = 26;
    /// Pass bits: do not add to earlier sums, add the sums of the port, and do not scale.
    pub const NO_SUMS: u32 = 1 << 22;
    pub const ADD_SUMS: u32 = 1 << 23;
    pub const PARTIAL: u32 = 1 << 28;
    /// Bytes of activations that the array buffer holds. It holds as many whole rows as fit.
    pub const BUFFER_BYTES: u32 = 4096;
    pub const BUFFER_ROWS: u32 = 16;
    /// Rows of the array, and the position of the field for a batch that is shorter.
    pub const ARRAY_ROWS: u32 = 8;
    pub const REPEAT: u32 = 30;
    pub const BATCH: u32 = 12;
    /// Always 1.0 as a 32-bit float.
    pub const REG_SCALE: u8 = 0x14;

    /// Codes of number formats in the registers.
    #[derive(Clone, Copy)]
    pub struct Codes {
        pub input: u32,
        pub weights: u32,
        /// Weights for each scale. With 0, an output has one scale.
        pub group: u32,
        pub scale: u32,
        /// A bit that the type of the weights sets. Its function is not known.
        pub multiply: u32,
        pub results: u32,
    }

    /// Results of a product that writes partial sums.
    pub const PARTIAL_RESULTS: u32 = 6;

    impl Codes {
        pub fn load_shape(&self) -> u32 {
            self.weights << 20 | self.input << 25 | self.group << 28
        }

        pub fn load_params(&self) -> u32 {
            LOAD_PARAMS | self.scale << 10
        }

        pub fn batch(&self) -> u32 {
            self.group << 28
        }

        pub fn compute(&self, results: u32) -> u32 {
            let types = self.input << 16 | self.weights << 19 | results << 24 | self.scale << 27;
            types | self.multiply << 31
        }

        /// The value for positions outside of the input.
        pub fn padding(&self) -> u32 {
            match self.input {
                0 => 0x80,
                _ => 0,
            }
        }
    }
}

fn conv_codes(format: &Format) -> conv::Codes {
    let (weights, group, scale, multiply) = match *format {
        Format::S8 { .. } => (0, 0, 0, 1),
        Format::Groups {
            weights,
            group,
            scale,
            ..
        } => {
            let (code, multiply) = match weights {
                Weights::S4 => (0, 1),
                Weights::Table(_) => (8, 1),
                Weights::Fp8 => (4, 1),
                Weights::Mxfp4 => (12, 0),
                Weights::Mxfp8 => (15, 0),
            };
            let scale = match scale {
                ScaleType::Fp32 => 0,
                ScaleType::Bf16 => 2,
                ScaleType::Fp8 => 3,
                ScaleType::E8m0 => 5,
            };
            // The units have a scale for each 16 of these weights, but use the code of 32.
            let group = match weights {
                Weights::Mxfp8 => Group::Of32,
                _ => group,
            };
            (code, group as u32, scale, multiply)
        }
        Format::Bf16 { .. } => (6, 0, 0, 0),
        Format::Nvfp4 { .. } => (18, Group::Of16 as u32, 3, 1),
    };
    conv::Codes {
        input: match format.input() {
            ElementType::S8 => 0,
            _ => 6,
        },
        weights,
        group,
        scale,
        multiply,
        results: match format.output() {
            ElementType::S8 => 0,
            ElementType::FP32 => conv::PARTIAL_RESULTS,
            _ => 4,
        },
    }
}

fn conv_core(stream: &mut Stream, job: &ConvJob, bank: u32) {
    let codes = conv_codes(&job.format);
    let (input_block, output_block) = job.format.block();
    let in_blocks = job.input_channels / input_block;
    let out_blocks = job.output_channels / output_block;
    let table = match job.format {
        Format::Groups {
            weights: Weights::Table(values),
            ..
        } => values,
        _ => [0; 8],
    };
    let batch = (job.batch - 1) << conv::BATCH;
    // The array computes a short batch again until its rows are full.
    let array_rows = job.batch.min(conv::ARRAY_ROWS).next_power_of_two();
    let repeat = (conv::ARRAY_ROWS / array_rows).ilog2();
    let mode =
        (repeat << conv::REPEAT) | ((out_blocks - 1) << conv::OUTPUT_BLOCKS) | (8 * in_blocks - 8);
    let (pass, results) = match job.pass {
        Pass::Whole => (conv::NO_SUMS, codes.results),
        Pass::First => (conv::NO_SUMS | conv::PARTIAL, conv::PARTIAL_RESULTS),
        Pass::Middle => (conv::PARTIAL, conv::PARTIAL_RESULTS),
        Pass::Last { .. } => (conv::ADD_SUMS, codes.results),
    };
    let rows = conv::BUFFER_BYTES / job.input.view.line_bytes;
    let compute = codes.compute(results) | (bank << conv::COMPUTE_BANK);

    stream.set(
        conv_regs::LOAD_SHAPE,
        codes.load_shape() | ((out_blocks - 1) << 13) | (in_blocks - 1),
    );
    stream.set(
        conv_regs::LOAD_FLAGS,
        conv::LOAD_WEIGHTS | (bank << conv::LOAD_BANK),
    );
    stream.set(conv_regs::LOAD_BEATS_M1, job.weights.view.beats() - 1);
    for (addr, value) in (conv_regs::WEIGHT_LUT0..).zip(table) {
        stream.set(addr, value);
    }
    stream.start(conv::START_LOAD);
    stream.set(conv_regs::IDLE_MASK, conv::IGNORE_COMPUTE);
    stream.wait_idle();
    stream.set(
        conv_regs::LOAD_FLAGS,
        codes.load_params() | (bank << conv::LOAD_BANK),
    );
    stream.set(conv_regs::LOAD_BEATS_M1, job.params.view.beats() - 1);
    stream.start(conv::START_LOAD);
    stream.wait_idle();
    stream.set(conv_regs::IDLE_MASK, conv::IGNORE_LOAD);
    stream.wait_idle();
    let mut ports = conv::PORTS;
    if let Pass::Last { sums } = &job.pass {
        ports |= conv::SUMS_PORT;
        stream.set(conv_regs::SUMS_BEATS_M1, sums.view.beats() - 1);
    }
    for (addr, value) in [
        (conv_regs::PORTS, ports),
        (conv_regs::BATCH, codes.batch() | batch),
        (conv_regs::COMPUTE, compute),
        (conv_regs::MODE, mode),
        (conv_regs::PASS, pass | batch),
        (
            conv_regs::BUFFER,
            (rows << conv::BUFFER_ROWS) | codes.padding(),
        ),
        (conv::REG_SCALE, 1.0f32.to_bits()),
        (conv_regs::IN_BEATS_M1, job.input.view.beats() - 1),
        (conv_regs::OUT_BEATS_M1, job.output.view.beats() - 1),
        (conv_regs::CRC, 0),
    ] {
        stream.set(addr, value);
    }
    stream.start(conv::START_COMPUTE);
}

/// Put streams in one section, one after the other. The section has no address yet.
fn section(name: &str, streams: Vec<StreamCode>, stored: bool) -> Vec<Code> {
    if streams.is_empty() {
        return Vec::new();
    }
    vec![Code {
        name: format!("{name}.0"),
        ocm: Vec::new(),
        stored,
        streams,
    }]
}

fn code_bytes(code: &Code) -> u32 {
    let lines: usize = code.streams.iter().map(StreamCode::lines).sum();
    (lines * LINE_BYTES) as u32
}

/// The OCM for the microcode of a kernel.
fn code_range(module: &Module, kernel: &Kernel) -> Range<u32> {
    let pointers = pointer_names(module).len() as u32;
    let pointers_end = (pointers * POINTER_BYTES).next_multiple_of(LINE_BYTES as u32);
    IO_CODE_START.max(pointers_end)..kernel.start()
}

/// The address of the compute microcode, if each segment fits alone. It is higher than
/// `PROGRAMS_START` if a segment has more IO microcode.
fn compute_start(segments: &[Segment], range: &Range<u32>) -> Result<u32, String> {
    let most = |codes: fn(&Segment) -> &Vec<Code>| {
        let sizes = segments.iter().flat_map(codes).map(code_bytes);
        sizes.fold(0, u32::max)
    };
    let (io, compute) = (most(|s| &s.io), most(|s| &s.compute));
    let compute_start = PROGRAMS_START.max(range.start + io);
    if compute_start + compute > range.end {
        return Err(format!(
            "a segment has {io} bytes of io microcode, and one has {compute} bytes of compute \
             microcode, but they have the OCM range {range:#x?}. program_bytes sets the size"
        ));
    }
    Ok(compute_start)
}

/// Give the segments the same two addresses: one for the IO microcode, and one for the compute
/// microcode.
fn place_in_turn(segments: &mut [Segment], range: Range<u32>) -> Result<(), String> {
    let compute_start = compute_start(segments, &range)?;
    for segment in segments {
        for code in &mut segment.io {
            code.ocm = vec![range.start];
        }
        for code in &mut segment.compute {
            code.ocm = vec![compute_start];
        }
    }
    Ok(())
}

/// Copy a section of compressed microcode to OCM.
fn copy(section: &Code) -> Vec<Statement> {
    let base = |gpr, addr| Inst::mv(EuId::Dispatcher, gpr, addr, 0, u32::MAX).into();
    let set = |addr, value| Inst::ldi(EuId::Dispatcher, addr, value);
    let symbol = |addr, symbol: fn(String) -> Symbol| {
        Statement::with_symbol(set(addr, 0), symbol(section.name.clone()))
    };
    vec![
        base(1, dispatcher::IDMA_SRC_BASE_LO),
        base(2, dispatcher::IDMA_SRC_BASE_HI),
        base(0, dispatcher::IDMA_DST_BASE),
        symbol(dispatcher::IDMA_SRC, Symbol::Source),
        symbol(dispatcher::IDMA_DST, |name| {
            Symbol::Ocm(Copy { name, place: 0 })
        }),
        symbol(dispatcher::IDMA_PACKED_LEN_M1, Symbol::PackedLenM1),
        symbol(dispatcher::IDMA_RAW_LEN_M1, Symbol::RawLenM1),
        set(dispatcher::IDMA_LZ, 1).into(),
        symbol(dispatcher::IDMA_PACKED_CRC, Symbol::PackedCrc),
        symbol(dispatcher::IDMA_RAW_CRC, Symbol::RawCrc),
        set(dispatcher::IDMA_START, 1).into(),
    ]
}

/// Give a stream to its unit. The unit starts it immediately.
fn start(stream: &StreamCode, scratch: u8) -> [Statement; 4] {
    const FIFO_REGS: u8 = unit::FIFO1_ADDRESS - unit::FIFO0_ADDRESS;
    let fifo = unit::FIFO0_ADDRESS + FIFO_REGS * stream.slot as u8;
    let name = stream.label.clone();
    let line = Symbol::Line(Copy { name, place: 0 });
    let lines = Symbol::LinesM1(stream.label.clone());
    [
        Statement::with_symbol(Inst::add(AddType::SetGprAndImm, scratch, 0, 0), line),
        Inst::mv(stream.eu, scratch, fifo, 0, u32::MAX).into(),
        Statement::with_symbol(Inst::ldi(stream.eu, fifo + 1, 0), lines),
        Inst::ldi(stream.eu, unit::DOORBELL, 1 << stream.slot).into(),
    ]
}

/// Code of one dispatcher program for each segment.
struct ProgramCode<'a> {
    vnpu: u8,
    segments: Vec<&'a [Code]>,
    /// Runs before all other work of the core.
    first: Vec<Inst>,
    /// Runs before the first streams start.
    before_streams: Option<Inst>,
    /// Each segment has OCM of its own for its microcode, so the core copies it only once.
    stays: bool,
    repeat: Option<Repeat>,
    until: &'a BTreeMap<usize, u32>,
    when: &'a [When],
    channels: &'a BTreeMap<usize, Vec<Handshake>>,
    /// Values of the sync registers before each segment, and after the last one.
    counts: &'a [Counts],
}

/// Values of sync registers. A register that is not here has the value 0.
type Counts = BTreeMap<u16, u16>;

impl ProgramCode<'_> {
    /// Go to `target` if the 32-bit value at an OCM address is 0. All units are idle here.
    fn go_if_zero(&self, word: u32, target: String) -> Vec<Statement> {
        let mut statements = Vec::new();
        if self.vnpu == COMPUTE {
            statements.push(Inst::ldm_dispatcher(WORD_GPR, 0, 0, word / 4).into());
        }
        statements.push(Inst::barrier().into());
        statements.push(branch(WORD_GPR, target));
        statements
    }

    /// Change sync registers from the values `from` to the values `to`.
    fn set_counts(&self, from: usize, to: usize) -> Vec<Statement> {
        if self.vnpu != COMPUTE {
            return Vec::new();
        }
        let (low, high) = (from.min(to), from.max(to));
        let value = |at: usize, register| self.counts[at].get(register).copied().unwrap_or(0);
        let changed = self.counts[high]
            .keys()
            .filter(|&r| value(low, r) != value(high, r));
        changed
            .map(|r| Inst::sync(0, 0, *r, 0, 0, 0, false, value(to, r)).into())
            .collect()
    }

    /// Run the channels that are after this number of segments. All units are idle here, so the
    /// data of the segments is in DRAM.
    fn run_channels(&self, segments: usize) -> Vec<Statement> {
        let Some(channels) = self.channels.get(&segments) else {
            return Vec::new();
        };
        let mut statements = Vec::new();
        if self.vnpu == COMPUTE {
            let sync = |wait, register, value| {
                let group = SyncOp::SHARED_GROUP;
                Statement::from(Inst::sync(
                    wait, group, register, SHARED_GPR, 0, 0, false, value,
                ))
            };
            for start in channels.iter().filter_map(|c| c.start) {
                statements.push(sync(0, start, 1));
            }
            for complete in channels.iter().filter_map(|c| c.complete) {
                statements.push(sync(1, complete, 1));
                statements.push(sync(0, complete, 0));
            }
        }
        statements.push(Inst::barrier().into());
        statements
    }
}

/// Go to a label if the value of a dispatcher register is 0.
fn branch(gpr: u8, target: String) -> Statement {
    Statement::with_symbol(Inst::branchz(gpr, 0), Symbol::Offset(target))
}

fn with_label(inst: Inst, label: String) -> Statement {
    let mut statement = Statement::from(inst);
    statement.label = Some(label);
    statement
}

/// Dispatcher registers of a loop. Both programs of a core use the same registers.
const LEFT_GPR: u8 = 4;
const RUN_GPR: u8 = 5;
const WORD_GPR: u8 = 6;
/// The base of the shared sync registers, in a kernel with channels.
const SHARED_GPR: u8 = 7;
/// The value of this register is always 0, so a jump goes only to its offset.
const ZERO_GPR: u8 = 63;
const LOOP_START: &str = "repeat";
const LOOP_END: &str = "end";

/// Go to the start of the loop, or continue after `LOOP_END`. All units are idle here, and the
/// programs have equal numbers of barriers.
fn repeat(code: &ProgramCode, repeat: Repeat) -> Vec<Statement> {
    let mut statements = code.set_counts(code.segments.len(), 0);
    if code.vnpu == COMPUTE {
        statements.push(Inst::add(AddType::AddImm, LEFT_GPR, 0, -1).into());
        statements.push(Inst::ldm_dispatcher(RUN_GPR, 0, 0, repeat.run / 4).into());
    }
    statements.push(Inst::barrier().into());
    statements.push(branch(RUN_GPR, LOOP_END.into()));
    statements.push(branch(LEFT_GPR, LOOP_END.into()));
    statements.push(jump_back(LOOP_START.into()));
    statements
}

fn jump_back(target: String) -> Statement {
    let jump = Inst::jump(ZERO_GPR, false, false, 0);
    Statement::with_symbol(jump, Symbol::Offset(target))
}

/// Run the streams of a segment again while the value at `word` is 0.
fn until(code: &ProgramCode, segment: usize, word: u32, streams: String) -> Vec<Statement> {
    let (again, next) = (format!("again{segment}"), format!("next{segment}"));
    let mut statements = code.go_if_zero(word, again.clone());
    statements.push(branch(ZERO_GPR, next.clone()));
    statements.push(with_label(Inst::wait_idle(WAIT_UNITS), again));
    statements.extend(code.set_counts(segment + 1, segment));
    statements.extend([Inst::barrier().into(), jump_back(streams)]);
    statements.push(with_label(Inst::barrier(), next));
    statements
}

/// The end of segments that do not always run. Later jobs can wait for the counts of these
/// segments, so the sync registers get the same values in both cases.
fn end_when(code: &ProgramCode, index: usize, when: &When) -> Vec<Statement> {
    let Range { start, end } = when.segments;
    let done = format!("done{index}");
    let mut statements = vec![branch(ZERO_GPR, done.clone())];
    statements.push(with_label(
        Inst::wait_idle(WAIT_UNITS),
        format!("skip{index}"),
    ));
    statements.extend(code.set_counts(start, end));
    statements.push(with_label(Inst::barrier(), done));
    statements
}

const WAIT_IDMA: u8 = 1;
const WAIT_UNITS: u8 = 2;

fn program(code: &ProgramCode) -> Program {
    // Both programs of a core must have the same number of barriers.
    let mut statements: Vec<Statement> = vec![Inst::wait_idle(WAIT_IDMA).into()];
    statements.extend(code.first.iter().map(|&inst| Statement::from(inst)));
    if let (COMPUTE, Some(repeat)) = (code.vnpu, code.repeat) {
        let set = Inst::add(AddType::SetImm, LEFT_GPR, 0, repeat.times as i32);
        statements.push(set.into());
    }
    statements.push(Inst::barrier().into());
    if code.stays {
        for section in code.segments.iter().copied().flatten() {
            statements.extend(copy(section));
            statements.push(Inst::wait_idle(WAIT_IDMA).into());
        }
    }
    // The microcode of a single segment also stays in OCM.
    let copy_again = !code.stays && code.segments.len() > 1;
    let mut loop_start = code.repeat.map(|_| LOOP_START.to_string());
    let mut before_streams = code.before_streams;
    for (number, sections) in code.segments.iter().enumerate() {
        statements.extend(code.run_channels(number));
        let whens = code.when.iter().enumerate();
        let mut tested = false;
        for (index, when) in whens.clone().rev() {
            if when.segments.start == number {
                // Both programs must read the register before the next test changes it.
                if tested {
                    statements.push(Inst::barrier().into());
                }
                tested = true;
                statements.extend(code.go_if_zero(when.word, format!("skip{index}")));
            }
        }
        let segment_start = statements.len();
        if !code.stays {
            for (index, section) in sections.iter().enumerate() {
                if index > 0 {
                    statements.push(Inst::wait_idle(WAIT_IDMA).into());
                }
                statements.extend(copy(section));
                if index == 0 {
                    statements.push(Inst::barrier().into());
                }
            }
            if sections.is_empty() {
                statements.push(Inst::barrier().into());
            }
            statements.push(Inst::wait_idle(WAIT_IDMA).into());
        }
        statements.extend(before_streams.take().map(Statement::from));
        let streams_start = statements.len();
        let mut enabled = 0u16;
        for stream in sections.iter().flat_map(|s| &s.streams) {
            enabled |= 1 << (stream.eu as u8 - 1);
        }
        if enabled != 0 {
            statements.push(Inst::wait_auth(enabled).into());
        }
        let mut last = None;
        for stream in sections.iter().flat_map(|s| &s.streams) {
            if last.replace(stream.eu) != Some(stream.eu) {
                statements.push(Inst::mv(stream.eu, 0, unit::OCM_BASE, 0, u32::MAX).into());
            }
            statements.extend(start(stream, 14 + code.vnpu));
        }
        // The next segment replaces the microcode and the tensors of both programs.
        statements.extend([Inst::wait_idle(WAIT_UNITS).into(), Inst::barrier().into()]);
        if loop_start.is_some() {
            let start = if copy_again {
                segment_start
            } else {
                streams_start
            };
            statements[start].label = loop_start.take();
        }
        if let Some(&word) = code.until.get(&number) {
            let label = &mut statements[streams_start].label;
            let streams = label.get_or_insert_with(|| format!("streams{number}"));
            let streams = streams.clone();
            statements.extend(until(code, number, word, streams));
        }
        for (index, when) in whens {
            if when.segments.end == number + 1 {
                statements.extend(end_when(code, index, when));
            }
        }
    }
    statements.extend(code.run_channels(code.segments.len()));
    if let Some(looped) = code.repeat {
        statements.extend(repeat(code, looped));
    }
    let mut end = Statement::from(Inst::barrier());
    end.label = code.repeat.map(|_| LOOP_END.to_string());
    statements.push(end);
    if code.vnpu == IO {
        statements.push(Inst::interrupt().into());
    }
    statements.push(Inst::exit().into());
    Program {
        vnpu: code.vnpu,
        statements,
    }
}

/// Microcode of one segment.
struct Segment {
    io: Vec<Code>,
    compute: Vec<Code>,
}

/// Give each segment OCM of its own for its microcode. Returns false if `range` is too small.
fn place_all(segments: &mut [Segment], range: Range<u32>) -> bool {
    let sections = segments.iter().flat_map(|s| s.io.iter().chain(&s.compute));
    if sections.map(code_bytes).sum::<u32>() > range.end - range.start {
        return false;
    }
    let mut next = range.start;
    for segment in segments {
        for code in segment.io.iter_mut().chain(&mut segment.compute) {
            code.ocm = vec![next];
            next += code_bytes(code);
        }
    }
    true
}

impl Scheduler {
    /// Take the streams of the segment `index`. The counts of completed writes continue.
    fn end_segment(&mut self, index: usize, stored: bool) -> Result<Segment, String> {
        let mut compute = Vec::new();
        let mut io = Vec::new();
        for (&unit_index, unit) in &mut self.units {
            let eu = EuId::from_index(unit_index)?;
            let kind = UnitKind::of(eu)?;
            let out = if kind == UnitKind::Sdma {
                &mut io
            } else {
                &mut compute
            };
            let streams = std::mem::replace(&mut unit.streams, new_streams());
            for ((slot, stream), (name, _)) in streams.iter().enumerate().zip(kind.streams()) {
                if !stream.is_empty() {
                    out.push(StreamCode {
                        label: format!("{}.{name}.{index}", eu.name()),
                        eu,
                        slot,
                        insts: stream.insts().to_vec(),
                    });
                }
            }
        }
        Ok(Segment {
            io: section(&format!("io{index}"), io, stored),
            compute: section(&format!("compute{index}"), compute, stored),
        })
    }
}

/// Finds a kernel that `schedule` must refuse before it has all its segments.
#[derive(Default)]
pub struct EarlyCheck {
    /// The least number of writes that each unit must count.
    writes: BTreeMap<u8, u16>,
    /// The most jobs of a segment until now.
    most_jobs: usize,
}

impl EarlyCheck {
    /// Check the last segment of the kernel, which has all its jobs.
    pub fn add_segment(&mut self, module: &Module, kernel: &Kernel) -> Result<(), String> {
        let jobs = kernel.segments().last().ok_or("no segment")?;
        for (eu, job) in jobs {
            if !matches!(job, Job::Store { .. } | Job::Scatter { .. }) {
                let count = self.writes.entry(*eu as u8).or_default();
                *count = next_count(*count)?;
            }
        }
        // A segment with fewer jobs usually has less microcode, and `schedule` checks it.
        if jobs.len() <= self.most_jobs {
            return Ok(());
        }
        self.most_jobs = jobs.len();
        let mut scheduler = Scheduler {
            alone: true,
            ..Scheduler::default()
        };
        for (eu, job) in jobs {
            scheduler.job(*eu, job)?;
        }
        let segment = scheduler.end_segment(0, false)?;
        compute_start(&[segment], &code_range(module, kernel))?;
        Ok(())
    }
}

/// Schedule the jobs of a kernel on one core.
pub fn schedule(module: &Module, kernel: &Kernel) -> Result<Core, String> {
    /// The runtime sets this dispatcher register to the base of the shared sync registers.
    const SHARED_SYNC_GPR: u8 = 3;
    let code_range = code_range(module, kernel);
    let mut scheduler = Scheduler::default();
    let mut segments = Vec::new();
    let mut counts = vec![Counts::new()];
    let mut shared_registers = BTreeSet::new();
    for (index, jobs) in kernel.segments().iter().enumerate() {
        for (eu, job) in jobs {
            if let Job::Exchange(exchange) = job {
                shared_registers.insert(exchange.register);
            }
            scheduler.job(*eu, job)?;
        }
        segments.push(scheduler.end_segment(index, kernel.stored())?);
        let done = scheduler.units.iter();
        let done = done.map(|(&eu, unit)| Ok((sync_reg(eu)?, unit.writes_done)));
        counts.push(done.collect::<Result<_, String>>()?);
    }
    let loops = kernel.repeat().is_some() && segments.len() > 1;
    let stays = loops && place_all(&mut segments, code_range.clone());
    if !stays {
        place_in_turn(&mut segments, code_range)?;
    }
    // A shared register keeps its value from the last kernel.
    let clear = |register| {
        Inst::sync(
            0,
            SyncOp::SHARED_GROUP,
            register,
            SHARED_SYNC_GPR,
            0,
            0,
            false,
            0,
        )
    };
    let mut first: Vec<Inst> = shared_registers.into_iter().map(clear).collect();
    if !kernel.channels().is_empty() {
        let pointer_at = module.pointer(CORE_SHARED_MEMORY)? * POINTER_BYTES;
        first.push(Inst::ldm_dispatcher(SHARED_GPR, 0, 0, pointer_at / 4));
    }
    let dram_bytes = scheduler.dram_bytes;
    let traffic = Inst::ldi(EuId::Dispatcher, dispatcher::DRAM_BYTES, dram_bytes);
    let programs = vec![
        program(&ProgramCode {
            vnpu: COMPUTE,
            segments: segments.iter().map(|s| s.compute.as_slice()).collect(),
            first,
            before_streams: None,
            stays,
            repeat: kernel.repeat(),
            until: kernel.until(),
            when: kernel.when(),
            channels: kernel.channels(),
            counts: &counts,
        }),
        program(&ProgramCode {
            vnpu: IO,
            segments: segments.iter().map(|s| s.io.as_slice()).collect(),
            first: Vec::new(),
            before_streams: Some(traffic),
            stays,
            repeat: kernel.repeat(),
            until: kernel.until(),
            when: kernel.when(),
            channels: kernel.channels(),
            counts: &counts,
        }),
    ];
    let mut code = Vec::new();
    for segment in segments {
        code.extend(segment.io);
        code.extend(segment.compute);
    }
    Ok(Core { code, programs })
}
