//! Instruction stream of one port or one compute core.

use super::kernel::{
    DramAddress, Exchange, SelectedRows, View, BEAT_BYTES, OCM_START, POINTER_BYTES,
};
use super::schedule::SLOTS;
use crate::isa::{AddType, EuId, Inst, SyncOp};
use crate::regs::{ocm_dma, sdma_core, system_dma};
use std::collections::HashMap;

const TARGET_OCM: u32 = 0;
const TARGET_DRAM: u32 = 0x40;
const LOOPS: u8 = 4;
/// Starts a transfer that gets its addresses from the core of the unit.
const START_SELECTED: u32 = 2;
/// The SDMA core reads the selected rows from DRAM. Without it, a gather does not complete.
const ROWS_FROM_DRAM: u32 = 1 << 24;
/// How a CONV output stream combines its data with the data in OCM.
const REPLACE: u32 = 0;
const ADD_PARTIAL_SUMS: u32 = 0xb;
/// Reads 16-bit weights in the order of the CONV array.
const WIDE_WEIGHTS: u32 = 0x40;
/// Parts of the order registers that do not depend on the address. The low bits have the end of
/// the data, and its distance to the start of the tensors as a negative number, in beats.
const WIDE_ORDER: [u32; 2] = [0x0ec3_b000, 0x2e1b_8400];
const ORDER_BITS: u32 = 10;

/// The dispatcher sets the first registers of a unit to the core's OCM base.
const FIRST_FREE_GPR: u8 = 2;
/// All streams of a unit use the same registers, and they run at the same time. Thus each
/// stream has its own part.
const STREAM_GPRS: u8 = (64 - FIRST_FREE_GPR) / SLOTS as u8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Cached {
    /// Pointer at an OCM address.
    Pointer(u32),
    /// Value of the scalar at an OCM address.
    Scalar(u32),
    /// Result of an address calculation.
    Sum,
    /// The same, and a number of bytes that the kernel calculated.
    SumAndStart,
    /// Base of the sync registers that cores share, from the pointer with this index.
    SharedSync(u32),
}

/// Contents of a unit register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Content {
    Value(u32),
    /// The OCM base, which the dispatcher puts in this GPR. No stream changes it.
    Base(u8),
}

/// Emits a register write only if it changes the register.
#[derive(Clone, Debug)]
pub struct Stream {
    insts: Vec<Inst>,
    regs: [Option<Content>; 256],
    /// The first register and the number of registers of each value.
    gprs: HashMap<Cached, (u8, u8)>,
    first_gpr: u8,
    next_gpr: u8,
    /// Highest value of each sync register that the stream waited for.
    awaited: HashMap<u16, u16>,
}

impl Stream {
    /// A stream in a slot of a unit.
    pub fn new(slot: usize) -> Self {
        let first_gpr = FIRST_FREE_GPR + STREAM_GPRS * slot as u8;
        Self {
            insts: Vec::new(),
            regs: [None; 256],
            gprs: HashMap::new(),
            first_gpr,
            next_gpr: first_gpr,
            awaited: HashMap::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.insts.is_empty()
    }

    pub fn insts(&self) -> &[Inst] {
        &self.insts
    }

    pub fn set(&mut self, addr: u8, value: u32) {
        let content = Some(Content::Value(value));
        if self.regs[addr as usize] != content {
            self.regs[addr as usize] = content;
            self.insts.push(Inst::ldi(EuId::Dispatcher, addr, value));
        }
    }

    pub fn start(&mut self, value: u32) {
        self.insts
            .push(Inst::ldi(EuId::Dispatcher, ocm_dma::START, value));
    }

    pub fn wait_idle(&mut self) {
        self.insts.push(Inst::wait_idle(0));
    }

    /// Set a sync register to `value`.
    pub fn post(&mut self, reg: u16, value: u16) {
        self.insts
            .push(Inst::sync(0, 0, reg, 0, 0, 0, false, value));
    }

    /// Wait until a sync register is at least `value`. Sync registers only increase.
    pub fn wait_for(&mut self, reg: u16, value: u16) {
        if self.has_waited_for(reg, value) {
            return;
        }
        self.awaited.insert(reg, value);
        self.insts
            .push(Inst::sync(1, 0, reg, 0, 0, 0, false, value));
    }

    /// Set the shared sync register `register` of this core to `count`, then wait until the
    /// other cores do the same.
    pub fn exchange(&mut self, exchange: &Exchange) {
        let key = Cached::SharedSync(exchange.base);
        let base = self.load_cached(key, exchange.base * POINTER_BYTES, 1);
        if let Some(register) = exchange.clear {
            let clear = Inst::sync(0, SyncOp::SHARED_GROUP, register, base, 0, 0, false, 0);
            self.insts.push(clear);
        }
        let registers = std::iter::once(&exchange.register).chain(&exchange.other_registers);
        for (index, &register) in registers.enumerate() {
            let wait = u8::from(index > 0);
            let (group, count) = (SyncOp::SHARED_GROUP, exchange.count);
            self.insts
                .push(Inst::sync(wait, group, register, base, 0, 0, false, count));
        }
    }

    /// One transfer of a stream that can only use OCM.
    pub fn ocm_transfer(&mut self, view: &View) -> Result<(), String> {
        self.ocm_transfer_in_mode(view, REPLACE)
    }

    /// A read of 16-bit weights.
    pub fn ocm_wide_weights(&mut self, view: &View) -> Result<(), String> {
        let end = view.end();
        if !end.is_multiple_of(BEAT_BYTES) {
            return Err("the weights do not end at the end of a beat".into());
        }
        let low = |value: u32| value & ((1 << ORDER_BITS) - 1);
        let end = end / BEAT_BYTES;
        // The tensors can start before `OCM_START` if the programs are small.
        let distance = (OCM_START / BEAT_BYTES).wrapping_sub(end);
        self.set(ocm_dma::ORDER0, WIDE_ORDER[0] | (end >> ORDER_BITS));
        self.set(ocm_dma::ORDER1, WIDE_ORDER[1] | low(end));
        self.set(ocm_dma::ORDER2, low(distance >> ORDER_BITS));
        self.set(ocm_dma::ORDER3, low(distance));
        self.ocm_transfer_in_mode(view, WIDE_WEIGHTS)
    }

    /// Add partial sums to the partial sums in OCM.
    pub fn ocm_add(&mut self, view: &View) -> Result<(), String> {
        self.ocm_transfer_in_mode(view, ADD_PARTIAL_SUMS)
    }

    fn ocm_transfer_in_mode(&mut self, view: &View, mode: u32) -> Result<(), String> {
        self.set(ocm_dma::LINE_BYTES_M1, view.line_bytes - 1);
        self.move_gprs(0, ocm_dma::BASE, 1);
        self.set(ocm_dma::ADDRESS, view.address);
        self.loops(ocm_dma::STRIDE0, view)?;
        self.set(ocm_dma::WRITE_MODE, mode);
        self.run_transfer(0);
        Ok(())
    }

    /// One transfer of an SDMA system stream in OCM.
    pub fn system_ocm_transfer(&mut self, view: &View) -> Result<(), String> {
        self.set(system_dma::LINE_BYTES_M1, view.line_bytes - 1);
        self.move_gprs(0, system_dma::BASE_LO, 2);
        self.set(system_dma::ADDRESS, view.address);
        self.loops(system_dma::STRIDE0, view)?;
        self.set(system_dma::TARGET, TARGET_OCM);
        self.run_transfer(0);
        Ok(())
    }

    /// One transfer of an SDMA system stream in DRAM. `view.address` adds to the pointer.
    pub fn dram_transfer(&mut self, from: &DramAddress, view: &View) -> Result<(), String> {
        self.set(system_dma::LINE_BYTES_M1, view.line_bytes - 1);
        self.dram_address(from, view.address, system_dma::BASE_LO, system_dma::ADDRESS);
        self.loops(system_dma::STRIDE0, view)?;
        self.set(system_dma::TARGET, TARGET_DRAM);
        self.run_transfer(from.crc);
        Ok(())
    }

    /// Set the registers for a pointer and for the address that adds to it.
    fn dram_address(&mut self, from: &DramAddress, address: u32, base_reg: u8, address_reg: u8) {
        let pointer = self.load_cached(Cached::Pointer(from.pointer_at), from.pointer_at, 2);
        self.move_gprs(pointer, base_reg, 2);
        let offset = from
            .offset_at
            .map(|scalar| self.load_cached(Cached::Scalar(scalar), scalar, 1));
        if offset.is_none() && from.start.is_none() {
            self.set(address_reg, address);
            return;
        }
        // One entry for both, so that the start does not replace the sum.
        let (sum, _) = match from.start {
            Some(_) => self.gpr(Cached::SumAndStart, 2),
            None => self.gpr(Cached::Sum, 1),
        };
        self.insts.push(match offset {
            Some(offset) => Inst::add(AddType::SetGprAndImm, sum, offset, address as i32),
            None => Inst::add(AddType::SetImm, sum, 0, address as i32),
        });
        if let Some((_, start_at)) = from.start {
            let start = sum + 1;
            self.insts
                .push(Inst::ldm_eu(start, 0, 0, start_at / 4, false, 0));
            self.insts.push(Inst::add(AddType::AddGpr, sum, start, 0));
        }
        self.move_gprs(sum, address_reg, 1);
    }

    /// A transfer of an SDMA system stream in DRAM. The core of the unit supplies the addresses.
    pub fn selected_transfer(&mut self) {
        self.set(system_dma::TARGET, TARGET_DRAM);
        self.set(system_dma::CRC, 0);
        self.start(START_SELECTED);
        self.wait_idle();
    }

    /// The registers of an SDMA core that give the address of each selected row.
    pub fn selected_rows(&mut self, rows: &SelectedRows, reads: bool) {
        let from_dram = if reads { ROWS_FROM_DRAM } else { 0 };
        let last = rows.count() - 1;
        self.set(sdma_core::ROW_BYTES_M1, from_dram | (rows.row_bytes - 1));
        self.dram_address(
            &rows.base,
            rows.first,
            sdma_core::ROWS_BASE_LO,
            sdma_core::ROWS_ADDRESS,
        );
        self.set(sdma_core::LINE_STRIDE, 0);
        self.set(sdma_core::INDEX_STRIDE, rows.stride);
        self.set(sdma_core::LINES_M1, last);
        self.set(sdma_core::PADDING, 0);
        self.set(sdma_core::INDEX_MAX, rows.total - 1);
        self.set(sdma_core::INDEX_MIN, 0);
        self.set(sdma_core::LINE_MAX, last);
        self.set(sdma_core::LINE_MIN, 0);
    }

    /// Whether the stream waited for this value of a sync register.
    pub fn has_waited_for(&self, reg: u16, value: u16) -> bool {
        value == 0 || self.awaited.get(&reg).is_some_and(|&last| last >= value)
    }

    /// Record that a sync register has this value when the next instruction runs.
    pub fn knows(&mut self, reg: u16, value: u16) {
        let last = self.awaited.entry(reg).or_insert(value);
        *last = value.max(*last);
    }

    fn run_transfer(&mut self, crc: u32) {
        self.set(ocm_dma::CRC, crc);
        self.start(1);
        self.wait_idle();
    }

    fn loops(&mut self, first: u8, view: &View) -> Result<(), String> {
        if view.loops.len() > LOOPS as usize {
            return Err(format!(
                "a transfer has {} loops, not {LOOPS}",
                view.loops.len()
            ));
        }
        // The stride of a loop with one iteration has no effect.
        for (i, level) in (0..LOOPS).zip(&view.loops) {
            if level.count > 1 {
                self.set(first + i, level.stride);
            }
        }
        for i in 0..LOOPS {
            let count = view.loops.get(i as usize).map_or(1, |l| l.count);
            self.set(first + LOOPS + i, count - 1);
        }
        Ok(())
    }

    fn move_gprs(&mut self, gpr: u8, addr: u8, count: u8) {
        let regs = &mut self.regs[addr as usize..][..count as usize];
        let base = |i: usize| match gpr {
            0..FIRST_FREE_GPR => Some(Content::Base(gpr + i as u8)),
            _ => None,
        };
        let is_set = |(i, reg): (usize, &Option<Content>)| reg.is_some() && *reg == base(i);
        if regs.iter().enumerate().all(is_set) {
            return;
        }
        for (i, reg) in regs.iter_mut().enumerate() {
            *reg = base(i);
        }
        self.insts
            .push(Inst::mv(EuId::Dispatcher, gpr, addr, count - 1, u32::MAX));
    }

    /// Register for a value, and whether it is new. New values replace the oldest ones when all
    /// registers of the stream are in use.
    fn gpr(&mut self, key: Cached, count: u8) -> (u8, bool) {
        if let Some(&(gpr, _)) = self.gprs.get(&key) {
            return (gpr, false);
        }
        if self.next_gpr + count > self.first_gpr + STREAM_GPRS {
            self.next_gpr = self.first_gpr;
        }
        let gpr = self.next_gpr;
        self.next_gpr += count;
        self.gprs
            .retain(|_, &mut (first, len)| first + len <= gpr || first >= gpr + count);
        self.gprs.insert(key, (gpr, count));
        (gpr, true)
    }

    fn load_cached(&mut self, key: Cached, address: u32, words: u8) -> u8 {
        let (gpr, new) = self.gpr(key, words);
        if new {
            self.insts
                .push(Inst::ldm_eu(gpr, 0, words - 1, address / 4, false, 0));
        }
        gpr
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::Decoded;

    #[test]
    fn the_streams_of_a_unit_use_different_registers() {
        let mut owner = HashMap::new();
        for slot in 0..SLOTS {
            let mut stream = Stream::new(slot);
            for pointer_at in (0..64).map(|i| 8 * i) {
                let from = DramAddress {
                    pointer_at,
                    offset_at: Some(1024 + pointer_at),
                    start: None,
                    crc: 0,
                };
                let view = View {
                    address: 0,
                    line_bytes: 32,
                    loops: Vec::new(),
                };
                stream.dram_transfer(&from, &view).expect("a transfer");
            }
            for inst in stream.insts() {
                if let Decoded::Ldm {
                    gpr_start,
                    count_m1,
                    ..
                } = inst.decode().expect("an instruction")
                {
                    for gpr in gpr_start..=gpr_start + count_m1 {
                        assert!((FIRST_FREE_GPR..64).contains(&gpr));
                        assert_eq!(*owner.entry(gpr).or_insert(slot), slot);
                    }
                }
            }
        }
    }
}
