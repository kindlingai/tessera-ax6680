//! Builds the program of one C2C channel from copies, sums and signals.

use super::error::{Error, Result};
use super::kernel::View;
use crate::asm::{AddressHalf, Channel, ChipAddress, ElementType, Link, LinkStatement};
use crate::link::{LinkInst, LinkSync};
use crate::regs::link as reg;
use std::collections::BTreeMap;

/// The runtime puts the base of the shared sync registers in this pair of registers. Kernels
/// from the vendor use the same pair.
const SYNC_BASE: u8 = 72;
/// A register for values that the program does not use.
const UNUSED: u8 = SYNC_BASE + 2;
/// Registers for which no function is known. Kernels from the vendor write 0 to them.
const JOB_ZEROS: [u8; 2] = [0x02, 0x1e];
const ADD_ZERO: u8 = 0x10;

/// Registers of a program that runs commands: if the loop continues, an element that selects a
/// part, and the address of the table of a command. The addresses from the table are before them.
const CONTINUE: u8 = SYNC_BASE - 1;
const SELECT: u8 = SYNC_BASE - 2;
const TABLE: u8 = SYNC_BASE - 4;
/// The element of a command that is 0 to stop the loop.
const CONTINUE_WORD: u32 = 1;
/// Elements of an address.
const ADDRESS_WORDS: u32 = 2;

const PART_SOURCE: u32 = 1;
const PART_ADDEND: u32 = 2;
const PART_TARGET: u32 = 4;
const OP_COPY: u32 = 0;

/// The register for the size of a line has 24 bits.
const MOST_LINE_BYTES: u32 = 1 << 24;

/// Nested loops of lines that the engine has registers for.
const LOOPS: usize = 4;

/// Where a program finds the address of a buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Memory {
    /// The address is known when the chips are connected.
    Fixed(ChipAddress),
    /// The address is in this row of the table of the command.
    Row(u32),
}

/// Lines in the memory of a chip. Dimension 0 is the inner one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lines {
    at: Memory,
    offset: u32,
    line_bytes: u32,
    strides: [u32; LOOPS],
    counts: [u32; LOOPS],
}

impl Lines {
    pub fn new(at: Memory, view: &View) -> Result<Self> {
        if view.loops.len() > LOOPS {
            return Err(format!(
                "a transfer has {LOOPS} dimensions of lines, not {}",
                view.loops.len()
            )
            .into());
        }
        if view.line_bytes > MOST_LINE_BYTES {
            return Err(format!(
                "a line of a transfer has {MOST_LINE_BYTES} bytes or less, not {}",
                view.line_bytes
            )
            .into());
        }
        let mut lines = Self {
            at,
            offset: view.address,
            line_bytes: view.line_bytes,
            strides: [0; LOOPS],
            counts: [1; LOOPS],
        };
        for (index, one) in view.loops.iter().enumerate() {
            lines.strides[index] = one.stride;
            lines.counts[index] = one.count;
        }
        Ok(lines)
    }
}

/// First register of a stream of the engine. The registers of all streams have the same order.
#[derive(Clone, Copy)]
enum Stream {
    Source = reg::SOURCE_LINE_BYTES_M1 as isize,
    Addend = reg::ADDEND_LINE_BYTES_M1 as isize,
    Target = reg::TARGET_LINE_BYTES_M1 as isize,
}

/// A part of a program. A label has a number.
#[derive(PartialEq, Eq)]
enum Step {
    Inst(LinkInst),
    Label(usize),
    /// Go to a label that is after this step if the register is 0.
    BranchZ(u8, usize),
    /// Go to a label that is before this step.
    JumpBack(usize),
}

/// A program that runs one time for each command.
#[derive(PartialEq, Eq)]
struct Loop {
    /// The register pair with the address of the command.
    command: u8,
    start: usize,
    end: usize,
    /// Rows of the table that the open command uses. Row `n` is in the pair `n + 1` before `TABLE`.
    rows: Vec<u32>,
    most_rows: usize,
}

/// A program for a channel of `chip`.
#[derive(PartialEq, Eq)]
pub struct ChannelBuilder {
    chip: u8,
    /// Addresses in general registers. Address `n` is in registers `2n` and `2n + 1`.
    addresses: Vec<ChipAddress>,
    steps: Vec<Step>,
    labels: usize,
    commands: Option<Loop>,
}

impl ChannelBuilder {
    pub fn new(chip: u8) -> Self {
        Self {
            chip,
            addresses: Vec::new(),
            steps: Vec::new(),
            labels: 0,
            commands: None,
        }
    }

    fn push(&mut self, inst: LinkInst) {
        self.steps.push(Step::Inst(inst));
    }

    fn label(&mut self) -> usize {
        self.labels += 1;
        self.labels - 1
    }

    /// The pair of registers that holds the address of a buffer or of a signal.
    fn base(&mut self, memory: &Memory) -> Result<u8> {
        let pair = match memory {
            Memory::Fixed(address) => {
                let known = self.addresses.iter().position(|a| a == address);
                known.unwrap_or_else(|| {
                    self.addresses.push(address.clone());
                    self.addresses.len() - 1
                })
            }
            Memory::Row(row) => {
                let commands = self.commands.as_mut();
                let commands = commands.ok_or("only a command has a table of addresses")?;
                let known = commands.rows.iter().position(|r| r == row);
                let index = known.unwrap_or_else(|| {
                    commands.rows.push(*row);
                    commands.rows.len() - 1
                });
                commands.most_rows = commands.most_rows.max(commands.rows.len());
                (usize::from(TABLE) / 2).saturating_sub(index + 1)
            }
        };
        let available = match &self.commands {
            Some(commands) => (usize::from(TABLE) / 2).checked_sub(commands.most_rows),
            None => Some(usize::from(SYNC_BASE) / 2),
        };
        if available.is_none_or(|pairs| self.addresses.len() > pairs) {
            let text = "the channel has no more registers for addresses";
            return Err(Error::TooLarge(text.into()));
        }
        Ok(2 * pair as u8)
    }

    fn ldi(&mut self, addr: u8, value: u32) {
        self.push(LinkInst::Ldi { addr, value });
    }

    fn stream(&mut self, stream: Stream, lines: &Lines) -> Result<()> {
        let minus_one = |value: u32| value.checked_sub(1).ok_or("a C2C transfer has a size of 0");
        let gpr = self.base(&lines.at)?;
        let first = stream as u8;
        let at = |known: u8| first + known - reg::SOURCE_LINE_BYTES_M1;
        self.ldi(first, minus_one(lines.line_bytes)?);
        self.push(LinkInst::Mv {
            addr: at(reg::SOURCE_BASE_LO),
            gpr,
            count_m1: 1,
        });
        self.ldi(at(reg::SOURCE_ADDRESS), lines.offset);
        for (addr, &stride) in (at(reg::SOURCE_STRIDE0)..).zip(&lines.strides) {
            self.ldi(addr, stride);
        }
        for (addr, &count) in (at(reg::SOURCE_COUNT0_M1)..).zip(&lines.counts) {
            self.ldi(addr, minus_one(count)?);
        }
        self.ldi(at(reg::SOURCE_COUNT3_M1 + 1), 0);
        Ok(())
    }

    fn start(&mut self, op: u32, parts: u32) {
        self.ldi(reg::OP, op);
        for addr in JOB_ZEROS {
            self.ldi(addr, 0);
        }
        if parts & PART_ADDEND != 0 {
            self.ldi(ADD_ZERO, 0);
        }
        self.ldi(reg::START, parts);
        self.push(LinkInst::Wait { parts: parts as u8 });
    }

    /// Copy `source` to `target`. The data is in the target when this is complete.
    pub fn copy(&mut self, source: &Lines, target: &Lines) -> Result<()> {
        self.stream(Stream::Source, source)?;
        self.stream(Stream::Target, target)?;
        self.start(OP_COPY, PART_SOURCE | PART_TARGET);
        self.fence(&target.at)
    }

    /// Write the sum of `source` and `addend` to `target`.
    pub fn add(
        &mut self,
        element: ElementType,
        source: &Lines,
        addend: &Lines,
        target: &Lines,
    ) -> Result<()> {
        let op = match element {
            ElementType::FP32 => 1,
            ElementType::BF16 => 2,
            _ => return Err(format!("C2C cannot add {}", element.name()).into()),
        };
        self.stream(Stream::Source, source)?;
        self.stream(Stream::Addend, addend)?;
        self.stream(Stream::Target, target)?;
        self.start(op, PART_SOURCE | PART_ADDEND | PART_TARGET);
        self.fence(&target.at)
    }

    /// Wait for the writes to a memory. A read of a memory comes after the writes before it.
    pub fn fence(&mut self, memory: &Memory) -> Result<()> {
        let base = self.base(memory)?;
        self.push(LinkInst::Load {
            gpr: UNUSED,
            count_m1: 0,
            base,
            offset: 0,
        });
        Ok(())
    }

    /// Start a loop that runs one time for each command. The program waits for the shared
    /// register `start`, and then reads from `command` if the loop continues after this time.
    pub fn start_loop(&mut self, command: ChipAddress, start: u16) -> Result<()> {
        let first = self.label();
        let end = self.label();
        let command = self.base(&Memory::Fixed(command))?;
        self.commands = Some(Loop {
            command,
            start: first,
            end,
            rows: Vec::new(),
            most_rows: 0,
        });
        self.steps.push(Step::Label(first));
        self.wait_for_cores([start].into_iter());
        self.push(LinkInst::Load {
            gpr: CONTINUE,
            count_m1: 0,
            base: command,
            offset: CONTINUE_WORD,
        });
        Ok(())
    }

    /// End the loop. The program does not read the command after it sets the register `complete`.
    pub fn end_loop(&mut self, complete: u16) -> Result<()> {
        let commands = self.commands.as_ref().ok_or("the channel has no loop")?;
        let (start, end) = (commands.start, commands.end);
        self.shared(false, complete, 1);
        self.steps.extend([
            Step::BranchZ(CONTINUE, end),
            Step::JumpBack(start),
            Step::Label(end),
        ]);
        Ok(())
    }

    /// The position of the next step.
    pub fn position(&self) -> usize {
        self.steps.len()
    }

    /// Run the steps after `position` only if an element of the command is not 0.
    pub fn run_if(&mut self, position: usize, word: u32) -> Result<()> {
        if position == self.steps.len() {
            return Ok(());
        }
        let commands = self.commands.as_ref().ok_or("the channel has no loop")?;
        let load = Step::Inst(LinkInst::Load {
            gpr: SELECT,
            count_m1: 0,
            base: commands.command,
            offset: word,
        });
        let end = self.label();
        let test = [load, Step::BranchZ(SELECT, end)];
        self.steps.splice(position..position, test);
        self.steps.push(Step::Label(end));
        Ok(())
    }

    /// End a command that started at `position`. The address of its table is at the element
    /// `table` of the command.
    pub fn end_command(&mut self, position: usize, table: u32) -> Result<()> {
        let commands = self.commands.as_mut().ok_or("the channel has no loop")?;
        let load = |gpr, base, offset| {
            Step::Inst(LinkInst::Load {
                gpr,
                count_m1: ADDRESS_WORDS as u8 - 1,
                base,
                offset,
            })
        };
        let mut loads = Vec::new();
        for (index, row) in (1..).zip(std::mem::take(&mut commands.rows)) {
            if loads.is_empty() {
                loads.push(load(TABLE, commands.command, table));
            }
            loads.push(load(TABLE - 2 * index, TABLE, row * ADDRESS_WORDS));
        }
        self.steps.splice(position..position, loads);
        Ok(())
    }

    /// Set a signal of this chip or of another chip.
    pub fn post(&mut self, signal: &ChipAddress, value: u16) -> Result<()> {
        let sync = LinkSync {
            wait: false,
            remote: signal.chip != self.chip,
            reg: 0,
            base: self.base(&Memory::Fixed(signal.clone()))?,
            value,
        };
        self.push(LinkInst::Sync(sync));
        Ok(())
    }

    /// Wait until a signal of this chip has the value or more.
    pub fn wait(&mut self, signal: &ChipAddress, value: u16) -> Result<()> {
        if signal.chip != self.chip {
            return Err(format!("chip {} cannot wait for {signal:?}", self.chip).into());
        }
        let sync = LinkSync {
            wait: true,
            remote: false,
            reg: 0,
            base: self.base(&Memory::Fixed(signal.clone()))?,
            value,
        };
        self.push(LinkInst::Sync(sync));
        Ok(())
    }

    /// Wait for a shared register, or set it.
    fn shared(&mut self, wait: bool, reg: u16, value: u16) {
        self.push(LinkInst::Sync(LinkSync {
            wait,
            remote: false,
            reg,
            base: SYNC_BASE,
            value,
        }));
    }

    /// Wait for all cores to set their shared registers to 1, and set them to 0 for the next use.
    pub fn wait_for_cores(&mut self, registers: impl Iterator<Item = u16>) {
        for register in registers {
            self.shared(true, register, 1);
            self.shared(false, register, 0);
        }
    }

    /// Let the cores continue.
    pub fn start_cores(&mut self, registers: impl Iterator<Item = u16>) {
        for register in registers {
            self.shared(false, register, 1);
        }
    }

    pub fn finish(self, id: u8) -> Channel {
        let steps = place_labels(self.steps);
        let mut insts = Vec::new();
        for (index, address) in self.addresses.into_iter().enumerate() {
            for high in [false, true] {
                insts.push(LinkStatement {
                    inst: LinkInst::Set {
                        gpr: 2 * index as u8 + u8::from(high),
                        value: 0,
                    },
                    address: Some(AddressHalf {
                        of: address.clone(),
                        high,
                    }),
                });
            }
        }
        insts.extend(steps.into_iter().map(LinkStatement::from));
        insts.push(LinkInst::Interrupt.into());
        insts.push(LinkInst::Exit.into());
        Channel { id, insts }
    }
}

/// Replace labels with distances. The unit reads instructions in pairs, so a label is at the start
/// of a pair, and a distance is a number of pairs. The code before the steps has full pairs.
fn place_labels(steps: Vec<Step>) -> Vec<LinkInst> {
    const PAIR: usize = 2;
    let mut placed = Vec::new();
    let mut labels = BTreeMap::new();
    for step in steps {
        if let Step::Label(label) = step {
            if placed.len() % PAIR != 0 {
                placed.push(Step::Inst(LinkInst::Nop));
            }
            labels.insert(label, placed.len() / PAIR);
        } else {
            placed.push(step);
        }
    }
    let mut insts = Vec::new();
    for (at, step) in placed.into_iter().enumerate() {
        let from = at / PAIR;
        let distance = |label| labels[&label].abs_diff(from) as u32;
        insts.push(match step {
            Step::Inst(inst) => inst,
            Step::BranchZ(gpr, label) => LinkInst::BranchZ {
                gpr,
                distance: distance(label),
            },
            Step::JumpBack(label) => LinkInst::Jump {
                forward: false,
                distance: distance(label),
            },
            Step::Label(_) => unreachable!("a label has no instruction"),
        });
    }
    insts
}

/// The programs of all channels of a kernel.
pub fn link(channels: BTreeMap<u8, ChannelBuilder>) -> Link {
    let mut finished = Vec::new();
    for (id, builder) in channels {
        finished.push(builder.finish(id));
    }
    Link {
        sync_base: SYNC_BASE,
        channels: finished,
    }
}
