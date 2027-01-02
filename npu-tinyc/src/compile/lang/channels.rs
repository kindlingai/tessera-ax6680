//! Statements that move data between chips. A C2C channel runs them in order.

use super::parse::{Expr, Job as Call, Stmt};
use super::resident::Commands;
use super::run::Machine;
use super::value::{same_sizes, Place, Slice, Value};
use crate::asm::ChipAddress;
use crate::compile::channel::{ChannelBuilder, Lines, Memory};
use crate::compile::error::Result;
use crate::compile::fused::exchange_registers;
use crate::compile::kernel::Handshake;
use crate::link::CHANNELS;
use std::collections::{BTreeMap, BTreeSet};

/// The channels of a kernel.
#[derive(Default)]
pub(super) struct Channels {
    /// The number of this chip.
    pub chip: Option<u8>,
    /// The channel that has an open block.
    open: Option<u8>,
    pub programs: BTreeMap<u8, ChannelBuilder>,
    /// Channels with a block after this number of segments.
    current: (usize, BTreeSet<u8>),
    /// The elements of the command, in a kernel with a resident block.
    command: Option<Slice>,
}

/// The next step of each program, in the order of the channels.
pub(super) type Positions = Vec<usize>;

impl Channels {
    fn chip(&self) -> Result<u8> {
        self.chip
            .ok_or_else(|| "a kernel with channels needs the number of its chip: chip 0".into())
    }

    fn builder(&mut self) -> Result<&mut ChannelBuilder> {
        let text = "this statement must be in a channel";
        let program = self.open.and_then(|id| self.programs.get_mut(&id));
        program.ok_or_else(|| text.into())
    }

    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    /// Whether the programs run one time for each command.
    pub fn is_loop(&self) -> bool {
        self.command.is_some()
    }

    /// All commands of a kernel are for one chip.
    pub fn agree(&mut self, chip: Option<u8>) -> Result<()> {
        match (self.chip, chip) {
            (Some(first), Some(other)) if first != other => {
                Err(format!("chip {other}, but another command has chip {first}").into())
            }
            (first, other) => {
                self.chip = first.or(other);
                Ok(())
            }
        }
    }

    pub fn positions(&self) -> Positions {
        self.programs
            .values()
            .map(ChannelBuilder::position)
            .collect()
    }

    /// Run the steps after `positions` only if `word`, an element of the command, is not 0.
    pub fn run_if(&mut self, positions: &Positions, word: &Slice) -> Result<()> {
        if self.positions() == *positions {
            return Ok(());
        }
        let command = self.command.as_ref();
        let command = command.filter(|c| c.place == word.place && c.start_bits <= word.start_bits);
        let command = command.ok_or("a channel can test only an element of a command")?;
        let word = (word.start_bits - command.start_bits) / u64::from(u32::BITS);
        for (program, &position) in self.programs.values_mut().zip(positions) {
            program.run_if(position, word as u32)?;
        }
        Ok(())
    }

    pub fn end_command(&mut self, positions: &Positions, table: u32) -> Result<()> {
        for (program, &position) in self.programs.values_mut().zip(positions) {
            program.end_command(position, table)?;
        }
        Ok(())
    }
}

/// The shared register of a core for the start of a channel, or for its end. The first registers
/// are for the exchanges between cores.
fn register(cores: u32, channel: u8, end: bool, core: u32) -> u16 {
    let position = 2 * u32::from(channel) + u32::from(end);
    (exchange_registers(cores) + position * cores + core) as u16
}

/// The shared register with which core 0 starts a channel for a command, or waits until the
/// channel does not read the command. They are after the registers of all cores.
fn loop_register(cores: u32, channels: u8, channel: u8, end: bool) -> u16 {
    register(cores, channels, false, 0) + 2 * u16::from(channel) + u16::from(end)
}

/// Shared registers of a kernel that uses the channels before `channels`.
pub(super) fn shared_registers(cores: u32, channels: u8, resident: bool) -> u32 {
    let end = match resident {
        true => loop_register(cores, channels, channels, false),
        false => register(cores, channels, false, 0),
    };
    end.into()
}

fn chip_number(value: &Value) -> Result<u8> {
    let number = value.int()?;
    Ok(u8::try_from(number).map_err(|_| format!("{number} is not the number of a chip"))?)
}

impl Machine<'_> {
    /// Set the number of the chip that this kernel is for.
    pub fn chip(&mut self, number: &Expr) -> Result<()> {
        let number = chip_number(&self.eval(number)?)?;
        match self.channels.chip.replace(number) {
            Some(_) => Err("the kernel has the number of its chip already".into()),
            None => Ok(()),
        }
    }

    pub fn signal(&mut self, name: &str, count: Option<&Expr>) -> Result<()> {
        let value = match count {
            Some(count) => Value::Signals(name.into(), self.eval(count)?.size()?),
            None => Value::Signal(ChipAddress {
                name: name.into(),
                chip: self.channels.chip()?,
            }),
        };
        self.define(name, value, 0)
    }

    /// One signal of an array.
    pub fn signal_at(&self, name: &str, count: u32, index: u32) -> Result<Value> {
        if index >= count {
            return Err(format!("no signal {index} in an array of {count}").into());
        }
        Ok(Value::Signal(ChipAddress {
            name: format!("{name}{index}"),
            chip: self.channels.chip()?,
        }))
    }

    /// The same data or signal of another chip.
    pub fn on_chip(&mut self, value: Value, chip: &Expr) -> Result<Value> {
        let chip = chip_number(&self.eval(chip)?)?;
        match value {
            Value::Signal(signal) => Ok(Value::Signal(ChipAddress { chip, ..signal })),
            Value::Tensor(slice) => {
                let argument = match (slice.place, &self.bound) {
                    (Place::Dram(argument), _) => Some(argument),
                    (place, Some(bound)) => bound.row(place),
                    _ => None,
                };
                let argument =
                    argument.ok_or("only an input or an output can be on another chip")?;
                let remote = ChipAddress {
                    name: self.argument_name(argument).into(),
                    chip,
                };
                if !self.header.remote.contains(&remote) {
                    self.header.remote.push(remote);
                }
                let place = Place::OnChip(argument, chip);
                Ok(Value::Tensor(Slice { place, ..slice }))
            }
            other => Err(format!("{} cannot be on another chip", other.kind()).into()),
        }
    }

    pub fn channel(&mut self, id: &Expr, body: &[Stmt]) -> Result<()> {
        let id = self.eval(id)?.size()?;
        if id as usize >= CHANNELS {
            return Err(format!("C2C has {CHANNELS} channels, not channel {id}").into());
        }
        if self.whens > 0 || self.kernel.repeat().is_some() {
            return Err("a channel must not be in a when or after a repeat".into());
        }
        let id = id as u8;
        self.header.channels = self.header.channels.max(id + 1);
        let (core, cores) = (self.core, self.cores());
        // The header needs only the data of other chips that the block uses.
        if self.module.is_some() {
            let segments = self.kernel.segments().len();
            let current = &mut self.channels.current;
            if current.0 != segments {
                *current = (segments, BTreeSet::new());
            }
            if !current.1.insert(id) {
                return Err(format!("channel {id} has a block here already").into());
            }
            self.kernel.run_channel(Handshake {
                start: Some(register(cores, id, false, core)),
                complete: Some(register(cores, id, true, core)),
            });
        }
        let chip = self.channels.chip()?;
        let programs = &mut self.channels.programs;
        let program = programs
            .entry(id)
            .or_insert_with(|| ChannelBuilder::new(chip));
        program.wait_for_cores((0..cores).map(|core| register(cores, id, false, core)));
        self.channels.open = Some(id);
        self.inner_block(body)?;
        let program = self.channels.builder()?;
        program.start_cores((0..cores).map(|core| register(cores, id, true, core)));
        self.channels.open = None;
        Ok(())
    }

    /// Start the program of each channel. It runs one time for each command.
    pub fn start_loops(&mut self, commands: &Commands) -> Result<()> {
        if commands.channels == 0 {
            return Ok(());
        }
        let command = self.find("words").cloned().ok_or("no command is loaded")?;
        self.channels.command = Some(command.tensor()?);
        self.channels.chip = commands.chip;
        let chip = self.channels.chip()?;
        for id in 0..commands.channels {
            let start = loop_register(self.cores(), commands.channels, id, false);
            let shared = ChipAddress {
                name: "shared".into(),
                chip,
            };
            let mut program = ChannelBuilder::new(chip);
            program.start_loop(shared, start)?;
            self.channels.programs.insert(id, program);
            self.run_loop(Some(start), None);
        }
        Ok(())
    }

    pub fn end_loops(&mut self, commands: &Commands) -> Result<()> {
        for id in 0..commands.channels {
            let complete = loop_register(self.cores(), commands.channels, id, true);
            let program = self.channels.programs.get_mut(&id);
            program
                .ok_or("the channel has no program")?
                .end_loop(complete)?;
            self.run_loop(None, Some(complete));
        }
        Ok(())
    }

    /// Core 0 writes the command that the channels read.
    fn run_loop(&mut self, start: Option<u16>, complete: Option<u16>) {
        if self.core == 0 {
            self.kernel.run_channel(Handshake { start, complete });
        }
    }

    /// Set a signal, or wait until a signal of this chip has the value or more.
    pub fn sync(&mut self, signal: &Expr, value: &Expr, waits: bool) -> Result<()> {
        let signal = self.eval(signal)?.signal()?;
        let value = self.eval(value)?.int()?;
        let value = u16::try_from(value).map_err(|_| format!("a signal cannot hold {value}"))?;
        let builder = self.channels.builder()?;
        match waits {
            true => builder.wait(&signal, value),
            false => builder.post(&signal, value),
        }
    }

    pub fn fence(&mut self, memory: &Expr) -> Result<()> {
        let memory = self.eval(memory)?.tensor()?;
        let at = self.memory(&memory)?;
        self.channels.builder()?.fence(&at)
    }

    fn memory(&self, slice: &Slice) -> Result<Memory> {
        let of = |argument, chip| ChipAddress {
            name: self.argument_name(argument).into(),
            chip,
        };
        let row = match (slice.place, &self.bound) {
            (Place::Dram(argument), _) => {
                return Ok(Memory::Fixed(of(argument, self.channels.chip()?)));
            }
            (Place::OnChip(argument, chip), None) => return Ok(Memory::Fixed(of(argument, chip))),
            (Place::OnChip(argument, chip), Some(bound)) => bound.remote_row(&of(argument, chip)),
            (place, Some(bound)) => bound.row(place),
            _ => None,
        };
        let row = row.ok_or("a channel can use only inputs and outputs")?;
        Ok(Memory::Row(row as u32))
    }

    /// Add a transfer. The last dimension of a tensor is one line of the transfer.
    pub fn link_job(&mut self, call: &Call, target: &Slice) -> Result<()> {
        if call.unit.is_some() {
            return Err("the job of a channel cannot select a unit".into());
        }
        let mut lines = Vec::new();
        for operand in &call.operands {
            let slice = self.eval(operand)?.tensor()?;
            same_sizes(&slice, target)?;
            lines.push(self.lines(&slice)?);
        }
        let to = self.lines(target)?;
        let builder = self.channels.builder()?;
        match (call.op.as_str(), lines.as_slice()) {
            ("link.copy", [from]) => builder.copy(from, &to),
            ("link.add", [first, second]) => match target.element.whole() {
                Some(element) => builder.add(element, first, second, &to),
                None => Err(format!("link.add cannot use {}", target.element.name()).into()),
            },
            (op, _) => {
                Err(format!("a channel has no job {op} with {} operands", lines.len()).into())
            }
        }
    }

    fn lines(&self, slice: &Slice) -> Result<Lines> {
        Lines::new(self.memory(slice)?, &slice.rows()?)
    }
}
