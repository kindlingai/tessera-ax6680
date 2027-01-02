//! Resident blocks. The kernel stays on the device, and the host selects which commands of the
//! block run. Each command is a kernel of its own, with addresses from a table.

use super::jobs::S32;
use super::parse::{Domain, Expr, ExprKind, Item, Stmt};
use super::run::{Header, Machine};
use super::value::{Dim, Place, Slice, Value};
use crate::asm::{Argument, ChipAddress};
use crate::compile::ahead::{AheadLimits, BlockPart, CommandSegments};
use crate::compile::error::Result;
use crate::compile::kernel::{OCM_END, POINTER_BYTES, PROGRAM_BYTES};
use std::collections::HashMap;
use std::ops::RangeInclusive;

/// Statements that the compiler adds to a resident block.
pub(super) const START: &str = "resident_start.mxk";
pub(super) const COMMAND: &str = "resident_command.mxk";
pub(super) const END: &str = "resident_end.mxk";
const TAKE: &str = "resident_take.mxk";
const GIVE: &str = "resident_give.mxk";
const PEEK: &str = "resident_peek.mxk";
const EMPTY: &str = "resident_empty.mxk";
pub(super) const FILES: [(&str, &str); 7] = [
    (START, include_str!("resident_start.mxk")),
    (COMMAND, include_str!("resident_command.mxk")),
    (END, include_str!("resident_end.mxk")),
    (TAKE, include_str!("resident_take.mxk")),
    (GIVE, include_str!("resident_give.mxk")),
    (PEEK, include_str!("resident_peek.mxk")),
    (EMPTY, include_str!("resident_empty.mxk")),
];

/// Elements for the start, the flag to continue, and the number from the host.
const FIRST_WORDS: u32 = 3;
/// Elements in one beat, and table rows in one beat.
const WORD_BEAT: u32 = 8;
const ROW_BEAT: u32 = 4;

/// Elements of a command that the host sets to a value that is not 0, to turn on a part.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Flag {
    pub name: String,
    /// The first element, and the number of elements.
    pub word: u32,
    pub count: u32,
}

/// One kernel or one stop that the host can select. A stop has no tensors, and `rows` is 0. The
/// kernel gives the command back there and waits for the next one, which starts after the stop.
#[derive(Clone, Debug)]
pub struct Command {
    pub name: String,
    /// The host sets all these elements to 1 to run the command.
    pub select: Vec<u32>,
    /// The first of two elements with the address of the table, low half first. An address is the
    /// physical address divided by 32. A row of the table is the address of one tensor, in the
    /// same form. The rows are the inputs, the outputs, and then the data of other chips. The
    /// addresses of other chips are those that C2C uses.
    pub table: u32,
    /// Rows of the table. Rows after the last tensor can have any value.
    pub rows: u32,
    pub inputs: Vec<Argument>,
    pub outputs: Vec<Argument>,
    /// Inputs and outputs of other chips.
    pub remote: Vec<ChipAddress>,
    pub flags: Vec<Flag>,
    /// Cores that run the command, from core 0. The other cores wait for them.
    pub cores: u32,
}

/// The commands of a kernel, in the order in which they run. The host writes the tensor `command`:
/// element 0 is the start and is the last one to write, element 1 is 0 to stop the kernel after
/// this command, and element 2 is a number for the host. Each core writes all elements to its row
/// of `done` when the command is complete.
#[derive(Clone, Debug)]
pub struct Commands {
    /// Elements in a command.
    pub words: u32,
    pub commands: Vec<Command>,
    /// The number of this chip, if a command has it.
    pub chip: Option<u8>,
    /// C2C channels that the commands use, from channel 0.
    pub channels: u8,
    /// The first of two elements with the address of the next command, in the form of a table
    /// address. The kernel copies that command to `command` when this one is complete. A next
    /// command with only zeros makes the kernel wait for the host. Only with `command_chain=1`.
    pub next: Option<u32>,
}

/// A command before the compiler knows its kernel.
#[derive(Clone, Debug)]
pub(super) struct Selected {
    name: String,
    /// A stop has no file.
    file: Option<String>,
    definitions: HashMap<String, Value>,
    fixed: Vec<String>,
}

/// Where a kernel finds its tensors and flags, when a command runs it.
pub(super) struct Bound {
    pub table: Slice,
    flags: Slice,
    /// Inputs and outputs of the command. The rows for other chips are after them.
    arguments: usize,
    remote: Vec<ChipAddress>,
}

impl Bound {
    /// The place of a tensor. Its address is in this row of the table.
    pub fn pointer(&self, row: u64) -> Result<Place> {
        let mut address = self.table.clone();
        address.start_bits += row * address.dims[0].stride_bits;
        address.dims.remove(0);
        Ok(address.pointer()?)
    }

    /// The row of a tensor of the command.
    pub fn row(&self, place: Place) -> Option<usize> {
        (0..self.arguments).find(|&row| self.pointer(row as u64) == Ok(place))
    }

    /// The row for data of another chip.
    pub fn remote_row(&self, of: &ChipAddress) -> Option<usize> {
        let index = self.remote.iter().position(|r| r == of)?;
        Some(self.arguments + index)
    }
}

impl Commands {
    /// Gives the elements to the commands. The kernel tests one element for each group, and the
    /// elements of the commands only in the groups that the host selects.
    fn new(headers: Vec<(String, Header)>, group: u32, chain: bool, chip: Option<u8>) -> Self {
        let count = headers.len() as u32;
        let groups = match count.div_ceil(group) {
            1 => 0,
            groups => groups,
        };
        let first = FIRST_WORDS + groups;
        // An address starts at an even element.
        let free = (first + count).next_multiple_of(2);
        let next = chain.then_some(free);
        let tables = free + 2 * u32::from(chain);
        let mut words = tables + 2 * count;
        let mut commands = Vec::new();
        let mut channels = 0;
        for (at, (name, header)) in (0..).zip(headers) {
            let mut select = vec![first + at];
            if groups > 0 {
                select.insert(0, FIRST_WORDS + at / group);
            }
            let mut flags = Vec::new();
            for (name, count) in header.flags {
                flags.push(Flag {
                    name,
                    word: words,
                    count,
                });
                words += count;
            }
            let rows = header.inputs.len() + header.outputs.len() + header.remote.len();
            channels = channels.max(header.channels);
            commands.push(Command {
                name,
                select,
                table: tables + 2 * at,
                rows: (rows as u32).next_multiple_of(ROW_BEAT),
                inputs: header.inputs,
                outputs: header.outputs,
                remote: header.remote,
                flags,
                cores: header.cores.unwrap_or(1),
            });
        }
        Self {
            words: words.next_multiple_of(WORD_BEAT),
            commands,
            chip,
            channels,
            next,
        }
    }
}

/// The smallest number with a square of `value` or more.
fn root_ceil(value: u32) -> u32 {
    let root = value.isqrt();
    root + u32::from(root * root < value)
}

impl Machine<'_> {
    /// Add a command to the block. Without a file, it is a stop.
    pub fn select(
        &mut self,
        name: &str,
        file: Option<&str>,
        values: &[(String, Expr)],
        fixed: &[String],
    ) -> Result<()> {
        let mut definitions = HashMap::new();
        for (parameter, value) in values {
            let value = self.eval(value)?;
            if !matches!(value, Value::Int(_) | Value::Float(_)) {
                return Err(format!("{parameter} must be a number").into());
            }
            if definitions.insert(parameter.clone(), value).is_some() {
                return Err(format!("{parameter} is defined more than once").into());
            }
        }
        let selected = self.selected.as_mut();
        let selected = selected.ok_or(match file {
            Some(_) => "run must be in a resident block",
            None => "stop must be in a resident block",
        })?;
        if file.is_none() && self.whens > 0 {
            return Err("a stop must not be in a when".into());
        }
        if selected.iter().any(|s| s.name == name) {
            return Err(format!("the name {name} is in use").into());
        }
        selected.push(Selected {
            name: name.into(),
            file: file.map(Into::into),
            definitions,
            fixed: fixed.to_vec(),
        });
        Ok(())
    }

    /// Elements of the command that turn on parts of this kernel.
    pub fn flag(&mut self, name: &str, count: u32) -> Result<()> {
        let first: u32 = self.header.flags.iter().map(|(_, count)| count).sum();
        self.header.flags.push((name.into(), count));
        if count == 0 {
            return Err("a flag needs one element or more".into());
        }
        if self.module.is_none() {
            return Ok(());
        }
        let bound = self.bound.as_ref();
        let bound = bound.ok_or("only a kernel in a resident block can have flags")?;
        let mut flags = bound.flags.clone();
        flags.start_bits += u64::from(first) * flags.dims[0].stride_bits;
        flags.dims[0].count = count;
        self.define(name, Value::Tensor(flags), 0)
    }

    /// Run the kernel of a command with its own names and parameters.
    fn run_selected(
        &mut self,
        selected: &Selected,
        file: &str,
        bound: Option<Bound>,
    ) -> Result<Header> {
        let cores = self.cores();
        let constants = std::mem::take(&mut self.header.constants);
        let header = Header {
            constants,
            fixed_names: selected.fixed.clone(),
            ..Header::default()
        };
        let outer_header = std::mem::replace(&mut self.header, header);
        let outer_definitions =
            std::mem::replace(&mut self.definitions, selected.definitions.clone());
        let outer_scopes = std::mem::replace(&mut self.scopes, vec![HashMap::new()]);
        let outer_groups = std::mem::take(&mut self.groups);
        self.bound = bound;
        let outer_whens = std::mem::take(&mut self.whens);
        let outer_chip = self.channels.chip.take();

        let files = self.files;
        let result = self
            .block(&files[file])
            .and_then(|()| self.check_definitions())
            .and_then(|()| match self.cores() {
                own if own == cores => Ok(()),
                1 if self.channels.chip.is_none() => Ok(()),
                own => Err(format!("cores = {own}, but the block has {cores}").into()),
            });

        self.bound = None;
        self.whens = outer_whens;
        let chip = std::mem::replace(&mut self.channels.chip, outer_chip);
        self.groups = outer_groups;
        self.scopes = outer_scopes;
        self.definitions = outer_definitions;
        let mut header = std::mem::replace(&mut self.header, outer_header);
        self.header.constants = std::mem::take(&mut header.constants);
        let is_input = |name: &&String| header.inputs.iter().any(|i| i.name == **name);
        let other = selected.fixed.iter().find(|name| !is_input(name));
        result
            .and_then(|()| match other {
                Some(name) => Err(format!("no input has the name {name}").into()),
                None => Ok(()),
            })
            .and_then(|()| self.channels.agree(chip))
            .map_err(|e| e.map(|e| format!("command {}: {e}", selected.name)))?;
        Ok(header)
    }

    fn fixed_block(&mut self, file: &str) -> Result<()> {
        let files = self.files;
        self.block(&files[file])
            .map_err(|e| e.map(|e| format!("{file}: {e}")))
    }

    pub fn resident(&mut self, body: &[Stmt]) -> Result<()> {
        if self.selected.is_some() || self.bound.is_some() {
            return Err("a resident block cannot be in another one".into());
        }
        self.selected = Some(Vec::new());
        self.inner_block(body)?;
        let selected = self.selected.take().ok_or("no resident block is open")?;
        if selected.is_empty() {
            return Err("a resident block needs one kernel or more".into());
        }
        // The kernel waits for the host at the start of each pass.
        let ends = [selected.first(), selected.last()];
        if ends.iter().flatten().any(|one| one.file.is_none()) {
            return Err("a stop must be between two commands".into());
        }
        let own = &self.header;
        if !own.inputs.is_empty() || !own.outputs.is_empty() || !self.kernel.segments().is_empty() {
            return Err(
                "a kernel with a resident block has no tensors and segments of its own".into(),
            );
        }
        let count = selected.len() as u32;
        let group = self.block_param("command_group", root_ceil(count), 1..=count)?;
        let chain = self.block_param("command_chain", 0, 0..=1)? > 0;
        let merge = self.block_param("command_merge", 1, 0..=1)? > 0;
        let early = u32::from(!self.kernel.late_copy());
        let early = self.block_param("early_copy", early, 0..=1)? > 0;
        self.kernel.set_late_copy(!early);
        let near = self.bytes_of_commands("command_ahead", count)?;
        let has_near = near.iter().any(|&bytes| bytes > 0);
        if has_near && !(merge && early) {
            return Err("command_ahead needs command_merge = 1 and early_copy = 1".into());
        }
        let most_stop = self.block_param("stop_ahead", 0, 0..=OCM_END)?;
        if most_stop > 0 && !(chain && merge && early) {
            let needs = "command_chain = 1, command_merge = 1 and early_copy = 1";
            return Err(format!("stop_ahead needs {needs}").into());
        }
        let far = self.bytes_of_commands("command_far", count)?;
        if !has_near && far.iter().any(|&bytes| bytes > 0) {
            return Err("command_far needs command_ahead".into());
        }
        let commands = match self.commands {
            Some(commands) => commands.clone(),
            None => {
                let mut headers = Vec::new();
                for one in &selected {
                    let Some(file) = &one.file else {
                        let cores = Some(self.cores());
                        let stop = Header {
                            cores,
                            ..Header::default()
                        };
                        headers.push((one.name.clone(), stop));
                        continue;
                    };
                    let header = self.run_selected(one, file, None)?;
                    let bytes = header.program_bytes.unwrap_or(PROGRAM_BYTES);
                    self.header.program_bytes = self.header.program_bytes.max(Some(bytes));
                    headers.push((one.name.clone(), header));
                }
                Commands::new(headers, group, chain, self.channels.chip)
            }
        };
        self.define("command_words", Value::Int(commands.words.into()), 0)?;
        // Element 0 is the start, so it is never the address of the next command.
        let next = commands.next.unwrap_or(0);
        self.define("command_next", Value::Int(next.into()), 0)?;
        self.fixed_block(START)?;
        self.header.channels = commands.channels;
        if commands.channels > 0 && selected.iter().any(|one| one.file.is_none()) {
            return Err("a resident block with channels cannot have a stop".into());
        }
        if self.module.is_some() {
            let words = self.allocate(S32, &[commands.words], true)?;
            self.define("words", Value::Tensor(words), 0)?;
            self.fixed_block(TAKE)?;
            self.start_loops(&commands)?;
            // With loads of the next command, its table must not use the OCM of this one.
            let is_stop = |at: usize| selected[at].file.is_none();
            let mut tables = Vec::new();
            for (at, command) in commands.commands.iter().enumerate() {
                let after_stop = (at.saturating_sub(2)..at).any(is_stop);
                let has_loads = has_near || (most_stop > 0 && after_stop);
                tables.push(match has_loads && !is_stop(at) {
                    true => Some(self.allocate(S32, &[command.rows, 2], true)?),
                    false => None,
                });
            }
            let (mut ran, mut count) = (Vec::new(), 0);
            let all: Vec<_> = selected.iter().zip(&commands.commands).collect();
            for some in all.chunks(group as usize) {
                let (_, first) = some[0];
                let mut run = |machine: &mut Self| {
                    for (one, command) in some {
                        let at = ran.len();
                        let Some(file) = &one.file else {
                            ran.push(machine.stop(command, most_stop > 0)?);
                            continue;
                        };
                        // The tensors of two commands start at different ends of OCM.
                        let table = tables[at].as_ref();
                        let has_loads = table.is_some();
                        machine.kernel.divide_small(has_loads);
                        machine.kernel.set_reversed(has_loads && count % 2 == 1);
                        count += 1;
                        let ran_command =
                            machine.run_command(at, (one, file), command, merge, table)?;
                        ran.push(BlockPart::Command(ran_command));
                        machine.kernel.set_reversed(false);
                        machine.kernel.divide_small(false);
                    }
                    Ok(())
                };
                match first.select[..] {
                    [group, _] => self.when_word(group, run)?,
                    _ => run(self)?,
                }
            }
            let limits = AheadLimits {
                near,
                far,
                stop: most_stop,
            };
            self.kernel.load_ahead(&ran, &limits);
            self.end_loops(&commands)?;
            self.fixed_block(GIVE)?;
        }
        self.header.commands = Some(commands);
        self.fixed_block(END)
    }

    fn command_word(&mut self, word: u32) -> Result<Slice> {
        let words = self.find("words").cloned().ok_or("no command is loaded")?;
        let at = |value: u32| Expr {
            kind: ExprKind::Int(value.into()),
        };
        Ok(self.index(words, &[Item::At(at(word))])?.tensor()?)
    }

    fn when_word(&mut self, word: u32, run: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        self.when(|machine| machine.command_word(word), run)
    }

    /// Give the command back and wait for the next one, if the command selects this stop.
    /// With `loads`, a segment before the wait can load data for the commands after the stop.
    fn stop(&mut self, command: &Command, loads: bool) -> Result<BlockPart> {
        let word = command.select.last().ok_or("a stop has no element")?;
        let first = self.kernel.segments().len();
        let mut host = first;
        self.when_word(*word, |machine| {
            machine.fixed_block(GIVE)?;
            if loads {
                machine.fixed_block(PEEK)?;
                host = machine.kernel.segments().len();
                machine.fixed_block(EMPTY)?;
            }
            machine.fixed_block(TAKE)?;
            if loads {
                // The tests for the loads need the command that TAKE got.
                machine.fixed_block(EMPTY)?;
            }
            Ok(())
        })?;
        Ok(BlockPart::Stop {
            segments: first..self.kernel.segments().len(),
            host,
        })
    }

    fn run_command(
        &mut self,
        position: usize,
        (selected, file): (&Selected, &str),
        command: &Command,
        merge: bool,
        table: Option<&Slice>,
    ) -> Result<CommandSegments> {
        let word = command.select.last().ok_or("a command has no element")?;
        let first = self.kernel.segments().len();
        let mut words = Vec::new();
        for &word in &command.select {
            words.push(self.command_word(word)?.address()?);
        }
        let mut loaded = None;
        let mut fixed = Vec::new();
        self.when_word(*word, |machine| {
            let scope = machine.innermost();
            let table = match table {
                Some(table) => table.clone(),
                None => machine.allocate(S32, &[command.rows, 2], true)?,
            };
            loaded = Some(table.ocm()?);
            machine.define("command_table", Value::Tensor(table.clone()), scope)?;
            for (name, value) in [
                ("command_rows", command.rows),
                ("command_address", command.table),
                ("command_cores", command.cores),
            ] {
                machine.define(name, Value::Int(value.into()), scope)?;
            }
            machine.fixed_block(COMMAND)?;
            let positions = machine.channels.positions();
            if machine.core >= command.cores {
                return machine.channels.end_command(&positions, command.table);
            }
            let mut flags = machine.command_word(0)?;
            // The flags are next to each other from the first one.
            flags.dims = vec![Dim {
                count: 1,
                stride_bits: u32::BITS.into(),
            }];
            if let Some(first) = command.flags.first() {
                flags.start_bits += u64::from(first.word * u32::BITS);
            }
            let bound = Bound {
                table,
                flags,
                arguments: command.inputs.len() + command.outputs.len(),
                remote: command.remote.clone(),
            };
            machine.continues = merge;
            let pointer_at = bound.table.address()?;
            let header = machine.run_selected(selected, file, Some(bound))?;
            machine.continues = false;
            let rows = header.fixed.iter().map(|&row| row as u32);
            fixed.extend(rows.map(|row| pointer_at + row * POINTER_BYTES));
            machine.channels.end_command(&positions, command.table)
        })?;
        Ok(CommandSegments {
            position: i32::try_from(position).map_err(|_| "too many commands")?,
            segments: first..self.kernel.segments().len(),
            words,
            table: loaded.ok_or("the command has no table")?,
            fixed,
        })
    }

    /// A number of bytes for each command: one number for all, or a list.
    fn bytes_of_commands(&mut self, name: &str, count: u32) -> Result<Vec<u32>> {
        if !matches!(self.definitions.get(name), Some(Value::List(_))) {
            let bytes = self.block_param(name, 0, 0..=OCM_END)?;
            return Ok(vec![bytes; count as usize]);
        }
        let zero = Expr {
            kind: ExprKind::Int(0),
        };
        let zeros = Expr {
            kind: ExprKind::List(vec![zero; count as usize]),
        };
        self.param(name, &zeros, &Domain::Any)?;
        let Some(Value::List(values)) = self.find(name) else {
            return Err(format!("{name} is not a list").into());
        };
        let most = OCM_END as f32;
        let is_size = |value: &f32| value.fract() == 0.0 && (0.0..=most).contains(value);
        if !values.iter().all(is_size) {
            return Err(format!("{name} has a number that is not from 0 to {OCM_END}").into());
        }
        Ok(values.iter().map(|&value| value as u32).collect())
    }

    /// A parameter of the block. The default of `command_group` gives the smallest number of
    /// tests for one command.
    fn block_param(&mut self, name: &str, value: u32, all: RangeInclusive<u32>) -> Result<u32> {
        let int = |value: u32| {
            Box::new(Expr {
                kind: ExprKind::Int(value.into()),
            })
        };
        let domain = Domain::Range {
            least: int(*all.start()),
            most: int(*all.end()),
            step: None,
        };
        self.param(name, &int(value), &domain)?;
        let given = self.find(name).cloned();
        Ok(given
            .ok_or(format!("no value has the name {name}"))?
            .size()?)
    }
}
