//! Runs the statements of a kernel for each core, and collects its jobs.

use super::channels::{shared_registers, Channels};
use super::parse::{parse, Domain, Element, Expr, ExprKind, Item, Stmt, StmtKind, Type};
use super::resident::{Bound, Commands, Selected, FILES};
use super::value::{dense, Place, Slice, Value};
use crate::asm::{Argument, ChipAddress, ElementType, Module};
use crate::compile::channel::link;
use crate::compile::error::{Error, Result};
use crate::compile::fused::{exchange, shared_regions};
use crate::compile::kernel::{Kernel, Repeat, TensorId, OCM_END, OCM_START};
use crate::compile::matmul::Placed;
use crate::compile::schedule::{schedule, EarlyCheck};
use crate::isa::EuId;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

/// A constant of the kernel in DRAM.
#[derive(Clone, Debug)]
pub(super) struct Constant {
    pub data: Vec<u8>,
    /// Position in the constants of the module.
    pub start: u32,
    /// The loaded tensor is this part of the data.
    element: Element,
    shape: Vec<u32>,
}

/// A parameter and its value for a set of definitions.
#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub name: String,
    pub value: String,
    /// The valid values, as text.
    pub domain: String,
}

/// A kernel in the language.
#[derive(Clone, Debug)]
pub struct Source {
    name: String,
    statements: Vec<Stmt>,
    /// Statements of the included files.
    files: Files,
}

/// A part of a resident block.
#[derive(Clone, Copy, Debug)]
pub enum Part<'a> {
    /// A kernel, and the names of its inputs that do not change while the block runs.
    Run(&'a Source, &'a [String]),
    /// The kernel can wait for the host here.
    Stop,
}

type Files = HashMap<String, Vec<Stmt>>;

/// Add the files that the statements include. `read` gives the text of a file.
fn include(
    files: &mut Files,
    statements: &[Stmt],
    read: &dyn Fn(&str) -> std::result::Result<String, String>,
) -> Result<()> {
    for statement in statements {
        let (name, is_kernel) = match &statement.kind {
            StmtKind::Include(name) => (name, false),
            StmtKind::Command { file, .. } => (file, true),
            StmtKind::For { body, .. } | StmtKind::Resident(body) => {
                include(files, body, read)?;
                continue;
            }
            StmtKind::If { then, other, .. } => {
                include(files, then, read)?;
                include(files, other, read)?;
                continue;
            }
            _ => continue,
        };
        if files.contains_key(name) {
            continue;
        }
        let text = read(name).map_err(|e| format!("line {}: {e}", statement.line))?;
        let (_, statements) = parse(&text, is_kernel).map_err(|e| format!("{name}: {e}"))?;
        files.insert(name.clone(), statements.clone());
        include(files, &statements, read)?;
    }
    Ok(())
}

/// The files that the compiler adds.
fn fixed_files() -> Result<Files> {
    let mut files = Files::new();
    for (name, text) in FILES {
        files.insert(name.into(), parse(text, false)?.1);
    }
    Ok(files)
}

/// Declarations that do not depend on the core.
#[derive(Default)]
pub(super) struct Header {
    pub cores: Option<u32>,
    pub inputs: Vec<Argument>,
    /// Inputs that no kernel of a resident block writes.
    pub fixed: HashSet<usize>,
    /// The names of more such inputs, from the block.
    pub fixed_names: Vec<String>,
    pub outputs: Vec<Argument>,
    pub constants: Vec<Constant>,
    pub params: Vec<Param>,
    /// Names and numbers of elements.
    pub flags: Vec<(String, u32)>,
    pub commands: Option<Commands>,
    /// Space for the compute microcode. A resident block has the most of its commands.
    pub program_bytes: Option<u32>,
    /// Channels that the kernel uses, from channel 0.
    pub channels: u8,
    /// Data of other chips that the channels use.
    pub remote: Vec<ChipAddress>,
}

impl Source {
    /// Parse a kernel that does not use other files.
    pub fn parse(source: &str) -> Result<Self> {
        Self::with_files(source, &|name| Err(format!("no file has the name {name}")))
    }

    /// Read a kernel. The files that it includes are in the same directory.
    pub fn read(path: &Path) -> Result<Self> {
        let read = |path: &Path| {
            std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
        };
        let directory = path.parent().ok_or("the path has no file name")?;
        Self::with_files(&read(path)?, &|name| read(&directory.join(name)))
    }

    /// Parse a kernel. `read` gives the text of each file that the kernel includes or runs.
    pub fn with_files(
        source: &str,
        read: &dyn Fn(&str) -> std::result::Result<String, String>,
    ) -> Result<Self> {
        let (name, statements) = parse(source, true)?;
        let mut files = fixed_files()?;
        include(&mut files, &statements, read)?;
        Ok(Self {
            name,
            statements,
            files,
        })
    }

    /// A kernel with a `resident` block that runs `kernels` in this order. No kernel uses other
    /// files. The command of kernel `i` has the name `k<i>`.
    pub fn resident(name: &str, kernels: &[&Self]) -> Result<Self> {
        let parts: Vec<_> = kernels
            .iter()
            .map(|kernel| Part::Run(kernel, &[]))
            .collect();
        Self::resident_parts(name, &parts)
    }

    /// The same with stops. Part `i` has the name `k<i>`.
    pub fn resident_parts(name: &str, parts: &[Part]) -> Result<Self> {
        let mut files = fixed_files()?;
        let mut cores = 1;
        let mut commands = Vec::new();
        for (i, part) in parts.iter().enumerate() {
            let name = format!("k{i}");
            let Part::Run(kernel, fixed) = part else {
                commands.push(StmtKind::Stop(name));
                continue;
            };
            if kernel.files.len() > FILES.len() {
                return Err(format!("{name} uses other files").into());
            }
            cores = cores.max(kernel.header(&[])?.cores.unwrap_or(1));
            files.insert(name.clone(), kernel.statements.clone());
            commands.push(StmtKind::Command {
                name: name.clone(),
                file: name,
                definitions: Vec::new(),
                fixed: fixed.to_vec(),
            });
        }
        let statement = |kind| Stmt { line: 0, kind };
        let cores = Expr {
            kind: ExprKind::Int(cores.into()),
        };
        let block = commands.into_iter().map(statement).collect();
        Ok(Self {
            name: name.into(),
            statements: vec![
                statement(StmtKind::Cores(cores)),
                statement(StmtKind::Resident(block)),
            ],
            files,
        })
    }

    fn header(&self, definitions: &[&str]) -> Result<Header> {
        let definitions = parse_definitions(definitions)?;
        let mut machine = Machine::new(definitions, &self.files, None, 0, Header::default());
        machine.block(&self.statements)?;
        machine.check_definitions()?;
        Ok(machine.header)
    }

    /// The parameters with their values. A definition has the form `name=value`.
    pub fn params(&self, definitions: &[&str]) -> Result<Vec<Param>> {
        Ok(self.header(definitions)?.params)
    }

    /// The commands that the host can send, for a kernel with a resident block.
    pub fn commands(&self, definitions: &[&str]) -> Result<Commands> {
        let commands = self.header(definitions)?.commands;
        Ok(commands.ok_or_else(|| format!("the kernel {} has no resident block", self.name))?)
    }

    /// Compile the kernel. Each definition replaces the default value of a parameter.
    pub fn module(&self, definitions: &[&str]) -> Result<Module> {
        let header = self.header(definitions)?;
        let cores = header.cores.unwrap_or(1);
        let commands = header.commands.clone();
        let program_bytes = header.program_bytes;
        let mut constants = header.constants;
        let mut module = Module {
            name: self.name.clone(),
            ocm: OCM_START..OCM_END,
            inputs: header.inputs,
            outputs: header.outputs,
            shared: shared_regions(shared_registers(
                cores,
                header.channels,
                header.commands.is_some(),
            )),
            constants: constant_bytes(&constants),
            fixed: Vec::new(),
            pointers: None,
            link: None,
            cores: Vec::new(),
        };
        let definitions = parse_definitions(definitions)?;
        let mut kernels = Vec::new();
        let mut programs = BTreeMap::new();
        for core in 0..cores {
            // All cores use one table, so each core starts with the constants before it.
            let header = Header {
                cores: Some(cores),
                constants,
                program_bytes,
                ..Header::default()
            };
            let mut machine = Machine::new(
                definitions.clone(),
                &self.files,
                Some(&module),
                core,
                header,
            );
            machine.commands = commands.as_ref();
            if let Some(bytes) = program_bytes {
                machine.kernel.set_program_bytes(bytes)?;
            }
            let result = machine.block(&self.statements);
            machine.refused.map_or(result, Err)?;
            let own = machine.channels.programs;
            if own.is_empty() && machine.kernel.segments().is_empty() {
                return Err("the kernel has no segment and no channel".into());
            }
            if core == 0 {
                programs = own;
            } else if programs != own {
                return Err("the channels must be the same for all cores".into());
            }
            constants = machine.header.constants;
            kernels.push(machine.kernel);
        }
        module.constants = constant_bytes(&constants);
        for kernel in &kernels {
            module.ocm.start = kernel.start();
            if kernel.start() != kernels[0].start() {
                return Err("program_bytes must be the same for all cores".into());
            }
        }
        if !programs.is_empty() {
            module.link = Some(link(programs));
        }
        for kernel in &kernels {
            let core = schedule(&module, kernel)?;
            module.cores.push(core);
        }
        Ok(module)
    }
}

fn constant_bytes(constants: &[Constant]) -> Vec<u8> {
    let data = constants.iter().flat_map(|c| &c.data);
    data.copied().collect()
}

fn parse_definitions(texts: &[&str]) -> Result<HashMap<String, Value>> {
    let mut out = HashMap::new();
    for text in texts {
        let bad = || format!("{text} is not <name>=<number> or <name>=[<number>, ...]");
        let (name, number) = text.split_once('=').ok_or_else(bad)?;
        let list = number.strip_prefix('[').and_then(|t| t.strip_suffix(']'));
        let value = match (list, number.parse(), number.parse()) {
            (Some(list), _, _) => {
                let numbers: std::result::Result<_, _> =
                    list.split(',').map(|n| n.trim().parse()).collect();
                Value::List(numbers.map_err(|_| bad())?)
            }
            (_, Ok(value), _) => Value::Int(value),
            (_, _, Ok(value)) => Value::Float(value),
            _ => return Err(bad().into()),
        };
        if out.insert(name.to_string(), value).is_some() {
            return Err(format!("{name} is defined more than once").into());
        }
    }
    Ok(out)
}

/// The statements of one core, while they run.
pub(super) struct Machine<'a> {
    pub definitions: HashMap<String, Value>,
    pub files: &'a Files,
    /// None while the machine collects the header. Then segments do not run.
    pub module: Option<&'a Module>,
    pub core: u32,
    pub header: Header,
    pub kernel: Kernel,
    check: EarlyCheck,
    /// The error of a kernel that is too large. It is not about one line.
    refused: Option<Error>,
    /// Names, from the outermost block to the innermost block.
    pub scopes: Vec<HashMap<String, Value>>,
    in_segment: bool,
    /// The scope of the block that has the segment. None in a group that a segment runs.
    segment_scope: Option<usize>,
    /// Open `when` blocks.
    pub whens: u32,
    /// Byte offsets of DRAM tensors that this segment has loaded.
    pub placed: HashMap<usize, Placed>,
    /// Jobs without `on` that each kind of unit has in this segment.
    pub turns: HashMap<&'static str, u32>,
    pub groups: HashMap<String, (Vec<String>, Vec<Stmt>)>,
    /// Commands of the resident block that is open.
    pub selected: Option<Vec<Selected>>,
    /// The elements of all commands. None while the machine collects the header.
    pub commands: Option<&'a Commands>,
    /// The table and the flags of the command that runs.
    pub bound: Option<Bound>,
    exchanges: u16,
    /// The last exchange of this segment. Loads of outputs wait for it.
    pub exchanged: Option<TensorId>,
    /// Tensors with data from an output that a core loaded after an exchange.
    pub agreed: HashSet<TensorId>,
    /// Outputs that this segment has stored.
    pub stored: HashSet<usize>,
    /// The next segment continues the last one, if it is not in a `when` of its kernel. The last
    /// one has only an exchange and loads of kept tensors.
    pub continues: bool,
    /// The segment continues one with an exchange and can also have its own. Each core does both,
    /// because another core can have its own exchange in a later segment.
    first_exchange: bool,
    pub channels: Channels,
}

fn element_of(element: Element) -> (ElementType, u32) {
    match element {
        Element::S4 | Element::Fp4 => (ElementType::U8, 2),
        Element::Whole(element) => (element, 1),
    }
}

fn number(value: &Value) -> Result<f64> {
    match value {
        Value::Int(value) => Ok(*value as f64),
        Value::Float(value) => Ok(f64::from(*value)),
        _ => Err(format!("expected a number, not {}", value.kind()).into()),
    }
}

fn number_text(value: &Value) -> Result<String> {
    match value {
        Value::Int(value) => Ok(value.to_string()),
        Value::Float(value) => Ok(value.to_string()),
        Value::List(values) => {
            let texts: Vec<String> = values.iter().map(f32::to_string).collect();
            Ok(format!("[{}]", texts.join(", ")))
        }
        _ => Err(format!("expected a number, not {}", value.kind()).into()),
    }
}

fn binary(operator: &str, left: Value, right: Value) -> Result<Value> {
    if let (Value::Int(a), Value::Int(b)) = (&left, &right) {
        return binary_int(operator, *a, *b).map(Value::Int);
    }
    let (a, b) = (number(&left)? as f32, number(&right)? as f32);
    let value = match operator {
        "+" => a + b,
        "-" => a - b,
        "*" => a * b,
        "/" => a / b,
        _ => return Err(format!("{operator} needs integers").into()),
    };
    Ok(Value::Float(value))
}

fn binary_int(operator: &str, a: i64, b: i64) -> Result<i64> {
    let value = match operator {
        "+" => a.checked_add(b),
        "-" => a.checked_sub(b),
        "*" => a.checked_mul(b),
        "/" | "%" if b == 0 => return Err("a division by 0".into()),
        "/" => a.checked_div_euclid(b),
        "%" => a.checked_rem_euclid(b),
        "<<" => u32::try_from(b).ok().and_then(|b| a.checked_shl(b)),
        "==" => Some(i64::from(a == b)),
        "!=" => Some(i64::from(a != b)),
        "<" => Some(i64::from(a < b)),
        "<=" => Some(i64::from(a <= b)),
        ">" => Some(i64::from(a > b)),
        ">=" => Some(i64::from(a >= b)),
        "&&" => Some(i64::from(a != 0 && b != 0)),
        "||" => Some(i64::from(a != 0 || b != 0)),
        _ => return Err(format!("unknown operator {operator}").into()),
    };
    Ok(value.ok_or_else(|| format!("{a} {operator} {b} is too large"))?)
}

fn square_root(value: f64) -> Result<Value> {
    if value < 0.0 {
        return Err(format!("no square root of {value}").into());
    }
    Ok(Value::Float(value.sqrt() as f32))
}

fn call(name: &str, arguments: &[i64]) -> Result<i64> {
    match (name, arguments) {
        ("min", [first, rest @ ..]) => Ok(rest.iter().fold(*first, |a, b| a.min(*b))),
        ("max", [first, rest @ ..]) => Ok(rest.iter().fold(*first, |a, b| a.max(*b))),
        ("div_ceil", [a, b]) => {
            let up = binary_int("+", *a, b - 1)?;
            binary_int("/", up, *b)
        }
        _ => Err(format!("no function {name} has {} arguments", arguments.len()).into()),
    }
}

impl<'a> Machine<'a> {
    fn new(
        definitions: HashMap<String, Value>,
        files: &'a Files,
        module: Option<&'a Module>,
        core: u32,
        header: Header,
    ) -> Self {
        Self {
            definitions,
            files,
            module,
            core,
            header,
            kernel: Kernel::default(),
            check: EarlyCheck::default(),
            refused: None,
            scopes: vec![HashMap::new()],
            in_segment: false,
            segment_scope: None,
            whens: 0,
            placed: HashMap::new(),
            turns: HashMap::new(),
            groups: HashMap::new(),
            selected: None,
            commands: None,
            bound: None,
            exchanges: 0,
            exchanged: None,
            agreed: HashSet::new(),
            stored: HashSet::new(),
            continues: false,
            first_exchange: false,
            channels: Channels::default(),
        }
    }

    pub fn cores(&self) -> u32 {
        self.header.cores.unwrap_or(1)
    }

    pub fn constant(&self, index: usize) -> &Constant {
        &self.header.constants[index]
    }

    pub fn argument_name(&self, index: usize) -> &str {
        let mut all = self.header.inputs.iter().chain(&self.header.outputs);
        all.nth(index).map_or("", |a| &a.name)
    }

    /// Each definition must be for a parameter.
    pub fn check_definitions(&self) -> Result<()> {
        for name in self.definitions.keys() {
            if self.header.params.iter().all(|p| p.name != *name) {
                return Err(format!("the kernel has no parameter {name}").into());
            }
        }
        Ok(())
    }

    pub fn find(&self, name: &str) -> Option<&Value> {
        self.scopes.iter().rev().find_map(|scope| scope.get(name))
    }

    /// Define a name in one of the open blocks. The first is the outermost block.
    pub fn define(&mut self, name: &str, value: Value, scope: usize) -> Result<()> {
        let builtin = ["core", "cores", "free"];
        let scope = self.scopes.get_mut(scope).ok_or("no block is open")?;
        let is_tensor = |value: &Value| matches!(value, Value::Tensor(_) | Value::Later);
        let new_tensor = is_tensor(&value);
        let replaces = scope.insert(name.into(), value);
        // Only a tensor can have a new value.
        let same_kind = new_tensor && replaces.as_ref().is_some_and(is_tensor);
        if builtin.contains(&name) || (replaces.is_some() && !same_kind) {
            return Err(format!("the name {name} is in use").into());
        }
        Ok(())
    }

    pub fn innermost(&self) -> usize {
        self.scopes.len() - 1
    }

    /// The scope for the result of a job. A kept tensor is available in the block that has the
    /// segment.
    fn result_scope(&self, keep: bool) -> Result<usize> {
        match (keep, self.segment_scope) {
            (false, _) => Ok(self.innermost()),
            (true, Some(scope)) => Ok(scope),
            (true, None) => Err("a group in a segment cannot keep a tensor".into()),
        }
    }

    pub fn block(&mut self, statements: &[Stmt]) -> Result<()> {
        for statement in statements {
            let result = self.statement(&statement.kind);
            // The innermost statement gives the line.
            result.map_err(|e| {
                e.map(|text| match text.starts_with("line ") {
                    true => text,
                    false => format!("line {}: {text}", statement.line),
                })
            })?;
        }
        Ok(())
    }

    pub fn inner_block(&mut self, statements: &[Stmt]) -> Result<()> {
        self.inner(|machine| machine.block(statements))
    }

    /// Run statements with names of their own. The next segments can use the OCM of the tensors
    /// that the statements kept.
    fn inner(&mut self, run: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        self.scopes.push(HashMap::new());
        let kept = self.kernel.kept();
        let result = run(self);
        if !self.in_segment {
            self.kernel.release_kept(kept);
        }
        self.scopes.pop();
        result
    }

    fn only_in_segment(&self, expected: bool) -> Result<()> {
        match (expected, self.in_segment) {
            (true, false) => Err("this statement must be in a segment".into()),
            (false, true) => Err("this statement must not be in a segment".into()),
            _ => Ok(()),
        }
    }

    fn statement(&mut self, statement: &StmtKind) -> Result<()> {
        let in_segment = matches!(
            statement,
            StmtKind::Define { .. }
                | StmtKind::Write { .. }
                | StmtKind::Exchange
                | StmtKind::Buffer { .. }
        );
        let any = matches!(
            statement,
            StmtKind::Let(..)
                | StmtKind::Assert(..)
                | StmtKind::For { .. }
                | StmtKind::If { .. }
                | StmtKind::Run { .. }
        );
        let in_channel = self.channels.is_open() && matches!(statement, StmtKind::Write { .. });
        let is_sync = matches!(
            statement,
            StmtKind::Post { .. } | StmtKind::Await { .. } | StmtKind::Fence(_)
        );
        if self.channels.is_open() && !any && !in_channel && !is_sync {
            return Err("this statement must not be in a channel".into());
        }
        if !any && !in_channel && !is_sync {
            self.only_in_segment(in_segment)?;
        }
        match statement {
            StmtKind::Param {
                name,
                default,
                domain,
            } => self.param(name, default, domain),
            StmtKind::Let(name, value) => {
                let value = self.eval(value)?;
                if let Value::Array(_) = value {
                    return Err("an array of tensors can have only one name".into());
                }
                self.define(name, value, self.innermost())
            }
            StmtKind::Assert(test, text) => match self.eval(test)?.int()? {
                0 => Err(text.as_str().into()),
                _ => Ok(()),
            },
            StmtKind::Cores(count) => {
                let count = self.eval(count)?.size()?;
                // The container format is known for these two only.
                if count != 1 && count != 4 {
                    return Err(format!("{count} cores are not supported: use 1 or 4").into());
                }
                self.header.cores = Some(count);
                Ok(())
            }
            StmtKind::Compress(value) => {
                let compress = self.switch("compress", value)?;
                self.kernel.set_stored(!compress);
                Ok(())
            }
            StmtKind::EarlyCopy(value) => {
                let early = self.switch("early_copy", value)?;
                self.kernel.set_late_copy(!early);
                Ok(())
            }
            StmtKind::ProgramBytes(bytes) => {
                let bytes = self.eval(bytes)?.size()?;
                let most = self.header.program_bytes.map_or(bytes, |b| b.max(bytes));
                self.header.program_bytes = Some(most);
                match self.bound {
                    Some(_) => self.kernel.check_program_bytes(bytes),
                    None => self.kernel.set_program_bytes(most),
                }
            }
            StmtKind::Repeat { times, flag } => self.repeat(times, flag),
            StmtKind::Const {
                name,
                function,
                operands,
            } => self.define_constant(name, function, operands),
            StmtKind::Argument {
                input,
                fixed,
                name,
                index,
                shape,
            } => {
                let row = self.header.inputs.len();
                self.argument(*input, name, index.as_ref(), shape)?;
                let header = &mut self.header;
                let is_named = |i: &Argument| header.fixed_names.contains(&i.name);
                if *fixed || header.inputs.get(row).is_some_and(is_named) {
                    header.fixed.insert(row);
                }
                Ok(())
            }
            StmtKind::Include(name) => {
                let files = self.files;
                self.block(&files[name])
                    .map_err(|e| e.map(|e| format!("{name}: {e}")))
            }
            StmtKind::Resident(body) => self.resident(body),
            StmtKind::Command {
                name,
                file,
                definitions,
                fixed,
            } => self.select(name, Some(file), definitions, fixed),
            StmtKind::Stop(name) => self.select(name, None, &[], &[]),
            StmtKind::Flag { name, count } => {
                let count = count.as_ref().map(|c| self.eval(c)?.size()).transpose()?;
                self.flag(name, count.unwrap_or(1))
            }
            StmtKind::Segment { until, body } => self.segment(until.as_ref(), body),
            StmtKind::When { word, body } => match self.module {
                None => Ok(()),
                Some(_) => self.when(
                    |machine| Ok(machine.eval(word)?.tensor()?),
                    |machine| machine.block(body),
                ),
            },
            StmtKind::For { name, range, body } => {
                let Value::Range(start, end) = self.eval(range)? else {
                    return Err("expected a range after in".into());
                };
                for value in start..end {
                    self.inner(|machine| {
                        machine.define(name, Value::Int(value), machine.innermost())?;
                        machine.block(body)
                    })?;
                }
                Ok(())
            }
            StmtKind::If { test, then, other } => match self.eval(test)?.int()? {
                0 => self.inner_block(other),
                _ => self.inner_block(then),
            },
            StmtKind::Buffer {
                keep,
                name,
                count,
                shape,
            } => {
                let count = count.as_ref().map(|c| self.eval(c)?.size()).transpose()?;
                let sizes = self.shape(shape)?;
                let mut tensor = || self.allocate(shape.element, &sizes, *keep);
                let value = match count {
                    None => Value::Tensor(tensor()?),
                    Some(0) => return Err("an array needs one tensor or more".into()),
                    Some(count) => {
                        let tensors = (0..count).map(|_| tensor().map(Some));
                        Value::Array(tensors.collect::<Result<_>>()?)
                    }
                };
                let scope = self.result_scope(*keep)?;
                self.define(name, value, scope)
            }
            StmtKind::Define { keep, name, value } => {
                let result = self.job_result(value, *keep)?;
                let scope = self.result_scope(*keep)?;
                self.define(name, Value::Tensor(result), scope)
            }
            StmtKind::Write { target, value } => {
                let target = self.eval(target)?.tensor()?;
                let ExprKind::Job(job) = &value.kind else {
                    return Err("only a job can write a tensor".into());
                };
                if self.channels.is_open() {
                    return self.link_job(job, &target);
                }
                self.job(job, Some(target), false)?;
                Ok(())
            }
            StmtKind::Exchange => self.exchange(),
            StmtKind::Chip(number) => self.chip(number),
            StmtKind::Signal { name, count } => self.signal(name, count.as_ref()),
            StmtKind::Channel { id, body } => self.channel(id, body),
            StmtKind::Post { signal, value } => self.sync(signal, value, false),
            StmtKind::Await { signal, value } => self.sync(signal, value, true),
            StmtKind::Fence(memory) => self.fence(memory),
            StmtKind::Group {
                name,
                operands,
                body,
            } => {
                let group = (operands.clone(), body.clone());
                match self.groups.insert(name.clone(), group) {
                    Some(_) => Err(format!("the name {name} is in use").into()),
                    None => Ok(()),
                }
            }
            StmtKind::Run { name, operands } => self.run_group(name, operands),
        }
    }

    /// Run a group. It can use its arguments and the names in the outermost block.
    fn run_group(&mut self, name: &str, operands: &[Expr]) -> Result<()> {
        let group = self.groups.get(name).cloned();
        let (names, body) = group.ok_or_else(|| format!("no group has the name {name}"))?;
        if names.len() != operands.len() {
            return Err(format!("{name} needs {} arguments", names.len()).into());
        }
        let mut arguments = HashMap::new();
        for (name, operand) in names.into_iter().zip(operands) {
            arguments.insert(name, self.eval(operand)?);
        }
        let outer = self.scopes.split_off(1);
        let segment_scope = self.segment_scope.take();
        self.scopes.push(arguments);
        let kept = self.kernel.kept();
        let result = self.block(&body);
        if !self.in_segment {
            self.kernel.release_kept(kept);
        }
        self.segment_scope = segment_scope;
        self.scopes.truncate(1);
        self.scopes.extend(outer);
        result.map_err(|e| e.map(|e| format!("{e}, in {name}")))
    }

    pub fn param(&mut self, name: &str, default: &Expr, domain: &Domain) -> Result<()> {
        let default = self.eval(default)?;
        let value = match (&default, self.definitions.get(name)) {
            (_, None) => default,
            (Value::Float(_), Some(value)) => Value::Float(number(value)? as f32),
            (Value::List(values), Some(Value::List(new))) if values.len() == new.len() => {
                Value::List(new.clone())
            }
            (Value::List(values), Some(_)) => {
                return Err(format!("{name} must be a list of {} numbers", values.len()).into())
            }
            (_, Some(value)) => Value::Int(value.int()?),
        };
        let wrong = |domain: &str| {
            let value = number_text(&value)?;
            Err(format!("{name} = {value} is not valid: {name} is {domain}").into())
        };
        let text = match domain {
            Domain::Any => "any number".into(),
            Domain::List(values) => {
                let values: Result<Vec<Value>> = values.iter().map(|v| self.eval(v)).collect();
                let texts: Result<Vec<String>> = values?.iter().map(number_text).collect();
                let texts = texts?;
                let text = texts.join(" or ");
                if !texts.contains(&number_text(&value)?) {
                    return wrong(&text);
                }
                text
            }
            Domain::Range { least, most, step } => {
                let (least, most) = (self.eval(least)?, self.eval(most)?);
                let mut text = format!("{} to {}", number_text(&least)?, number_text(&most)?);
                let step = step.as_ref().map(|s| self.eval(s)?.int()).transpose()?;
                let mut valid = (number(&least)?..=number(&most)?).contains(&number(&value)?);
                if let Some(step) = step {
                    text += &format!(", in steps of {step}");
                    let from_least = value.int()? - least.int()?;
                    valid &= binary_int("%", from_least, step)? == 0;
                }
                if !valid {
                    return wrong(&text);
                }
                text
            }
        };
        self.header.params.push(Param {
            name: name.into(),
            value: number_text(&value)?,
            domain: text,
        });
        self.define(name, value, 0)
    }

    fn define_constant(&mut self, name: &str, function: &str, operands: &[Expr]) -> Result<()> {
        let mut numbers = Vec::new();
        for operand in operands {
            numbers.push(number(&self.eval(operand)?)?);
        }
        let (data, element, shape) = super::jobs::constant(function, &numbers)?;
        let constants = &mut self.header.constants;
        // Different commands can have the same constant.
        let same = |c: &Constant| c.data == data && c.element == element && c.shape == shape;
        let index = match constants.iter().position(same) {
            Some(index) => index,
            None => {
                let start = constants.iter().map(|c| c.data.len() as u32).sum();
                constants.push(Constant {
                    data,
                    start,
                    element,
                    shape: shape.clone(),
                });
                constants.len() - 1
            }
        };
        let slice = Slice {
            place: Place::Constant(index),
            element,
            start_bits: 0,
            dims: dense(element, &shape),
        };
        self.define(name, Value::Tensor(slice), 0)
    }

    fn argument(
        &mut self,
        input: bool,
        name: &str,
        index: Option<&Expr>,
        shape: &Type,
    ) -> Result<()> {
        let sizes = self.shape(shape)?;
        let index = index.map(|i| self.eval(i)?.size()).transpose()?;
        let full_name = match index {
            Some(index) => format!("{name}{index}"),
            None => name.into(),
        };
        if input && !self.header.outputs.is_empty() {
            return Err("all inputs must be before the outputs".into());
        }
        let (element, in_one) = element_of(shape.element);
        let mut container = sizes.clone();
        let last = container.last_mut().ok_or("a tensor needs a size")?;
        if !last.is_multiple_of(in_one) {
            return Err("a row of 4-bit elements must have full bytes".into());
        }
        *last /= in_one;
        let arguments = match input {
            true => &mut self.header.inputs,
            false => &mut self.header.outputs,
        };
        arguments.push(Argument {
            name: full_name,
            element,
            shape: container,
        });
        let argument = self.header.inputs.len() + self.header.outputs.len() - 1;
        let place = match &self.bound {
            Some(bound) => bound.pointer(argument as u64)?,
            None => Place::Dram(argument),
        };
        let slice = Slice {
            place,
            element: shape.element,
            start_bits: 0,
            dims: dense(shape.element, &sizes),
        };
        let Some(index) = index else {
            return self.define(name, Value::Tensor(slice), 0);
        };
        if self.find(name).is_none() {
            self.define(name, Value::Array(Vec::new()), 0)?;
        }
        let array = self
            .scopes
            .first_mut()
            .and_then(|scope| scope.get_mut(name));
        let Some(Value::Array(tensors)) = array else {
            return Err(format!("the name {name} is in use").into());
        };
        let index = index as usize;
        if tensors.len() <= index {
            tensors.resize(index + 1, None);
        }
        match tensors[index].replace(slice) {
            Some(_) => Err(format!("{name}[{index}] occurs more than once").into()),
            None => Ok(()),
        }
    }

    /// Define the names that a segment keeps. The tensors have no address yet.
    fn define_kept(&mut self, body: &[Stmt]) -> Result<()> {
        let files = self.files;
        for statement in body {
            match &statement.kind {
                StmtKind::Buffer { keep, name, .. } | StmtKind::Define { keep, name, .. } => {
                    if *keep {
                        self.define(name, Value::Later, self.innermost())?;
                    }
                }
                StmtKind::For { body, .. } => self.define_kept(body)?,
                StmtKind::If { then, other, .. } => {
                    self.define_kept(then)?;
                    self.define_kept(other)?;
                }
                StmtKind::Include(name) => self.define_kept(&files[name])?,
                _ => {}
            }
        }
        Ok(())
    }

    /// The value of a setting of the full kernel.
    fn switch(&mut self, name: &str, value: &Expr) -> Result<bool> {
        if self.bound.is_some() {
            return Err(format!("a command cannot set {name}").into());
        }
        match self.eval(value)?.int()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(format!("{name} has the value {other}: use 0 or 1").into()),
        }
    }

    fn segment(&mut self, until: Option<&Expr>, body: &[Stmt]) -> Result<()> {
        if self.kernel.repeat().is_some() {
            return Err("all segments must be before the repeat".into());
        }
        let Some(module) = self.module else {
            return self.define_kept(body);
        };
        let segments = self.kernel.segments().len();
        let continues = std::mem::take(&mut self.continues)
            && self.whens == 0
            && until.is_none()
            && !self.kernel.channels().contains_key(&segments);
        if !continues {
            self.kernel.next_segment();
            self.exchanged = None;
        }
        self.first_exchange = continues && self.exchanged.is_some();
        self.in_segment = true;
        self.placed.clear();
        self.turns.clear();
        self.stored.clear();
        let exchanges = self.exchanges;
        self.segment_scope = Some(self.innermost());
        let result = self.inner_block(body);
        self.segment_scope = None;
        self.in_segment = false;
        result?;
        if let Err(error) = self.check.add_segment(module, &self.kernel) {
            self.refused = Some(error.clone());
            return Err(error);
        }
        if let Some(word) = until {
            if self.exchanges > exchanges {
                return Err("a segment with until cannot have an exchange".into());
            }
            let word = self.eval(word)?.tensor()?;
            let word = self.word(&word, false)?;
            self.kernel.set_until(word);
        }
        Ok(())
    }

    /// The OCM address of one 32-bit element. If `agreed`, all cores must have the same value.
    fn word(&self, word: &Slice, agreed: bool) -> Result<u32> {
        let is_word = word.element == Element::Whole(ElementType::S32);
        if !is_word || word.elements() != 1 || !word.start_bits.is_multiple_of(32) {
            return Err("the flag must be one s32 element, such as state[0]".into());
        }
        if agreed && !self.agreed.contains(&word.ocm()?) {
            let text = "all cores must have the same flag: one core stores it in an output, and \
                        each core loads it after an exchange";
            return Err(text.into());
        }
        word.ocm()?;
        Ok(word.address()?)
    }

    /// Run segments only if a 32-bit element is not 0.
    pub fn when(
        &mut self,
        word: impl FnOnce(&mut Self) -> Result<Slice>,
        body: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let (first, exchanges) = (self.kernel.segments().len(), self.exchanges);
        let positions = self.channels.positions();
        self.continues = false;
        self.whens += 1;
        let result = self.inner(body);
        self.whens -= 1;
        result?;
        // The segments of the block must include its last channel.
        if self
            .kernel
            .channels()
            .contains_key(&self.kernel.segments().len())
        {
            self.kernel.next_segment();
        }
        if self.kernel.segments().len() == first {
            return Err("a when needs one segment or more".into());
        }
        let word = word(self)?;
        self.channels.run_if(&positions, &word)?;
        let word = self.word(&word, self.exchanges > exchanges)?;
        self.kernel.set_when(word, first);
        Ok(())
    }

    fn repeat(&mut self, times: &Expr, flag: &Expr) -> Result<()> {
        if self.module.is_none() {
            return Ok(());
        }
        let times = self.eval(times)?.size()?;
        if times == 0 || i32::try_from(times).is_err() {
            return Err(format!("{times} is not a valid number of iterations").into());
        }
        // If a core stops alone, the other cores wait for it without end.
        let flag = self.eval(flag)?.tensor()?;
        let run = self.word(&flag, self.exchanges > 0)?;
        if self.kernel.repeat().is_some() || self.whens > 0 {
            return Err("a kernel has only one repeat, and it is not in a when".into());
        }
        if !self.kernel.channels().is_empty() && !self.channels.is_loop() {
            return Err("a kernel with channels cannot have a repeat".into());
        }
        self.kernel.set_repeat(Repeat { times, run });
        Ok(())
    }

    fn exchange(&mut self) -> Result<()> {
        let module = self.module.ok_or("an exchange must be in a segment")?;
        let cores = self.cores();
        if cores == 1 {
            return Err("a kernel with one core has no exchange".into());
        }
        let first = std::mem::take(&mut self.first_exchange);
        if !self.stored.is_empty() || self.exchanged.is_some() && !first {
            return Err("an exchange must be before the stores of its segment".into());
        }
        self.exchanges += 1;
        let done = exchange(&mut self.kernel, module, self.core, cores, self.exchanges)?;
        self.exchanged = Some(done);
        Ok(())
    }

    pub fn allocate(&mut self, element: Element, shape: &[u32], keep: bool) -> Result<Slice> {
        let elements: u64 = shape.iter().map(|&n| u64::from(n)).product();
        let bits = elements * u64::from(element.bits());
        if bits == 0 || !bits.is_multiple_of(8) {
            return Err("a tensor must have one full byte or more".into());
        }
        let bytes = u32::try_from(bits / 8)
            .map_err(|_| Error::TooLarge("the tensor is too large for OCM".into()))?;
        let tensor = match keep {
            true => self.kernel.kept_tensor(bytes)?,
            false => self.kernel.tensor(bytes)?,
        };
        Ok(Slice {
            place: Place::Ocm(tensor.id),
            element,
            start_bits: u64::from(tensor.address) * 8,
            dims: dense(element, shape),
        })
    }

    fn shape(&mut self, shape: &Type) -> Result<Vec<u32>> {
        let sizes = shape.shape.iter().map(|size| Ok(self.eval(size)?.size()?));
        let sizes = sizes.collect::<Result<Vec<u32>>>()?;
        let all = [shape.element.bits()].into_iter().chain(sizes.clone());
        let bits = all.fold(Some(1), |bits: Option<u64>, n| bits?.checked_mul(n.into()));
        match bits {
            Some(1..) if !sizes.is_empty() => Ok(sizes),
            Some(_) => Err("a tensor needs 1 element or more".into()),
            None => Err("the number of bits of a tensor must be less than 2^64".into()),
        }
    }

    /// The tensor that a job makes, or a tensor that exists.
    pub fn operand(&mut self, value: &Expr) -> Result<Slice> {
        match value.kind {
            ExprKind::Job(_) => self.job_result(value, false),
            _ => Ok(self.eval(value)?.tensor()?),
        }
    }

    /// The numbers of an operand that is a list.
    pub fn list(&mut self, value: &Expr) -> Result<Option<Vec<f32>>> {
        match value.kind {
            ExprKind::Job(_) => Ok(None),
            _ => match self.eval(value)? {
                Value::List(values) => Ok(Some(values)),
                _ => Ok(None),
            },
        }
    }

    fn job_result(&mut self, value: &Expr, keep: bool) -> Result<Slice> {
        let ExprKind::Job(job) = &value.kind else {
            return Err("only a job makes a tensor: use let for other values".into());
        };
        self.job(job, None, keep)
    }

    pub fn eval(&mut self, expr: &Expr) -> Result<Value> {
        match &expr.kind {
            ExprKind::Int(value) => Ok(Value::Int(*value)),
            ExprKind::Float(value) => Ok(Value::Float(*value)),
            ExprKind::Name(name) => match name.as_str() {
                "core" => Ok(Value::Int(self.core.into())),
                "cores" => Ok(Value::Int(self.cores().into())),
                "free" => {
                    self.only_in_segment(true)?;
                    Ok(Value::Int(self.kernel.free_bytes().into()))
                }
                _ => {
                    let value = self.find(name).cloned();
                    Ok(value.ok_or_else(|| format!("no value has the name {name}"))?)
                }
            },
            ExprKind::List(values) => {
                let mut numbers = Vec::new();
                for value in values {
                    numbers.push(number(&self.eval(value)?)? as f32);
                }
                Ok(Value::List(numbers))
            }
            ExprKind::Negative(value) => {
                let value = self.eval(value)?;
                binary("-", Value::Int(0), value)
            }
            ExprKind::Binary(operator, left, right) => {
                let (left, right) = (self.eval(left)?, self.eval(right)?);
                binary(operator, left, right)
            }
            ExprKind::Range(start, end) => Ok(Value::Range(
                self.eval(start)?.int()?,
                self.eval(end)?.int()?,
            )),
            ExprKind::Span(start, length) => {
                let start = self.eval(start)?.int()?;
                let length = self.eval(length)?.int()?;
                Ok(Value::Range(start, binary_int("+", start, length)?))
            }
            ExprKind::Call(name, arguments) => {
                let values = arguments.iter().map(|a| self.eval(a));
                let values = values.collect::<Result<Vec<Value>>>()?;
                if let ("sqrt", [value]) = (name.as_str(), &values[..]) {
                    return square_root(number(value)?);
                }
                let values = values.iter().map(|value| Ok(value.int()?));
                call(name, &values.collect::<Result<Vec<i64>>>()?).map(Value::Int)
            }
            ExprKind::Bytes(shape) => {
                let sizes = self.shape(shape)?;
                let elements: u64 = sizes.iter().map(|&n| u64::from(n)).product();
                let bytes = (elements * u64::from(shape.element.bits())).div_ceil(8);
                let bytes = i64::try_from(bytes).expect("fewer than 2^61 bytes");
                Ok(Value::Int(bytes))
            }
            ExprKind::Index(value, items) => {
                let value = self.eval(value)?;
                self.index(value, items)
            }
            ExprKind::OnChip(value, chip) => {
                let value = self.eval(value)?;
                self.on_chip(value, chip)
            }
            ExprKind::At(shape, address, start) => {
                let sizes = self.shape(shape)?;
                let address = self.eval(address)?;
                if let Value::Later = address {
                    return Ok(address);
                }
                let address = address.tensor()?;
                let (place, start_bits) = match start {
                    Some(start) => {
                        let start = self.eval(start)?.tensor()?;
                        (address.after(&start)?, address.start_bits)
                    }
                    None => (address.pointer()?, 0),
                };
                Ok(Value::Tensor(Slice {
                    place,
                    element: shape.element,
                    start_bits,
                    dims: dense(shape.element, &sizes),
                }))
            }
            ExprKind::Of(shape, tensor) => {
                let sizes = self.shape(shape)?;
                let tensor = self.eval(tensor)?;
                if let Value::Later = tensor {
                    return Ok(tensor);
                }
                let tensor = tensor.tensor()?;
                Ok(Value::Tensor(tensor.reshape(shape.element, &sizes)?))
            }
            ExprKind::Job(job) => Err(format!("{} must be on its own line", job.op).into()),
        }
    }

    pub fn index(&mut self, value: Value, items: &[Item]) -> Result<Value> {
        let (mut slice, items) = match value {
            Value::Later => return Ok(Value::Later),
            Value::Tensor(slice) => (slice, items),
            Value::Array(tensors) => {
                let [Item::At(index), items @ ..] = items else {
                    return Err("an array needs the number of a tensor first".into());
                };
                let index = self.eval(index)?.size()? as usize;
                let tensor = tensors.get(index).cloned().flatten();
                let count = tensors.len();
                let tensor =
                    tensor.ok_or_else(|| format!("no tensor {index} in an array of {count}"))?;
                (tensor, items)
            }
            Value::Signals(name, count) => {
                let [Item::At(index)] = items else {
                    return Err("an array of signals needs one number".into());
                };
                let index = self.eval(index)?.size()?;
                return self.signal_at(&name, count, index);
            }
            other => return Err(format!("{} has no parts", other.kind()).into()),
        };
        if items.len() > slice.dims.len() {
            return Err(format!("the tensor has {} dimensions", slice.dims.len()).into());
        }
        if matches!(slice.place, Place::Selected(_)) && !items.is_empty() {
            return Err("selected rows have no parts: use a part of the list".into());
        }
        let mut dims = Vec::new();
        let mut selection = None;
        for (at, dim) in slice.dims.iter().enumerate() {
            let all = i64::from(dim.count);
            let position = match items.get(at) {
                None | Some(Item::All) => Value::Range(0, all),
                Some(Item::At(value)) => self.eval(value)?,
                Some(Item::From(start)) => Value::Range(self.eval(start)?.int()?, all),
                Some(Item::To(end)) => Value::Range(0, self.eval(end)?.int()?),
            };
            let (start, end) = match position {
                Value::Int(at) => (at, at + 1),
                Value::Range(start, end) => (start, end),
                Value::Tensor(order) if dims.is_empty() && selection.is_none() => {
                    let count = u32::try_from(order.elements())
                        .map_err(|_| Error::TooLarge("the list is too large for OCM".into()))?;
                    dims.push(super::value::Dim { count, ..*dim });
                    selection = Some((order, dim.count));
                    continue;
                }
                Value::Tensor(_) => return Err("a list must select the first dimension".into()),
                other => return Err(format!("{} is not a position", other.kind()).into()),
            };
            if start < 0 || start >= end || end > all {
                return Err(format!("{start}..{end} is not in 0..{all}").into());
            }
            slice.start_bits += start as u64 * dim.stride_bits;
            if let Value::Range(..) = position {
                let count = (end - start) as u32;
                dims.push(super::value::Dim { count, ..*dim });
            }
        }
        slice.dims = dims;
        if let Some((order, total)) = selection {
            slice = slice.select(&order, total)?;
        }
        Ok(Value::Tensor(slice))
    }

    /// The unit for a job: the one after `on`, or the next of its kind.
    pub fn unit(
        &mut self,
        kind: &'static str,
        units: &[EuId],
        on: Option<&(String, Box<Expr>)>,
    ) -> Result<EuId> {
        if let Some((name, index)) = on {
            let index = self.eval(index)?.int()?;
            let full_name = format!("{name}{index}");
            let unit = units.iter().find(|u| u.name() == full_name);
            let missing = || format!("{name}[{index}] cannot run this job");
            return Ok(*unit.ok_or_else(missing)?);
        }
        let turn = self.turns.entry(kind).or_insert(0);
        let unit = crate::compile::matmul::pick(units, *turn);
        *turn += 1;
        Ok(unit)
    }

    pub fn constant_type(&self, index: usize) -> (Element, Vec<u32>) {
        let constant = self.constant(index);
        (constant.element, constant.shape.clone())
    }
}
