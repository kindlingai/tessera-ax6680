//! Parser of the kernel language.

use super::token::{tokens, Token};
use crate::asm::ElementType;
use std::collections::HashSet;

/// A type name of the language. The elements of `S4` and `Fp4` are in pairs in one `U8` element
/// of the container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Element {
    S4,
    Fp4,
    Whole(ElementType),
}

impl Element {
    const NAMES: &'static [(&'static str, Self)] = &[
        ("s4", Self::S4),
        ("fp4", Self::Fp4),
        ("u8", Self::Whole(ElementType::U8)),
        ("s8", Self::Whole(ElementType::S8)),
        ("s32", Self::Whole(ElementType::S32)),
        ("fp8", Self::Whole(ElementType::FP8_E4M3)),
        ("bf16", Self::Whole(ElementType::BF16)),
        ("fp32", Self::Whole(ElementType::FP32)),
    ];

    pub fn bits(self) -> u32 {
        match self {
            Self::S4 | Self::Fp4 => 4,
            Self::Whole(element) => element.bits() as u32,
        }
    }

    /// The type in the container, if one element has full bytes.
    pub fn whole(self) -> Option<ElementType> {
        match self {
            Self::S4 | Self::Fp4 => None,
            Self::Whole(element) => Some(element),
        }
    }

    pub fn name(self) -> &'static str {
        let entry = Self::NAMES.iter().find(|(_, e)| *e == self);
        entry.map_or("unnamed", |(name, _)| name)
    }
}

#[derive(Clone, Debug)]
pub struct Type {
    pub element: Element,
    pub shape: Vec<Expr>,
}

#[derive(Clone, Debug)]
pub struct Expr {
    pub kind: ExprKind,
}

/// One position in the brackets of an index.
#[derive(Clone, Debug)]
pub enum Item {
    All,
    /// An integer or a range.
    At(Expr),
    From(Expr),
    To(Expr),
}

#[derive(Clone, Debug)]
pub enum ExprKind {
    Int(i64),
    Float(f32),
    Name(String),
    Negative(Box<Expr>),
    Binary(&'static str, Box<Expr>, Box<Expr>),
    /// The start, and the end without the last position.
    Range(Box<Expr>, Box<Expr>),
    /// The start and the length.
    Span(Box<Expr>, Box<Expr>),
    Index(Box<Expr>, Vec<Item>),
    /// Data or a signal of the chip with this number.
    OnChip(Box<Expr>, Box<Expr>),
    /// Numbers in brackets.
    List(Vec<Expr>),
    /// Data in DRAM, and the tensor in OCM with its address.
    /// The address, and the number of bytes that adds to it.
    At(Type, Box<Expr>, Option<Box<Expr>>),
    /// All data of a tensor, with another shape.
    Of(Type, Box<Expr>),
    /// A function of integers.
    Call(String, Vec<Expr>),
    /// The bytes of a tensor with this type.
    Bytes(Type),
    Job(Job),
}

/// One job of a unit.
#[derive(Clone, Debug)]
pub struct Job {
    pub op: String,
    pub operands: Vec<Expr>,
    pub unit: Option<(String, Box<Expr>)>,
}

/// The values that a parameter can have.
#[derive(Clone, Debug)]
pub enum Domain {
    Any,
    /// Both ends are valid.
    Range {
        least: Box<Expr>,
        most: Box<Expr>,
        step: Option<Box<Expr>>,
    },
    List(Vec<Expr>),
}

#[derive(Clone, Debug)]
pub struct Stmt {
    pub line: usize,
    pub kind: StmtKind,
}

#[derive(Clone, Debug)]
pub enum StmtKind {
    Param {
        name: String,
        default: Expr,
        domain: Domain,
    },
    Let(String, Expr),
    Assert(Expr, String),
    Cores(Expr),
    /// Whether the microcode in the file is compressed.
    Compress(Expr),
    /// Whether a core can copy the microcode of a segment during the segment before it.
    EarlyCopy(Expr),
    /// OCM bytes for the compute microcode of one segment.
    ProgramBytes(Expr),
    /// Run all segments again, up to `times` times, while the first element of `flag` is not 0.
    Repeat {
        times: Expr,
        flag: Expr,
    },
    /// A constant in DRAM that a function of the language makes.
    Const {
        name: String,
        function: String,
        operands: Vec<Expr>,
    },
    Argument {
        input: bool,
        /// No kernel of a resident block writes the data.
        fixed: bool,
        name: String,
        index: Option<Expr>,
        shape: Type,
    },
    /// Use the statements of another file.
    Include(String),
    /// The kernel stays on the device, and the host selects which kernels of the block run.
    Resident(Vec<Stmt>),
    /// A kernel in another file, in a resident block.
    Command {
        name: String,
        file: String,
        /// Values for the parameters of the kernel.
        definitions: Vec<(String, Expr)>,
        /// Inputs that do not change while the block runs.
        fixed: Vec<String>,
    },
    /// A place in a resident block where the kernel can wait for the host.
    Stop(String),
    /// Elements of a command that turn on parts of the kernel.
    Flag {
        name: String,
        count: Option<Expr>,
    },
    /// With `until`, the segment runs again until the first element of a tensor is not 0.
    Segment {
        until: Option<Expr>,
        body: Vec<Stmt>,
    },
    /// Segments that run only if the first element of a tensor is not 0.
    When {
        word: Expr,
        body: Vec<Stmt>,
    },
    For {
        name: String,
        range: Expr,
        body: Vec<Stmt>,
    },
    If {
        test: Expr,
        then: Vec<Stmt>,
        other: Vec<Stmt>,
    },
    Buffer {
        keep: bool,
        name: String,
        count: Option<Expr>,
        shape: Type,
    },
    /// A new tensor with the results of a job.
    Define {
        keep: bool,
        name: String,
        value: Expr,
    },
    /// Results in a tensor that exists.
    Write {
        target: Expr,
        value: Expr,
    },
    Exchange,
    /// The number of the chip that the kernel is for.
    Chip(Expr),
    /// Sync registers that the other chips can also set.
    Signal {
        name: String,
        count: Option<Expr>,
    },
    /// The program of a C2C channel.
    Channel {
        id: Expr,
        body: Vec<Stmt>,
    },
    /// Set a signal to a value.
    Post {
        signal: Expr,
        value: Expr,
    },
    /// Wait until a signal of this chip has the value or more.
    Await {
        signal: Expr,
        value: Expr,
    },
    /// Wait until the writes to the memory of a tensor are complete.
    Fence(Expr),
    /// A group of statements with names for its arguments.
    Group {
        name: String,
        operands: Vec<String>,
        body: Vec<Stmt>,
    },
    Run {
        name: String,
        operands: Vec<Expr>,
    },
}

/// Binary operators. The operators of a later level are done first.
const LEVELS: &[&[&str]] = &[
    &["||"],
    &["&&"],
    &["==", "!=", "<", "<=", ">", ">="],
    &["<<"],
    &["+", "-"],
    &["*", "/", "%"],
];

pub struct Parser {
    tokens: Vec<(Token, usize)>,
    at: usize,
}

type Result<T> = std::result::Result<T, String>;

impl Parser {
    fn line(&self) -> usize {
        self.tokens[self.at].1
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.at].0
    }

    fn next(&mut self) -> Token {
        let token = self.peek().clone();
        if token != Token::End {
            self.at += 1;
        }
        token
    }

    fn unexpected<T>(&self, expected: &str) -> Result<T> {
        let found = match self.peek() {
            Token::Name(name) => name.clone(),
            Token::Int(value) => value.to_string(),
            Token::Float(value) => value.to_string(),
            Token::Text(text) => format!("{text:?}"),
            Token::Symbol(symbol) => (*symbol).into(),
            Token::Newline => "the end of the line".into(),
            Token::End => "the end of the file".into(),
        };
        Err(format!("expected {expected}, not {found}"))
    }

    fn is(&self, symbol: &str) -> bool {
        matches!(self.peek(), Token::Symbol(s) if *s == symbol)
    }

    fn take(&mut self, symbol: &str) -> bool {
        let found = self.is(symbol);
        self.at += usize::from(found);
        found
    }

    fn expect(&mut self, symbol: &str) -> Result<()> {
        if self.take(symbol) {
            return Ok(());
        }
        self.unexpected(symbol)
    }

    fn take_word(&mut self, word: &str) -> bool {
        let found = matches!(self.peek(), Token::Name(name) if name == word);
        self.at += usize::from(found);
        found
    }

    fn name(&mut self) -> Result<String> {
        match self.peek().clone() {
            Token::Name(name) => {
                self.at += 1;
                Ok(name)
            }
            _ => self.unexpected("a name"),
        }
    }

    fn end_line(&mut self) -> Result<()> {
        match self.peek() {
            Token::Newline => {
                self.at += 1;
                Ok(())
            }
            Token::End => Ok(()),
            _ => self.unexpected("the end of the line"),
        }
    }

    /// Expressions with commas between them, and `close` at the end.
    fn list(&mut self, close: &str) -> Result<Vec<Expr>> {
        let mut out = Vec::new();
        while !self.take(close) {
            out.push(self.expr()?);
            if !self.is(close) {
                self.expect(",")?;
            }
        }
        Ok(out)
    }

    fn element(&mut self) -> Result<Element> {
        let name = self.name()?;
        let entry = Element::NAMES.iter().find(|(n, _)| *n == name);
        Ok(entry.ok_or_else(|| format!("{name} is not a type"))?.1)
    }

    fn shape(&mut self) -> Result<Type> {
        let element = self.element()?;
        self.expect("[")?;
        let shape = self.list("]")?;
        Ok(Type { element, shape })
    }

    fn expr(&mut self) -> Result<Expr> {
        let start = self.binary(0)?;
        if !self.is("..") || self.range_is_open() {
            return Ok(start);
        }
        self.at += 1;
        let span = self.take("+");
        let end = Box::new(self.binary(0)?);
        let start = Box::new(start);
        let kind = match span {
            true => ExprKind::Span(start, end),
            false => ExprKind::Range(start, end),
        };
        Ok(Expr { kind })
    }

    /// Whether nothing comes after the `..` in an index.
    fn range_is_open(&self) -> bool {
        matches!(self.tokens[self.at + 1].0, Token::Symbol("]" | ","))
    }

    fn binary(&mut self, level: usize) -> Result<Expr> {
        let Some(operators) = LEVELS.get(level) else {
            return self.unary();
        };
        let mut left = self.binary(level + 1)?;
        loop {
            let Some(operator) = operators.iter().find(|o| self.is(o)) else {
                return Ok(left);
            };
            self.at += 1;
            let right = Box::new(self.binary(level + 1)?);
            let kind = ExprKind::Binary(operator, Box::new(left), right);
            left = Expr { kind };
        }
    }

    fn unary(&mut self) -> Result<Expr> {
        if self.take("-") {
            let kind = ExprKind::Negative(Box::new(self.unary()?));
            return Ok(Expr { kind });
        }
        let mut value = self.primary()?;
        loop {
            let kind = if self.take("[") {
                let items = self.items()?;
                ExprKind::Index(Box::new(value), items)
            } else if self.take("@") {
                ExprKind::OnChip(Box::new(value), Box::new(self.primary()?))
            } else {
                return Ok(value);
            };
            value = Expr { kind };
        }
    }

    fn items(&mut self) -> Result<Vec<Item>> {
        let mut items = Vec::new();
        while !self.take("]") {
            let item = if self.take(":") {
                Item::All
            } else if self.take("..") {
                Item::To(self.binary(0)?)
            } else {
                let start = self.expr()?;
                match self.take("..") {
                    true => Item::From(start),
                    false => Item::At(start),
                }
            };
            items.push(item);
            if !self.is("]") {
                self.expect(",")?;
            }
        }
        Ok(items)
    }

    fn primary(&mut self) -> Result<Expr> {
        let kind = match self.peek().clone() {
            Token::Int(value) => {
                self.at += 1;
                ExprKind::Int(value)
            }
            Token::Float(value) => {
                self.at += 1;
                ExprKind::Float(value)
            }
            Token::Symbol("(") => {
                self.at += 1;
                let value = self.expr()?;
                self.expect(")")?;
                return Ok(value);
            }
            Token::Symbol("[") => {
                self.at += 1;
                ExprKind::List(self.list("]")?)
            }
            Token::Name(name) => {
                self.at += 1;
                self.named(name)?
            }
            _ => return self.unexpected("a value"),
        };
        Ok(Expr { kind })
    }

    fn named(&mut self, name: String) -> Result<ExprKind> {
        if name == "load" || name == "store" {
            let operands = vec![self.unary()?];
            return self.job(name, operands);
        }
        if name == "bytes" {
            self.expect("(")?;
            let shape = self.shape()?;
            self.expect(")")?;
            return Ok(ExprKind::Bytes(shape));
        }
        if self.is("[") && Element::NAMES.iter().any(|(n, _)| *n == name) {
            self.at -= 1;
            let shape = self.shape()?;
            if self.take_word("of") {
                return Ok(ExprKind::Of(shape, Box::new(self.unary()?)));
            }
            if !self.take_word("at") {
                return self.unexpected("at or of");
            }
            let address = Box::new(self.unary()?);
            let start = match self.take("+") {
                true => Some(Box::new(self.unary()?)),
                false => None,
            };
            return Ok(ExprKind::At(shape, address, start));
        }
        if self.is(".") {
            let op = self.path(name)?;
            self.expect("(")?;
            let operands = self.list(")")?;
            return self.job(op, operands);
        }
        if self.take("(") {
            return Ok(ExprKind::Call(name, self.list(")")?));
        }
        Ok(ExprKind::Name(name))
    }

    /// The rest of a name with dots.
    fn path(&mut self, mut name: String) -> Result<String> {
        while self.take(".") {
            name = format!("{name}.{}", self.name()?);
        }
        Ok(name)
    }

    fn job(&mut self, op: String, operands: Vec<Expr>) -> Result<ExprKind> {
        let mut unit = None;
        if self.take_word("on") {
            let kind = self.name()?;
            self.expect("[")?;
            let index = self.expr()?;
            self.expect("]")?;
            unit = Some((kind, Box::new(index)));
        }
        Ok(ExprKind::Job(Job { op, operands, unit }))
    }

    fn block(&mut self) -> Result<Vec<Stmt>> {
        self.expect("{")?;
        self.end_line()?;
        let mut out = Vec::new();
        while !self.take("}") {
            if *self.peek() == Token::End {
                return self.unexpected("}");
            }
            self.stmt(&mut out)?;
        }
        Ok(out)
    }

    fn domain(&mut self) -> Result<Domain> {
        if !self.take_word("in") {
            return Ok(Domain::Any);
        }
        if self.take("[") {
            return Ok(Domain::List(self.list("]")?));
        }
        let least = Box::new(self.binary(0)?);
        self.expect("..=")?;
        let most = Box::new(self.binary(0)?);
        let step = match self.take_word("step") {
            true => Some(Box::new(self.binary(0)?)),
            false => None,
        };
        Ok(Domain::Range { least, most, step })
    }

    fn defined(&mut self) -> Result<(String, Expr)> {
        let name = self.name()?;
        self.expect("=")?;
        Ok((name, self.expr()?))
    }

    /// An index in brackets after a name, if there is one.
    fn count(&mut self) -> Result<Option<Expr>> {
        if !self.take("[") {
            return Ok(None);
        }
        let count = self.expr()?;
        self.expect("]")?;
        Ok(Some(count))
    }

    fn command(&mut self) -> Result<StmtKind> {
        let name = self.name()?;
        self.expect("=")?;
        let Token::Text(file) = self.next() else {
            return Err("expected the name of a file in quotes".into());
        };
        let definitions = self.definitions()?;
        let mut fixed = Vec::new();
        if self.take_word("fixed") {
            fixed.push(self.name()?);
            while self.take(",") {
                fixed.push(self.name()?);
            }
        }
        Ok(StmtKind::Command {
            name,
            file,
            definitions,
            fixed,
        })
    }

    /// Values for parameters in parentheses, if there are any.
    fn definitions(&mut self) -> Result<Vec<(String, Expr)>> {
        let mut definitions = Vec::new();
        if self.take("(") {
            while !self.take(")") {
                let name = self.name()?;
                // A name without a value has the value of the same name here.
                let value = match self.take("=") {
                    true => self.expr()?,
                    false => Expr {
                        kind: ExprKind::Name(name.clone()),
                    },
                };
                definitions.push((name, value));
                if !self.is(")") {
                    self.expect(",")?;
                }
            }
        }
        Ok(definitions)
    }

    /// Parse one line, or a statement with a block.
    fn stmt(&mut self, out: &mut Vec<Stmt>) -> Result<()> {
        if *self.peek() == Token::Newline {
            self.at += 1;
            return Ok(());
        }
        let line = self.line();
        let start = self.at;
        let word = match self.next() {
            Token::Name(name) => name,
            _ => {
                self.at = start;
                return self.unexpected("a statement");
            }
        };
        let kind = match word.as_str() {
            "param" => {
                let name = self.name()?;
                self.expect("=")?;
                let default = self.binary(0)?;
                let domain = self.domain()?;
                StmtKind::Param {
                    name,
                    default,
                    domain,
                }
            }
            "let" => {
                let (name, value) = self.defined()?;
                StmtKind::Let(name, value)
            }
            "assert" => {
                let test = self.binary(0)?;
                self.expect(",")?;
                match self.next() {
                    Token::Text(text) => StmtKind::Assert(test, text),
                    _ => return Err("expected a text after the test".into()),
                }
            }
            "cores" => StmtKind::Cores(self.binary(0)?),
            "compress" => StmtKind::Compress(self.binary(0)?),
            "early_copy" => StmtKind::EarlyCopy(self.binary(0)?),
            "program_bytes" => StmtKind::ProgramBytes(self.binary(0)?),
            "repeat" => {
                let times = self.binary(0)?;
                if !self.take_word("while") {
                    return self.unexpected("while");
                }
                let flag = self.unary()?;
                StmtKind::Repeat { times, flag }
            }
            "const" => {
                let name = self.name()?;
                self.expect("=")?;
                let function = self.name()?;
                let function = self.path(function)?;
                self.expect("(")?;
                let operands = self.list(")")?;
                StmtKind::Const {
                    name,
                    function,
                    operands,
                }
            }
            "fixed" | "input" | "output"
                if word != "fixed"
                    || matches!(self.peek(), Token::Name(next) if next == "input") =>
            {
                let fixed = word == "fixed" && self.take_word("input");
                let name = self.name()?;
                let index = self.count()?;
                let shape = self.shape()?;
                let input = fixed || word == "input";
                StmtKind::Argument {
                    input,
                    fixed,
                    name,
                    index,
                    shape,
                }
            }
            "include" => match self.next() {
                Token::Text(name) => StmtKind::Include(name),
                _ => return Err("expected the name of a file in quotes".into()),
            },
            // These words can also be the names of tensors.
            "run" if matches!(self.peek(), Token::Name(_)) => self.command()?,
            "stop" if matches!(self.peek(), Token::Name(_)) => StmtKind::Stop(self.name()?),
            "resident" if self.is("{") => StmtKind::Resident(self.block()?),
            "flag" if matches!(self.peek(), Token::Name(_)) => StmtKind::Flag {
                name: self.name()?,
                count: self.count()?,
            },
            "chip" if !self.is("=") && !self.is("[") => StmtKind::Chip(self.binary(0)?),
            "signal" if matches!(self.peek(), Token::Name(_)) => StmtKind::Signal {
                name: self.name()?,
                count: self.count()?,
            },
            "channel" if !self.is("=") && !self.is("[") => {
                let id = self.binary(0)?;
                let body = self.block()?;
                StmtKind::Channel { id, body }
            }
            "post" if matches!(self.peek(), Token::Name(_)) => {
                let signal = self.unary()?;
                self.expect("=")?;
                let value = self.binary(0)?;
                StmtKind::Post { signal, value }
            }
            "await" if matches!(self.peek(), Token::Name(_)) => {
                let signal = self.unary()?;
                self.expect(">=")?;
                let value = self.binary(0)?;
                StmtKind::Await { signal, value }
            }
            "fence" if matches!(self.peek(), Token::Name(_)) => StmtKind::Fence(self.unary()?),
            "segment" => {
                let until = match self.take_word("until") {
                    true => Some(self.unary()?),
                    false => None,
                };
                let body = self.block()?;
                StmtKind::Segment { until, body }
            }
            "when" => {
                let word = self.unary()?;
                let body = self.block()?;
                StmtKind::When { word, body }
            }
            "for" => {
                let name = self.name()?;
                if !self.take_word("in") {
                    return self.unexpected("in");
                }
                let range = self.expr()?;
                let body = self.block()?;
                StmtKind::For { name, range, body }
            }
            "if" => {
                let test = self.binary(0)?;
                let then = self.block()?;
                let mut other = Vec::new();
                if self.take_word("else") {
                    other = self.block()?;
                }
                StmtKind::If { test, then, other }
            }
            "keep" | "buffer" => {
                let keep = word == "keep";
                if !keep || self.take_word("buffer") {
                    let name = self.name()?;
                    let count = self.count()?;
                    let shape = self.shape()?;
                    StmtKind::Buffer {
                        keep,
                        name,
                        count,
                        shape,
                    }
                } else {
                    let (name, value) = self.defined()?;
                    StmtKind::Define { keep, name, value }
                }
            }
            "exchange" => StmtKind::Exchange,
            "def" => {
                let name = self.name()?;
                self.expect("(")?;
                let mut operands = Vec::new();
                while !self.take(")") {
                    operands.push(self.name()?);
                    if !self.is(")") {
                        self.expect(",")?;
                    }
                }
                let body = self.block()?;
                StmtKind::Group {
                    name,
                    operands,
                    body,
                }
            }
            name if self.is("(") => {
                let name = name.into();
                self.expect("(")?;
                let operands = self.list(")")?;
                StmtKind::Run { name, operands }
            }
            _ => {
                self.at = start;
                let target = self.unary()?;
                self.expect("=")?;
                let value = self.expr()?;
                match target.kind {
                    ExprKind::Name(name) => StmtKind::Define {
                        keep: false,
                        name,
                        value,
                    },
                    ExprKind::Index(..) | ExprKind::OnChip(..) => StmtKind::Write { target, value },
                    _ => return Err("only a tensor can receive results".into()),
                }
            }
        };
        out.push(Stmt { line, kind });
        self.end_line()
    }
}

/// Replace the default values of parameters.
fn set_defaults(statements: &mut [Stmt], definitions: Vec<(String, Expr)>) -> Result<()> {
    let mut defined = HashSet::new();
    for (parameter, value) in definitions {
        if !defined.insert(parameter.clone()) {
            return Err(format!("{parameter} is defined more than once"));
        }
        let mut defaults = statements.iter_mut().filter_map(|s| match &mut s.kind {
            StmtKind::Param { name, default, .. } if *name == parameter => Some(default),
            _ => None,
        });
        let default = defaults.next();
        *default.ok_or_else(|| format!("the file has no parameter {parameter}"))? = value;
    }
    Ok(())
}

/// The statements of a file. A kernel starts with its name, and an included file does not. The
/// first line of a kernel can have values for its parameters.
pub fn parse(source: &str, is_kernel: bool) -> Result<(String, Vec<Stmt>)> {
    let mut parser = Parser {
        tokens: tokens(source)?,
        at: 0,
    };
    let mut statements = Vec::new();
    let mut definitions = Vec::new();
    let mut run = |parser: &mut Parser| {
        let mut name = String::new();
        if is_kernel {
            while *parser.peek() == Token::Newline {
                parser.at += 1;
            }
            if !parser.take_word("kernel") {
                return parser.unexpected("kernel");
            }
            name = parser.name()?;
            definitions = parser.definitions()?;
            parser.end_line()?;
        }
        while *parser.peek() != Token::End {
            parser.stmt(&mut statements)?;
        }
        Ok(name)
    };
    let name = run(&mut parser).map_err(|e| format!("line {}: {e}", parser.line()))?;
    set_defaults(&mut statements, definitions)?;
    Ok((name, statements))
}
