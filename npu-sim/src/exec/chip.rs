//! Cores, dispatcher programs and streams.

use super::conv::Conv;
use super::dau;
use super::dram::{add_range, AddressSpace, Dram, KERNEL_MEMORY};
use super::order::{copy_thread, program_thread, stream_thread, Access, Clock, Order, PROGRAMS};
use super::teng::Teng;
use super::transfer::{ocm_range, Fifo, Transfer, BEAT};
use crate::timing::unit::{
    core_job, is_selected, Port, Regs, Select, UnitKind, LANES, LANE_COMPUTE, LANE_LOAD, REG_START,
    UNITS,
};
use crate::timing::{Branches, Costs};
use npu_client::{Memory, ADDRESS_UNIT};
use npu_tinyc::asm::{read_image, CoreImage, Image, Region, CORE_SHARED_MEMORY};
use npu_tinyc::axmodel::{crc32_mpeg2, find_dot_neu_span};
use npu_tinyc::isa::{AddType, Decoded, EuId, Inst, SyncOp};
use npu_tinyc::lz;
use npu_tinyc::regs::{conv_core, dispatcher, sdma_core, unit};
use std::collections::{HashMap, VecDeque};
use std::ops::Range;

const OCM_BYTES: usize = 0x70_0000;
/// A kernel must not use the contents of OCM from before its start. This byte makes NaN in all
/// float types, so a product with 0 does not hide it.
const OCM_POISON: u8 = 0xff;
const GPRS: usize = 64;
/// The first shared sync register of a kernel. The value on a device is not known. It is not 0
/// here, so a kernel that does not use the base from the runtime does not work.
pub const SHARED_BASE: u32 = 0x40;
const SHARED_BASE_GPR: usize = 3;

/// A kernel in DRAM.
pub struct Kernel {
    /// The constants and the shared memory.
    memory: Memory,
    image: Image,
    programs: Vec<Vec<Vec<Decoded>>>,
    /// Physical addresses of the constants and of the shared memory.
    owned: Vec<(String, u64)>,
}

impl Kernel {
    pub fn from_axmodel(axmodel: &[u8]) -> Result<Self, String> {
        let span = find_dot_neu_span(axmodel)?;
        Self::new(&axmodel[span.offset..span.offset + span.len])
    }

    /// Load the `neu` FlatBuffer of a kernel.
    pub fn new(neu: &[u8]) -> Result<Self, String> {
        let image = read_image(neu)?;
        let mut programs = Vec::new();
        for core in &image.cores {
            let mut decoded = Vec::new();
            for program in &core.programs {
                let insts: Result<Vec<_>, _> = program.iter().map(|i| i.decode()).collect();
                decoded.push(insts?);
            }
            programs.push(decoded);
        }
        let mut kernel = Self {
            memory: Memory::starting_at(KERNEL_MEMORY),
            image,
            programs,
            owned: Vec::new(),
        };
        for constant in &kernel.image.constants {
            let bytes = constant.bytes.len() as u64;
            let (address, _) = kernel.memory.alloc(bytes, ADDRESS_UNIT, false)?;
            kernel.owned.push((constant.name.clone(), address));
            kernel.memory.write(address, &constant.bytes)?;
        }
        for region in &kernel.image.shared {
            if region.name != CORE_SHARED_MEMORY {
                let (address, _) = kernel.memory.alloc(region.bytes, ADDRESS_UNIT, false)?;
                kernel.owned.push((region.name.clone(), address));
            }
        }
        Ok(kernel)
    }

    pub fn name(&self) -> &str {
        &self.image.name
    }

    /// The input tensors and the byte offsets of all tensors.
    pub fn inputs(&self) -> &[Region] {
        &self.image.inputs
    }

    pub fn outputs(&self) -> &[Region] {
        &self.image.outputs
    }

    /// The table of DRAM pointers at OCM address 0.
    fn pointer_table(&self, core: &CoreImage, arguments: &[u64]) -> Result<Vec<u8>, String> {
        let regions = self.inputs().iter().chain(self.outputs());
        let mut addresses = HashMap::new();
        for (region, &address) in regions.zip(arguments) {
            addresses.insert(region.name.as_str(), address);
        }
        for (name, address) in &self.owned {
            addresses.insert(name, *address);
        }
        let mut table = Vec::new();
        for name in &core.pointers {
            let value = match addresses.get(name.as_str()) {
                Some(address) => address / ADDRESS_UNIT,
                None if name == CORE_SHARED_MEMORY => u64::from(SHARED_BASE),
                None => return Err(format!("the kernel uses unknown memory {name}")),
            };
            table.extend(value.to_le_bytes());
        }
        Ok(table)
    }
}

pub type SyncRegisters = HashMap<u32, u16>;

/// State of the chip that stays between kernels.
#[derive(Default)]
pub struct Chip {
    shared: SyncRegisters,
}

impl Chip {
    /// Run a kernel to its end. `arguments` has the physical address of each input, then of each
    /// output, in `tensors`. Gives the branches that the kernel took.
    pub fn run(
        &mut self,
        kernel: &Kernel,
        arguments: &[u64],
        tensors: &mut dyn Dram,
    ) -> Result<Branches, String> {
        let mut launch = Launch::new(kernel, arguments, tensors)?;
        while !launch.is_done() {
            if !launch.step(&mut self.shared, tensors)? {
                return Err(format!("the kernel never ends: {}", launch.stops()));
            }
        }
        Ok(launch.branches())
    }
}

/// A kernel that runs on the cores of a chip.
pub struct Launch<'a> {
    kernel: &'a Kernel,
    cores: Vec<Core<'a>>,
}

impl<'a> Launch<'a> {
    pub fn new(
        kernel: &'a Kernel,
        arguments: &[u64],
        tensors: &mut dyn Dram,
    ) -> Result<Self, String> {
        let regions = || kernel.inputs().iter().chain(kernel.outputs());
        if regions().count() != arguments.len() {
            return Err(format!(
                "{} arguments for {}",
                arguments.len(),
                kernel.name()
            ));
        }
        for (region, &address) in regions().zip(arguments) {
            if address == 0 || !address.is_multiple_of(ADDRESS_UNIT) {
                return Err(format!("{} is at {address:#x}", region.name));
            }
            let found = tensors.check(address, region.bytes);
            found.map_err(|e| format!("{}: {e}", region.name))?;
        }
        let mut cores = Vec::new();
        for (image, programs) in kernel.image.cores.iter().zip(&kernel.programs) {
            if programs.len() > PROGRAMS {
                return Err(format!("a core has more than {PROGRAMS} programs"));
            }
            let table = kernel.pointer_table(image, arguments)?;
            let mut ocm = vec![OCM_POISON; OCM_BYTES];
            ocm[..table.len()].copy_from_slice(&table);
            cores.push(Core {
                code: &image.code,
                gprs: first_gprs(),
                ocm,
                order: Order::new(OCM_BYTES, table.len()),
                sync: SyncRegisters::new(),
                programs: programs.iter().map(|p| Dispatcher::new(p)).collect(),
            });
        }
        Ok(Self { kernel, cores })
    }

    pub fn is_done(&self) -> bool {
        self.cores.iter().all(Core::is_done)
    }

    /// The branches of each program until now.
    pub fn branches(self) -> Branches {
        let programs = |core: Core| core.programs.into_iter().map(|p| p.branches).collect();
        self.cores.into_iter().map(programs).collect()
    }

    /// Run each core until it must wait. Gives false if no core can continue.
    pub fn step(
        &mut self,
        shared: &mut SyncRegisters,
        tensors: &mut dyn Dram,
    ) -> Result<bool, String> {
        let mut memory = AddressSpace {
            kernel: &self.kernel.memory,
            tensors,
        };
        let mut progress = false;
        for (index, core) in self.cores.iter_mut().enumerate() {
            let step = core.step(shared, &mut memory);
            progress |= step.map_err(|e| format!("core {index} {e}"))?;
        }
        Ok(progress)
    }

    /// The instructions at which the cores wait.
    pub fn stops(&self) -> String {
        let mut stops = Vec::new();
        for (index, core) in self.cores.iter().enumerate() {
            core.describe_stop(index, &mut stops);
        }
        stops.join("; ")
    }
}

struct Core<'a> {
    code: &'a [u8],
    /// The programs of a core use the same registers.
    gprs: Gprs,
    ocm: Vec<u8>,
    order: Order,
    sync: SyncRegisters,
    programs: Vec<Dispatcher<'a>>,
}

/// What a stream can use outside of its unit.
struct Outside<'a, 'm> {
    ocm: &'a mut [u8],
    order: &'a mut Order,
    sync: &'a mut SyncRegisters,
    shared: &'a mut SyncRegisters,
    memory: &'a mut AddressSpace<'m>,
}

impl Core<'_> {
    fn is_done(&self) -> bool {
        self.programs.iter().all(|p| p.state == State::Exited)
    }

    fn step(
        &mut self,
        shared: &mut SyncRegisters,
        memory: &mut AddressSpace,
    ) -> Result<bool, String> {
        let stopped = |p: &Dispatcher| matches!(p.state, State::Barrier | State::Exited);
        let mut progress = false;
        if self.programs.iter().all(stopped) {
            for program in &mut self.programs {
                if program.state == State::Barrier {
                    program.state = State::Running;
                    progress = true;
                }
            }
            for index in 0..self.programs.len() {
                for other in 0..self.programs.len() {
                    self.order
                        .follow(program_thread(index), program_thread(other));
                }
            }
        }
        let mut outside = Outside {
            ocm: &mut self.ocm,
            order: &mut self.order,
            sync: &mut self.sync,
            shared,
            memory,
        };
        for (index, program) in self.programs.iter_mut().enumerate() {
            let step = program.run(index, self.code, &mut self.gprs, &mut outside);
            progress |= step.map_err(|e| format!("program {index} at {}: {e}", program.pc))?;
            for (eu, unit) in &mut program.units {
                let step = unit.step(&mut outside);
                progress |= step.map_err(|e| format!("{}: {e}", eu_name(*eu)))?;
            }
        }
        Ok(progress)
    }

    fn describe_stop(&self, core: usize, out: &mut Vec<String>) {
        for (index, program) in self.programs.iter().enumerate() {
            if program.state != State::Exited {
                let (pc, inst) = (program.pc, program.insts.get(program.pc));
                out.push(format!(
                    "core {core} program {index} waits at {pc}: {inst:?}"
                ));
            }
            for (eu, unit) in &program.units {
                for (slot, stream) in unit.streams.iter().enumerate() {
                    if let Some(inst) = stream.queue.front() {
                        let name = eu_name(*eu);
                        out.push(format!(
                            "core {core} {name} stream {slot} waits at {inst:?}"
                        ));
                    }
                }
            }
        }
    }
}

pub fn eu_name(eu: u8) -> &'static str {
    EuId::from_index(eu).map_or("unknown unit", EuId::name)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Running,
    Barrier,
    Exited,
}

type Gprs = [Option<u32>; GPRS];

/// The registers that the runtime sets before a kernel starts.
fn first_gprs() -> Gprs {
    const ZERO_GPR: usize = 63;
    let mut gprs = [None; GPRS];
    // The OCM base and the address of the microcode are 0 here.
    gprs[..SHARED_BASE_GPR].fill(Some(0));
    gprs[SHARED_BASE_GPR] = Some(SHARED_BASE);
    gprs[ZERO_GPR] = Some(0);
    gprs
}

fn gpr(gprs: &Gprs, index: u8) -> Result<u32, String> {
    let value = gprs.get(index as usize).copied().flatten();
    value.ok_or_else(|| format!("register r{index} has no value"))
}

fn add(gprs: &mut Gprs, kind: u8, x: u8, y: u8, imm: u32) -> Result<(), String> {
    const SET_IMM: u8 = AddType::SetImm as u8;
    const ADD_IMM: u8 = AddType::AddImm as u8;
    const SET_GPR_AND_IMM: u8 = AddType::SetGprAndImm as u8;
    const ADD_GPR: u8 = AddType::AddGpr as u8;
    let value = match kind {
        SET_IMM => imm,
        ADD_IMM => gpr(gprs, x)?.wrapping_add(imm),
        SET_GPR_AND_IMM => gpr(gprs, y)?.wrapping_add(imm),
        ADD_GPR => gpr(gprs, x)?.wrapping_add(gpr(gprs, y)?),
        _ => return Err(format!("ADD type {kind} is not supported")),
    };
    gprs[x as usize] = Some(value);
    Ok(())
}

fn load(
    gprs: &mut Gprs,
    thread: usize,
    outside: &mut Outside,
    (first, base): (u8, u8),
    count_m1: u8,
    offset_4b: u32,
) -> Result<(), String> {
    let start = gpr(gprs, base)?.wrapping_add(offset_4b.wrapping_mul(4));
    let range = ocm_range(outside.ocm, start, 4 * (count_m1 as usize + 1))?;
    outside.order.tick(thread)?;
    outside.order.access(thread, Access::Read, &range)?;
    for (index, word) in outside.ocm[range].chunks_exact(4).enumerate() {
        let value = u32::from_le_bytes(word.try_into().expect("4 bytes"));
        let slot = gprs.get_mut(first as usize + index);
        *slot.ok_or("LDM writes too many registers")? = Some(value);
    }
    Ok(())
}

/// Do a SYNC. Gives false if it must wait.
fn sync(op: &SyncOp, gprs: &Gprs, thread: usize, outside: &mut Outside) -> Result<bool, String> {
    if op.value_from_gpr {
        return Err("SYNC with a value from a register is not supported".into());
    }
    let (registers, base) = match (op.group == SyncOp::SHARED_GROUP, op.addr_base_gpr) {
        (false, 0) => (&mut *outside.sync, 0),
        (true, base) if base != 0 => (&mut *outside.shared, gpr(gprs, base)?),
        _ => return Err("SYNC with this base register is not supported".into()),
    };
    let register = base + u32::from(op.reg);
    let is_shared = op.group == SyncOp::SHARED_GROUP;
    if op.wait {
        let done = registers.get(&register).is_some_and(|&now| now >= op.value);
        match (done, is_shared) {
            (false, _) => {}
            // Another core can wait for any program of this core.
            (true, true) => outside.order.follow_all(thread),
            (true, false) => outside.order.awaited(thread, register, op.value),
        }
        return Ok(done);
    }
    registers.insert(register, op.value);
    if !is_shared {
        outside.order.post(thread, register, op.value);
    }
    Ok(true)
}

struct Dispatcher<'a> {
    insts: &'a [Decoded],
    pc: usize,
    state: State,
    /// Registers of the dispatcher and of the units.
    regs: HashMap<(u8, u8), u32>,
    /// The last bytes that the microcode decompressor wrote.
    history: Vec<u8>,
    units: Vec<(u8, Unit)>,
    /// Whether each BRANCHZ and JUMP went to its target.
    branches: Vec<bool>,
}

impl<'a> Dispatcher<'a> {
    fn new(insts: &'a [Decoded]) -> Self {
        Self {
            insts,
            pc: 0,
            state: State::Running,
            regs: HashMap::new(),
            history: Vec::new(),
            units: Vec::new(),
            branches: Vec::new(),
        }
    }

    /// Run until the program must wait. Gives whether it ran an instruction.
    fn run(
        &mut self,
        index: usize,
        code: &[u8],
        gprs: &mut Gprs,
        outside: &mut Outside,
    ) -> Result<bool, String> {
        let thread = program_thread(index);
        let mut progress = false;
        while self.state == State::Running {
            let inst = *self.insts.get(self.pc).ok_or("the program has no EXIT")?;
            let mut next = self.pc + 1;
            match inst {
                Decoded::Nop
                | Decoded::Interrupt
                | Decoded::WaitAuth { .. }
                | Decoded::Sleep { .. } => {}
                Decoded::Wait { disable } => {
                    const IGNORE_UNITS: u8 = 1;
                    const IGNORE_COPY: u8 = 2;
                    let idle = self.units.iter().all(|(_, unit)| unit.is_idle());
                    if disable & IGNORE_UNITS == 0 && !idle {
                        return Ok(progress);
                    }
                    if disable & IGNORE_COPY == 0 {
                        outside.order.follow(thread, copy_thread(index));
                    }
                    if disable & IGNORE_UNITS == 0 {
                        for (eu, unit) in &self.units {
                            for slot in 0..unit.streams.len() {
                                outside.order.follow(thread, stream_thread(*eu, slot));
                            }
                        }
                    }
                }
                Decoded::Barrier => self.state = State::Barrier,
                Decoded::Exit => self.state = State::Exited,
                Decoded::Add {
                    kind,
                    gpr_x,
                    gpr_y,
                    imm,
                } => add(gprs, kind, gpr_x, gpr_y, imm)?,
                Decoded::Mv {
                    eu,
                    gpr_start,
                    addr,
                    count_m1,
                    wr_en: u32::MAX,
                } => {
                    for i in 0..=count_m1 {
                        let value = gpr(gprs, gpr_start + i)?;
                        self.regs.insert((eu, addr + i), value);
                    }
                }
                Decoded::Ldi { eu, addr, value } => {
                    self.regs.insert((eu, addr), value);
                    if (eu, addr) == (0, dispatcher::IDMA_START) {
                        let range = self.copy_microcode(code, outside.ocm)?;
                        let copy = copy_thread(index);
                        outside.order.follow(copy, thread);
                        outside.order.tick(copy)?;
                        outside.order.access(copy, Access::Write, &range)?;
                    } else if eu != 0 && addr == unit::DOORBELL {
                        // A stream reads its microcode until it ends.
                        for (slot, range) in self.start_streams(eu, value, outside.ocm)? {
                            let stream = stream_thread(eu, slot);
                            outside.order.follow(stream, thread);
                            outside.order.tick(stream)?;
                            outside.order.access(stream, Access::Read, &range)?;
                        }
                    }
                }
                Decoded::Ldm {
                    gpr_start,
                    base_gpr,
                    count_m1,
                    offset_4b,
                    wr_start_en: false,
                    ..
                } => {
                    let registers = (gpr_start, base_gpr);
                    load(gprs, thread, outside, registers, count_m1, offset_4b)?;
                }
                Decoded::Sync(op) => {
                    if !sync(&op, gprs, thread, outside)? {
                        return Ok(progress);
                    }
                }
                Decoded::BranchZ { gpr: index, imm } => {
                    let taken = gpr(gprs, index)? == 0;
                    self.branches.push(taken);
                    if taken {
                        next = self.pc + imm as usize;
                    }
                }
                Decoded::Jump {
                    gpr: index,
                    proc_addr_type: false,
                    inc_dec,
                    imm,
                } if gpr(gprs, index)? == 0 => {
                    let target = match inc_dec {
                        true => self.pc.checked_add(imm as usize),
                        false => self.pc.checked_sub(imm as usize),
                    };
                    next = target.ok_or("a jump goes out of the program")?;
                    self.branches.push(true);
                }
                other => return Err(format!("{other:?} is not supported")),
            }
            self.pc = next;
            progress = true;
        }
        Ok(progress)
    }

    fn reg(&self, eu: u8, addr: u8) -> Result<u32, String> {
        let value = self.regs.get(&(eu, addr)).copied();
        value.ok_or_else(|| format!("register {addr:#x} of {} has no value", eu_name(eu)))
    }

    /// Decompress microcode from DRAM to OCM. Gives its place.
    fn copy_microcode(&mut self, code: &[u8], ocm: &mut [u8]) -> Result<Range<usize>, String> {
        let reg = |addr| self.reg(0, addr);
        for base in [
            dispatcher::IDMA_SRC_BASE_LO,
            dispatcher::IDMA_SRC_BASE_HI,
            dispatcher::IDMA_DST_BASE,
        ] {
            if reg(base)? != 0 {
                return Err("the microcode copy does not use the bases from the runtime".into());
            }
        }
        if reg(dispatcher::IDMA_LZ)? != 1 {
            return Err("a copy of microcode that is not compressed is not supported".into());
        }
        let start = reg(dispatcher::IDMA_SRC)? as usize;
        let bytes = reg(dispatcher::IDMA_PACKED_LEN_M1)? as usize + 1;
        let packed = code.get(start..start + bytes);
        let packed = packed.ok_or("the microcode is out of the kernel")?;
        check_matches(packed)?;
        let mut padded = packed.to_vec();
        padded.resize(bytes.next_multiple_of(8), 0);
        if crc32_mpeg2(&padded) != reg(dispatcher::IDMA_PACKED_CRC)? {
            return Err("the compressed microcode has an incorrect CRC".into());
        }
        let raw = lz::decompress(packed, &self.history)?;
        if raw.len() != reg(dispatcher::IDMA_RAW_LEN_M1)? as usize + 1
            || crc32_mpeg2(&raw) != reg(dispatcher::IDMA_RAW_CRC)?
        {
            return Err("the microcode has an incorrect length or CRC".into());
        }
        let range = ocm_range(ocm, reg(dispatcher::IDMA_DST)?, raw.len())?;
        ocm[range.clone()].copy_from_slice(&raw);
        self.history.extend_from_slice(&raw);
        let excess = self.history.len().saturating_sub(lz::WINDOW);
        self.history.drain(..excess);
        Ok(range)
    }

    /// Queue the code of the streams that the doorbell bits select. Gives the place of each code.
    fn start_streams(
        &mut self,
        eu: u8,
        doorbell: u32,
        ocm: &[u8],
    ) -> Result<Vec<(usize, Range<usize>)>, String> {
        const FIFO_REGS: u8 = unit::FIFO1_ADDRESS - unit::FIFO0_ADDRESS;
        const LINE: u32 = 32;
        let base = self.reg(eu, unit::OCM_BASE)?;
        let mut started = Vec::new();
        let mut places = Vec::new();
        for slot in (0..32u8).filter(|slot| doorbell & (1 << slot) != 0) {
            let fifo = unit::FIFO0_ADDRESS + FIFO_REGS * slot;
            let address = self.reg(eu, fifo)?.wrapping_mul(LINE);
            let bytes = (self.reg(eu, fifo + 1)? + 1) * LINE;
            let range = ocm_range(ocm, address, bytes as usize)?;
            let mut insts = Vec::new();
            for word in ocm[range.clone()].chunks_exact(8) {
                insts.push(Inst(u64::from_le_bytes(word.try_into().expect("8 bytes"))).decode()?);
            }
            started.push((slot as usize, insts));
            places.push((slot as usize, range));
        }
        let known = self.units.iter().position(|(index, _)| *index == eu);
        let index = match known {
            Some(index) => index,
            None if (eu as usize) < UNITS => {
                self.units
                    .push((eu, Unit::new(eu, UnitKind::of(EuId::from_index(eu)?)?)));
                self.units.len() - 1
            }
            None => return Err(format!("there is no unit {eu}")),
        };
        let unit = &mut self.units[index].1;
        unit.gprs[0] = Some(base);
        unit.gprs[1] = Some(0);
        for (slot, insts) in started {
            let stream = unit.streams.get_mut(slot);
            let stream = stream.ok_or_else(|| format!("{} has no stream {slot}", eu_name(eu)))?;
            stream.queue.extend(insts);
        }
        Ok(places)
    }
}

/// The decompressor can read its window before the last bytes are there. Then the data is
/// incorrect, and the device gives no error.
fn check_matches(packed: &[u8]) -> Result<(), String> {
    const MIN_DISTANCE: usize = 13;
    let mut at = 0;
    while let Some(&op) = packed.get(at) {
        if op < 0x80 {
            at += 2 + op as usize;
            continue;
        }
        let high = packed.get(at + 1).ok_or("the microcode ends in a match")?;
        let distance = (*high as usize) << 2 | (op >> 5 & 3) as usize;
        if distance < MIN_DISTANCE {
            return Err(format!(
                "the microcode has a match with a distance of {distance}, which the device \
                 does not decompress correctly"
            ));
        }
        at += if op & 0x1f == 0x1f { 3 } else { 2 };
    }
    Ok(())
}

struct Stream {
    port: Port,
    queue: VecDeque<Decoded>,
    regs: Regs,
    /// Data between the stream and the core of the unit.
    data: Fifo,
    writes: VecDeque<Transfer>,
    /// Transfers that get their addresses from the core of the unit.
    selected: usize,
}

/// A job of the core of a unit.
struct Job {
    start: u32,
    regs: Regs,
    /// Stream, bytes, and the data until now.
    reads: Vec<(usize, usize, Vec<u8>)>,
    write: Option<(usize, usize)>,
    /// The accesses that come before the job.
    after: Clock,
}

enum Values {
    Conv(Conv),
    Teng(Teng),
    Sdma,
    Dau,
}

struct Unit {
    kind: UnitKind,
    /// All streams of a unit use the same registers.
    gprs: Gprs,
    streams: Vec<Stream>,
    lanes: [VecDeque<Job>; LANES],
    values: Values,
    eu: u8,
    /// The accesses of the jobs that are complete.
    done: Clock,
}

impl Unit {
    fn new(eu: u8, kind: UnitKind) -> Self {
        let streams = kind.streams().iter().map(|(_, port)| Stream {
            port: *port,
            queue: VecDeque::new(),
            regs: Regs([None; 256]),
            data: Fifo::default(),
            writes: VecDeque::new(),
            selected: 0,
        });
        Self {
            kind,
            gprs: [None; GPRS],
            streams: streams.collect(),
            lanes: Default::default(),
            values: match kind {
                UnitKind::Conv => Values::Conv(Conv::default()),
                UnitKind::Teng => Values::Teng(Teng::default()),
                UnitKind::Sdma => Values::Sdma,
                UnitKind::Dau => Values::Dau,
            },
            eu,
            done: Clock::new(),
        }
    }

    fn is_idle(&self) -> bool {
        let idle = |s: &Stream| {
            s.queue.is_empty() && s.data.len() == 0 && s.writes.is_empty() && s.selected == 0
        };
        self.lanes.iter().all(VecDeque::is_empty) && self.streams.iter().all(idle)
    }

    fn step(&mut self, outside: &mut Outside) -> Result<bool, String> {
        let mut progress = false;
        for index in 0..self.streams.len() {
            let step = self.run_stream(index, outside);
            progress |= step.map_err(|e| format!("stream {index}: {e}"))?;
        }
        for lane in 0..LANES {
            progress |= self.run_job(lane, outside)?;
        }
        for (slot, stream) in self.streams.iter_mut().enumerate() {
            while let Some(write) = stream.writes.front_mut() {
                let order = (&mut *outside.order, stream_thread(self.eu, slot));
                progress |= write.write(outside.ocm, order, outside.memory, &mut stream.data)?;
                if !write.is_done() {
                    break;
                }
                stream.writes.pop_front();
            }
        }
        Ok(progress)
    }

    /// Whether a WAIT of a stream can complete.
    fn wait_is_done(&self, index: usize) -> Result<bool, String> {
        const IGNORE_LOAD: u32 = 1;
        const IGNORE_COMPUTE: u32 = 2;
        let stream = &self.streams[index];
        if stream.port != Port::Core {
            // A read is complete at its start. Data without a write is for a later transfer.
            return Ok(stream.writes.is_empty() && stream.selected == 0);
        }
        let ignored = match self.kind {
            UnitKind::Conv => stream.regs.get(conv_core::IDLE_MASK)?,
            _ => 0,
        };
        Ok(
            (ignored & IGNORE_LOAD != 0 || self.lanes[LANE_LOAD].is_empty())
                && (ignored & IGNORE_COMPUTE != 0 || self.lanes[LANE_COMPUTE].is_empty()),
        )
    }

    /// Run a stream until it must wait.
    fn run_stream(&mut self, index: usize, outside: &mut Outside) -> Result<bool, String> {
        let thread = stream_thread(self.eu, index);
        let mut progress = false;
        while let Some(&inst) = self.streams[index].queue.front() {
            match inst {
                Decoded::Nop | Decoded::Sleep { .. } => {}
                Decoded::Ldi { eu: 0, addr, value } => {
                    self.streams[index].regs.0[addr as usize] = Some(value);
                    if addr == REG_START {
                        self.start(index, value, outside)?;
                    }
                }
                Decoded::Mv {
                    eu: 0,
                    gpr_start,
                    addr,
                    count_m1,
                    wr_en: u32::MAX,
                } if addr != REG_START => {
                    for i in 0..=count_m1 {
                        let value = gpr(&self.gprs, gpr_start + i)?;
                        self.streams[index].regs.0[(addr + i) as usize] = Some(value);
                    }
                }
                Decoded::Add {
                    kind,
                    gpr_x,
                    gpr_y,
                    imm,
                } => add(&mut self.gprs, kind, gpr_x, gpr_y, imm)?,
                Decoded::Ldm {
                    gpr_start,
                    base_gpr,
                    count_m1,
                    offset_4b,
                    wr_start_en: false,
                    ..
                } => {
                    let registers = (gpr_start, base_gpr);
                    load(
                        &mut self.gprs,
                        thread,
                        outside,
                        registers,
                        count_m1,
                        offset_4b,
                    )?;
                }
                Decoded::Sync(op) => {
                    if !sync(&op, &self.gprs, thread, outside)? {
                        return Ok(progress);
                    }
                }
                Decoded::Wait { disable: 0 } => {
                    if !self.wait_is_done(index)? {
                        return Ok(progress);
                    }
                    if self.streams[index].port == Port::Core {
                        outside.order.clock(thread).join(&self.done);
                    }
                }
                other => return Err(format!("{other:?} is not supported")),
            }
            self.streams[index].queue.pop_front();
            progress = true;
        }
        Ok(progress)
    }

    fn start(&mut self, index: usize, value: u32, outside: &mut Outside) -> Result<(), String> {
        let thread = stream_thread(self.eu, index);
        let stream = &mut self.streams[index];
        if stream.port != Port::Core && is_selected(stream.port, value, &stream.regs)? {
            stream.selected += 1;
            return Ok(());
        }
        match stream.port {
            Port::ReadOcm | Port::ReadSystem => {
                let transfer = Transfer::new(stream.port, &stream.regs)?;
                let order = (&mut *outside.order, thread);
                transfer.read(outside.ocm, order, outside.memory, &mut stream.data)?;
            }
            Port::WriteOcm | Port::WriteSystem => {
                let transfer = Transfer::new(stream.port, &stream.regs)?;
                stream.writes.push_back(transfer);
            }
            Port::Core => {
                let regs = stream.regs.clone();
                let job = core_job(self.kind, value, &regs, &Costs::MAIX2027)?;
                let (mut reads, mut write) = (Vec::new(), None);
                for (slot, beats) in job.ports {
                    let bytes = beats as usize * BEAT;
                    match self.streams[slot].port {
                        Port::ReadOcm | Port::ReadSystem => reads.push((slot, bytes, Vec::new())),
                        Port::WriteOcm | Port::WriteSystem => write = Some((slot, bytes)),
                        Port::Core => return Err("a job uses its own stream as a port".into()),
                    }
                }
                self.lanes[job.lane].push_back(Job {
                    start: value,
                    regs,
                    reads,
                    write,
                    after: outside.order.clock(thread).clone(),
                });
            }
        }
        Ok(())
    }

    /// Give data to the first job of a lane, and run the job if it has all of its data.
    fn run_job(&mut self, lane: usize, outside: &mut Outside) -> Result<bool, String> {
        let Some(job) = self.lanes[lane].front_mut() else {
            return Ok(false);
        };
        let mut progress = false;
        let mut ready = true;
        for (slot, bytes, data) in &mut job.reads {
            let fifo = &mut self.streams[*slot].data;
            let count = fifo.len().min(*bytes - data.len());
            data.extend_from_slice(fifo.take(count, &mut job.after));
            progress |= count > 0;
            ready &= data.len() == *bytes;
        }
        let selects = match self.kind {
            UnitKind::Sdma => Select::from_flags(job.regs.get(sdma_core::FLAGS)?),
            _ => None,
        };
        let mut system = None;
        if let Some(select) = selects {
            let port = match select {
                Select::Gather => Port::ReadSystem,
                Select::Scatter => Port::WriteSystem,
            };
            let selected = |s: &Stream| s.port == port && s.selected > 0;
            match self.streams.iter().position(selected) {
                Some(slot) if ready => {
                    self.streams[slot].selected -= 1;
                    let stream = stream_thread(self.eu, slot);
                    outside.order.clock(stream).join(&job.after);
                    outside.order.tick(stream)?;
                    system = Some(stream);
                }
                _ => return Ok(progress),
            }
        }
        if !ready {
            return Ok(progress);
        }
        let Some(job) = self.lanes[lane].pop_front() else {
            return Ok(progress);
        };
        // A product uses the weights of the loads before it.
        self.done.join(&job.after);
        let mut inputs: [Vec<u8>; 3] = Default::default();
        for (slot, _, data) in job.reads {
            inputs[slot] = data;
        }
        let output = match &mut self.values {
            Values::Conv(conv) if lane == LANE_LOAD => {
                let [_, _, loaded] = inputs;
                conv.load(&job.regs, loaded).map(|()| Vec::new())
            }
            Values::Conv(conv) => conv.compute(&job.regs, &inputs[0], &inputs[1]),
            Values::Teng(teng) => teng.run(&job.regs, &inputs),
            Values::Sdma => match selects {
                Some(select) => {
                    let stream = system.ok_or("no stream has the selected rows")?;
                    let order = (&mut *outside.order, stream);
                    copy_rows(select, &job.regs, &inputs, order, outside.memory)
                }
                None => copy(&job.regs, inputs),
            },
            Values::Dau => dau::run(&job.regs, &inputs[0]),
        };
        let output = output.map_err(|e| format!("job with start value {}: {e}", job.start))?;
        let expected = job.write.map_or(0, |(_, bytes)| bytes);
        if output.len() != expected {
            return Err(format!(
                "a job makes {} bytes, but its registers give {expected}",
                output.len()
            ));
        }
        if let Some((slot, _)) = job.write {
            self.streams[slot].data.push(&output);
            self.streams[slot].data.made_after(&self.done);
        }
        Ok(true)
    }
}

/// Load or store the rows of a DRAM tensor that a list selects.
fn copy_rows(
    select: Select,
    regs: &Regs,
    [from_system, from_ocm, _]: &[Vec<u8>; 3],
    checked: (&mut Order, usize),
    memory: &mut AddressSpace,
) -> Result<Vec<u8>, String> {
    use npu_tinyc::regs::sdma_core::*;
    const FROM_DRAM: u32 = 1 << 24;
    let (order, data) = match select {
        Select::Gather => (from_ocm, None),
        Select::Scatter => (from_system, Some(from_ocm)),
    };
    let row = regs.get(ROW_BYTES_M1)?;
    let gathers = select == Select::Gather;
    if (row & FROM_DRAM != 0) != gathers {
        return Err("the core does not get its rows from the correct side".into());
    }
    let row = u64::from(row & !FROM_DRAM) + 1;
    let last = regs.get(LINES_M1)?;
    for (register, value) in [
        (CRC, 0),
        (LINE_STRIDE, 0),
        (PADDING, 0),
        (INDEX_MIN, 0),
        (LINE_MIN, 0),
        (LINE_MAX, last),
    ] {
        let set = regs.get(register)?;
        if set != value {
            return Err(format!(
                "register {register:#x} is {set:#x}, not {value:#x}"
            ));
        }
    }
    let base = (u64::from(regs.get(ROWS_BASE_HI)?) << 32) | u64::from(regs.get(ROWS_BASE_LO)?);
    let first = base.wrapping_mul(ADDRESS_UNIT) + u64::from(regs.get(ROWS_ADDRESS)?);
    // The stride has a sign.
    let (stride, most) = (regs.get(INDEX_STRIDE)? as i32, regs.get(INDEX_MAX)?);
    let mut ranges = Vec::new();
    for index in order.chunks_exact(4).take(last as usize + 1) {
        let index = u32::from_le_bytes([index[0], index[1], index[2], index[3]]);
        if index > most {
            return Err(format!("row {index} is not in the {} rows", most + 1));
        }
        let address = first.wrapping_add_signed(i64::from(index) * i64::from(stride));
        add_range(&mut ranges, address, row);
    }
    match data {
        None => memory.load(checked, ranges),
        Some(data) => memory
            .store(checked, ranges, data.clone())
            .map(|()| Vec::new()),
    }
}

/// A job of an SDMA core.
fn copy(regs: &Regs, [from_dram, from_ocm, _]: [Vec<u8>; 3]) -> Result<Vec<u8>, String> {
    use npu_tinyc::regs::sdma_core::{CRC, FLAGS};
    const FROM_OCM: u32 = 1;
    const FROM_DRAM: u32 = 2;
    if regs.get(CRC)? != 0 {
        return Err("a CRC of SDMA data is not known".into());
    }
    match regs.get(FLAGS)? {
        FROM_OCM => Ok(from_ocm),
        FROM_DRAM => Ok(from_dram),
        flags => Err(format!("the SDMA mode {flags:#x} is not known")),
    }
}
