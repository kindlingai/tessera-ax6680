//! Event-driven run of all cores of one kernel.

use super::cost::{Costs, BEAT_BYTES};
use super::dram::{Dram, DramTransfer};
use super::stream::{check_sync, Action, Gprs, Local, Ocm, Stream};
use super::unit::{
    core_job, dram_transfer, is_selected, transfer_beats, uses_dram, Job, Port, Regs, UnitKind,
    LANES, LANE_COMPUTE, LANE_LOAD, SLOTS, UNITS,
};
use super::Branches;
use npu_tinyc::asm::{self, module_programs, Module};
use npu_tinyc::axmodel::{core_programs, count_buffers, find_core_streams, has_link_programs};
use npu_tinyc::isa::{AddType, Decoded, EuId, Inst, SyncOp};
use npu_tinyc::regs::{conv_core, unit};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::sync::Arc;

/// Predicted time of one kernel.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    /// Time that a caller measures: the launch, then the run to the exit of the last core.
    pub total: f64,
    pub launch: f64,
    pub core_cycles: Vec<f64>,
    /// Largest busy time of one unit of each kind.
    pub unit_busy: BTreeMap<UnitKind, f64>,
    /// Largest time that one dispatcher spends in microcode copies.
    pub idma_busy: f64,
    pub dram_bytes: f64,
    pub dram_busy: f64,
}

/// Stream of an SDMA unit that loads the rows of a list.
const SELECTED_ROWS_STREAM: usize = 0;
/// The compiler keeps 0 in this register, so a branch on it always occurs.
const ZERO_GPR: u8 = 63;

/// OCM address and contents of a microcode copy.
type Microcode = (usize, Arc<[u8]>);

/// Instructions of one dispatcher program and the microcode that it copies to OCM.
#[derive(Clone, Debug, Default)]
struct Source {
    insts: Arc<Vec<Decoded>>,
    /// By the index of the instruction that starts the copy.
    copies: Arc<HashMap<usize, Microcode>>,
    /// The branches of a run that are not done. Without a run, the model selects the path.
    branches: Option<VecDeque<bool>>,
}

/// Position of a stream or lane in the chip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct At {
    core: usize,
    program: usize,
    eu: usize,
    index: usize,
}

#[derive(Clone, Copy, Debug)]
enum Event {
    Dispatcher {
        core: usize,
        program: usize,
    },
    IdmaDone {
        core: usize,
        program: usize,
        copy: usize,
    },
    Stream(At),
    /// The active job of a lane finished its current part.
    Part(At),
    DramStart(At, DramTransfer),
    /// SDMA starts to give the data of a store to the DRAM.
    StoreStart(At, DramTransfer),
    /// All data of a store is out of OCM.
    StoreSent(At),
    DramDone(u64),
}

#[derive(Clone)]
struct Timed {
    time: f64,
    order: u64,
    event: Event,
}

impl PartialEq for Timed {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Timed {}
impl PartialOrd for Timed {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Timed {
    /// The earliest event is the greatest, so that a `BinaryHeap` returns it first.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .time
            .total_cmp(&self.time)
            .then(other.order.cmp(&self.order))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum DramState {
    /// The transfer uses OCM only.
    None,
    /// The job that uses the transfer selects its rows.
    Selected,
    Waiting(DramTransfer),
    Active,
    Done,
}

#[derive(Clone, Debug)]
struct Transfer {
    beats_left: u64,
    dram: DramState,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum StreamState {
    /// No instructions, or an event will run the stream.
    Idle,
    Scheduled(Action),
    Blocked(Action),
}

#[derive(Clone)]
struct Slot {
    port: Port,
    stream: Stream,
    state: StreamState,
    transfers: VecDeque<Transfer>,
}

/// A job, split where a transfer ends.
#[derive(Clone)]
struct ActiveJob {
    job: Job,
    /// Beats left on each port.
    left: Vec<(usize, u64)>,
    cycles_left: f64,
    started: Option<f64>,
    part: Part,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Part {
    /// The job needs a transfer that no stream started yet.
    NeedsTransfer,
    Running {
        beats_fraction: f64,
    },
    /// The part is complete except for its DRAM reads.
    NeedsDram {
        beats_fraction: f64,
    },
}

#[derive(Clone, Default)]
struct Lane {
    queue: VecDeque<Job>,
    active: Option<ActiveJob>,
}

#[derive(Clone)]
struct Unit {
    kind: UnitKind,
    slots: Vec<Slot>,
    lanes: [Lane; LANES],
    /// Bytes of the started stores that are not in DRAM.
    storing: f64,
    /// A store is out of OCM and waits until the buffer has space for its data.
    store_waits: bool,
    busy: f64,
}

impl Unit {
    fn new(kind: UnitKind) -> Self {
        let mut slots = Vec::new();
        for slot in 0..SLOTS {
            if let Ok(port) = kind.port(slot) {
                slots.push(Slot {
                    port,
                    stream: Stream::default(),
                    state: StreamState::Idle,
                    transfers: VecDeque::new(),
                });
            }
        }
        Self {
            kind,
            slots,
            lanes: Default::default(),
            busy: 0.0,
            storing: 0.0,
            store_waits: false,
        }
    }

    fn lane_idle(&self, lane: usize) -> bool {
        self.lanes[lane].active.is_none() && self.lanes[lane].queue.is_empty()
    }

    fn idle(&self) -> bool {
        let mut idle = (0..LANES).all(|lane| self.lane_idle(lane));
        for slot in &self.slots {
            idle &= slot.stream.is_empty()
                && slot.state == StreamState::Idle
                && slot.transfers.is_empty();
        }
        idle
    }

    fn describe_stop(&self, place: &str, out: &mut Vec<String>) {
        for (index, slot) in self.slots.iter().enumerate() {
            if let StreamState::Blocked(action) = slot.state {
                out.push(format!("{place} stream {index}: blocked at {action:?}"));
            }
            for transfer in &slot.transfers {
                let left = transfer.beats_left;
                out.push(format!(
                    "{place} stream {index}: transfer has {left} beats left"
                ));
            }
        }
        for lane in &self.lanes {
            if let Some(active) = &lane.active {
                out.push(format!(
                    "{place}: job waits for a transfer on {:?}",
                    active.left
                ));
            }
        }
    }

    /// Whether a WAIT on a stream can complete.
    fn wait_done(&self, slot: usize, disable: u8) -> Result<bool, String> {
        if disable != 0 {
            return Err(format!(
                "stream WAIT with mask {disable:#x} is not supported"
            ));
        }
        let slot = &self.slots[slot];
        if slot.port != Port::Core {
            return Ok(slot.transfers.is_empty());
        }
        if self.kind != UnitKind::Conv {
            return Ok(self.lane_idle(LANE_COMPUTE));
        }
        const IGNORE_LOAD: u32 = 1 << 0;
        const IGNORE_COMPUTE: u32 = 1 << 1;
        let mask = slot.stream.regs.get(conv_core::IDLE_MASK)?;
        Ok((mask & IGNORE_LOAD != 0 || self.lane_idle(LANE_LOAD))
            && (mask & IGNORE_COMPUTE != 0 || self.lane_idle(LANE_COMPUTE)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DispatcherState {
    Scheduled,
    WaitIdle { disable: u8 },
    Barrier,
    Exited,
}

#[derive(Clone)]
struct Dispatcher {
    source: Source,
    pc: usize,
    state: DispatcherState,
    gprs: Gprs,
    /// Registers that the dispatcher wrote in each unit.
    regs: HashMap<(usize, u8), Option<u32>>,
    ocm: Ocm,
    idma_active: bool,
    idma_busy: f64,
    units: Vec<Option<Unit>>,
    /// Completed passes of the current segment with `until`.
    passes: u32,
    /// The program is on its way back to the start of the segment.
    goes_back: bool,
}

impl Dispatcher {
    /// Whether the next instruction can go back to the start of an `until` segment.
    fn ends_pass(&self) -> bool {
        let Some(Decoded::BranchZ { gpr, imm }) = self.source.insts.get(self.pc) else {
            return false;
        };
        let model_selects = self.source.branches.is_none() && *gpr != ZERO_GPR;
        model_selects && runs_again(&self.source.insts, self.pc + *imm as usize)
    }
}

#[derive(Clone)]
struct Core {
    sync: HashMap<u16, u16>,
    programs: Vec<Dispatcher>,
    done: f64,
}

#[derive(Clone)]
struct Engine<'a> {
    costs: &'a Costs,
    /// The runs that are still the same: the position of the report, and the passes of each
    /// `until` segment.
    runs: Vec<(usize, f64)>,
    buffers: usize,
    now: f64,
    order: u64,
    events: BinaryHeap<Timed>,
    cores: Vec<Core>,
    /// Sync registers that all cores share.
    shared_sync: HashMap<u16, u16>,
    shared_sync_changed: bool,
    /// The owner of a transfer is its stream, and the bytes that it stores.
    dram: Dram<(At, f64)>,
    /// A `DramDone` event is valid only if it has the current generation.
    dram_generation: u64,
}

/// Predict the time of an `.axmodel` kernel. All optional parts run, and each `until` segment
/// runs `Costs::until_passes` times.
pub fn simulate(axmodel: &[u8], costs: &Costs) -> Result<Report, String> {
    run_once(&read_programs(axmodel, None)?, costs)
}

/// As `simulate`, for each number in `passes` in place of `Costs::until_passes`. The work before
/// the first different pass is done one time.
pub fn simulate_passes(
    axmodel: &[u8],
    costs: &Costs,
    passes: &[f64],
) -> Result<Vec<Report>, String> {
    run(&read_programs(axmodel, None)?, costs, passes)
}

/// Predict the time of a run of an `.axmodel` kernel that took these branches.
pub fn simulate_path(axmodel: &[u8], costs: &Costs, branches: &Branches) -> Result<Report, String> {
    run_once(&read_programs(axmodel, Some(branches))?, costs)
}

/// What the timing model uses of a kernel.
#[derive(Clone, Debug)]
pub struct Programs {
    cores: Vec<Vec<Source>>,
    /// Buffers that the runtime gives to the kernel.
    buffers: usize,
}

impl Programs {
    /// The programs of a module. Its times are equal to those of its `.axmodel`.
    pub fn new(module: &Module) -> Result<Self, String> {
        if module.link.is_some() {
            return Err(NO_LINK.into());
        }
        let mut cores = Vec::new();
        for programs in module_programs(module)? {
            let mut sources = Vec::new();
            for program in programs {
                let copies = program.copies.into_iter();
                let copies = copies.map(|copy| (copy.start_inst, (copy.dst, copy.raw)));
                sources.push(Source {
                    insts: Arc::new(program.insts),
                    copies: Arc::new(copies.collect()),
                    branches: None,
                });
            }
            cores.push(sources);
        }
        Ok(Self {
            cores,
            buffers: asm::count_buffers(module),
        })
    }

    /// As `simulate`.
    pub fn simulate(&self, costs: &Costs) -> Result<Report, String> {
        run_once(self, costs)
    }

    /// As `simulate_passes`.
    pub fn simulate_passes(&self, costs: &Costs, passes: &[f64]) -> Result<Vec<Report>, String> {
        run(self, costs, passes)
    }
}

const NO_LINK: &str = "a kernel with C2C programs has no timing model";

fn read_programs(axmodel: &[u8], path: Option<&Branches>) -> Result<Programs, String> {
    if has_link_programs(axmodel)? {
        return Err(NO_LINK.into());
    }
    let mut cores = Vec::new();
    for (index, core) in find_core_streams(axmodel)?.iter().enumerate() {
        let mut sources = Vec::new();
        for program in core_programs(axmodel, core)? {
            let branches = match path {
                None => None,
                Some(path) => {
                    let taken = path.get(index).and_then(|core| core.get(sources.len()));
                    let taken = taken.ok_or("the run does not have all programs")?;
                    Some(taken.iter().copied().collect())
                }
            };
            let mut copies = HashMap::new();
            for chunk in program.chunks {
                copies.insert(chunk.start_inst, (chunk.dst, chunk.raw.into()));
            }
            sources.push(Source {
                insts: Arc::new(program.insts),
                copies: Arc::new(copies),
                branches,
            });
        }
        cores.push(sources);
    }
    Ok(Programs {
        cores,
        buffers: count_buffers(axmodel)?,
    })
}

fn run_once(programs: &Programs, costs: &Costs) -> Result<Report, String> {
    let mut reports = run(programs, costs, &[costs.until_passes])?;
    Ok(reports.remove(0))
}

/// One report for each number of passes.
fn run(programs: &Programs, costs: &Costs, passes: &[f64]) -> Result<Vec<Report>, String> {
    let mut reports = vec![None; passes.len()];
    let mut engines = Vec::new();
    if !passes.is_empty() {
        engines.push(Engine::new(programs, costs, passes));
    }
    while let Some(mut engine) = engines.pop() {
        engine.run(&mut engines)?;
        let report = engine.report();
        for (index, _) in engine.runs {
            reports[index] = Some(report.clone());
        }
    }
    let all = reports.into_iter();
    Ok(all.map(|r| r.expect("each run has an end")).collect())
}

impl<'a> Engine<'a> {
    fn new(programs: &Programs, costs: &'a Costs, passes: &[f64]) -> Self {
        let mut engine = Self {
            costs,
            runs: passes.iter().copied().enumerate().collect(),
            buffers: programs.buffers,
            now: 0.0,
            order: 0,
            events: BinaryHeap::new(),
            cores: Vec::new(),
            shared_sync: HashMap::new(),
            shared_sync_changed: false,
            dram: Dram::new(costs.dram_bytes),
            dram_generation: 0,
        };
        for (core, programs) in programs.cores.iter().enumerate() {
            let mut dispatchers = Vec::new();
            for (program, source) in programs.iter().enumerate() {
                dispatchers.push(Dispatcher {
                    source: source.clone(),
                    pc: 0,
                    state: DispatcherState::Scheduled,
                    gprs: Gprs::default(),
                    regs: HashMap::new(),
                    ocm: Ocm::default(),
                    idma_active: false,
                    idma_busy: 0.0,
                    units: (0..UNITS).map(|_| None).collect(),
                    passes: 0,
                    goes_back: false,
                });
                engine.schedule(costs.core_start(core), Event::Dispatcher { core, program });
            }
            engine.cores.push(Core {
                sync: HashMap::new(),
                programs: dispatchers,
                done: 0.0,
            });
        }
        engine
    }

    fn schedule(&mut self, after: f64, event: Event) {
        self.order += 1;
        self.events.push(Timed {
            time: self.now + after,
            order: self.order,
            event,
        });
    }

    fn unit(&mut self, at: At) -> &mut Unit {
        self.cores[at.core].programs[at.program].units[at.eu]
            .as_mut()
            .expect("a stream or job exists only in a unit that exists")
    }

    /// Separate the runs that do not go back at the next instruction of a program, if others go
    /// back. They start again at `event`, which is that instruction.
    fn split(&mut self, core: usize, program: usize, event: &Timed) -> Option<Self> {
        if self.runs.len() < 2 {
            return None;
        }
        let dispatcher = &self.cores[core].programs[program];
        if !dispatcher.ends_pass() {
            return None;
        }
        let done = f64::from(dispatcher.passes + 1);
        let (back, out): (Vec<_>, Vec<_>) = self.runs.iter().partition(|(_, all)| done < *all);
        if back.is_empty() || out.is_empty() {
            return None;
        }
        self.runs = out;
        let mut other = self.clone();
        other.events.push(event.clone());
        self.runs = back;
        Some(other)
    }

    /// Run to the end of the kernel. Runs that separate go into `others`.
    fn run(&mut self, others: &mut Vec<Self>) -> Result<(), String> {
        while let Some(timed) = self.events.pop() {
            self.now = timed.time;
            match timed.event {
                Event::Dispatcher { core, program } => {
                    others.extend(self.split(core, program, &timed));
                    self.run_dispatcher(core, program)?;
                    self.settle(core)?;
                }
                Event::IdmaDone {
                    core,
                    program,
                    copy,
                } => {
                    let dispatcher = &mut self.cores[core].programs[program];
                    let (dst, raw) = &dispatcher.source.copies[&copy];
                    dispatcher.ocm.load(*dst, raw.clone());
                    dispatcher.idma_active = false;
                    self.settle(core)?;
                }
                Event::Stream(at) => {
                    self.reach(at)?;
                    self.settle(at.core)?;
                    if std::mem::take(&mut self.shared_sync_changed) {
                        for core in 0..self.cores.len() {
                            self.settle(core)?;
                        }
                    }
                }
                Event::Part(at) => {
                    self.end_part(at)?;
                    self.settle(at.core)?;
                }
                Event::DramStart(at, transfer) => {
                    self.dram.add(self.now, (at, 0.0), &transfer);
                    self.schedule_dram();
                }
                Event::StoreStart(at, transfer) => {
                    self.unit(at).storing += transfer.bytes;
                    self.dram.add(self.now, (at, transfer.bytes), &transfer);
                    self.schedule_dram();
                    let cycles = transfer.bytes / BEAT_BYTES as f64;
                    self.schedule(cycles, Event::StoreSent(at));
                }
                Event::StoreSent(at) => {
                    self.unit(at).store_waits = true;
                    self.end_store(at)?;
                }
                Event::DramDone(generation) => {
                    if generation != self.dram_generation {
                        continue;
                    }
                    for (at, stored) in self.dram.take_done(self.now) {
                        if stored > 0.0 {
                            self.unit(at).storing -= stored;
                            self.end_store(at)?;
                        } else {
                            self.end_dram(at)?;
                            self.settle(at.core)?;
                        }
                    }
                    self.schedule_dram();
                }
            }
        }
        self.check_exited()
    }

    fn schedule_dram(&mut self) {
        self.dram_generation += 1;
        if let Some(time) = self.dram.next_change() {
            let generation = self.dram_generation;
            self.schedule((time - self.now).max(0.0), Event::DramDone(generation));
        }
    }

    /// A program that did not exit waits for an event that cannot occur.
    fn check_exited(&self) -> Result<(), String> {
        let mut stopped = Vec::new();
        for (c, core) in self.cores.iter().enumerate() {
            for (p, program) in core.programs.iter().enumerate() {
                if program.state != DispatcherState::Exited {
                    let state = program.state;
                    stopped.push(format!("core {c} program {p} at {}: {state:?}", program.pc));
                }
                for (eu, unit) in program.units.iter().enumerate() {
                    if let Some(unit) = unit {
                        let place = format!("core {c} program {p} unit {eu}");
                        unit.describe_stop(&place, &mut stopped);
                    }
                }
            }
        }
        if stopped.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "kernel stops before its end:\n  {}",
                stopped.join("\n  ")
            ))
        }
    }

    /// Run everything in a core that the last event made possible.
    fn settle(&mut self, core: usize) -> Result<(), String> {
        loop {
            let mut progress = self.settle_dispatchers(core)?;
            for program in 0..self.cores[core].programs.len() {
                for eu in 0..UNITS {
                    if self.cores[core].programs[program].units[eu].is_some() {
                        let at = At {
                            core,
                            program,
                            eu,
                            index: 0,
                        };
                        progress |= self.settle_unit(at)?;
                    }
                }
            }
            if !progress {
                return Ok(());
            }
        }
    }

    fn settle_dispatchers(&mut self, core: usize) -> Result<bool, String> {
        let mut progress = false;
        let programs = &mut self.cores[core].programs;
        let at_barrier = programs
            .iter()
            .all(|p| matches!(p.state, DispatcherState::Barrier | DispatcherState::Exited));
        let mut ready = Vec::new();
        for (program, dispatcher) in programs.iter_mut().enumerate() {
            let go = match dispatcher.state {
                DispatcherState::Barrier => at_barrier,
                DispatcherState::WaitIdle { disable } => {
                    const IGNORE_UNITS: u8 = 1 << 0;
                    const IGNORE_IDMA: u8 = 1 << 1;
                    let mut units_idle = true;
                    for unit in dispatcher.units.iter().flatten() {
                        units_idle &= unit.idle();
                    }
                    (disable & IGNORE_UNITS != 0 || units_idle)
                        && (disable & IGNORE_IDMA != 0 || !dispatcher.idma_active)
                }
                DispatcherState::Scheduled | DispatcherState::Exited => false,
            };
            if go {
                dispatcher.state = DispatcherState::Scheduled;
                ready.push(program);
            }
        }
        for program in ready {
            progress = true;
            self.schedule(0.0, Event::Dispatcher { core, program });
        }
        Ok(progress)
    }

    fn settle_unit(&mut self, unit: At) -> Result<bool, String> {
        let mut progress = false;
        for index in 0..self.unit(unit).slots.len() {
            let at = At { index, ..unit };
            let slot = &self.unit(at).slots[index];
            let (state, empty) = (slot.state, slot.stream.is_empty());
            match state {
                StreamState::Idle if !empty => {
                    self.advance_stream(at)?;
                    progress = true;
                }
                StreamState::Blocked(action) if self.action_possible(at, action)? => {
                    self.unit(at).slots[index].state = StreamState::Idle;
                    progress = true;
                }
                _ => {}
            }
        }
        for lane in 0..LANES {
            progress |= self.settle_lane(At {
                index: lane,
                ..unit
            });
        }
        Ok(progress)
    }

    /// Run local instructions of a stream and schedule the action that they reach.
    fn advance_stream(&mut self, at: At) -> Result<(), String> {
        let costs = self.costs;
        let dispatcher = &mut self.cores[at.core].programs[at.program];
        let unit = dispatcher.units[at.eu].as_mut().expect("unit exists");
        let slot = &mut unit.slots[at.index];
        let local = slot
            .stream
            .run_local(&dispatcher.ocm, costs)
            .map_err(|e| place(at, e))?;
        if let Local::Reached { action, cycles } = local {
            slot.state = StreamState::Scheduled(action);
            self.schedule(cycles, Event::Stream(at));
        }
        Ok(())
    }

    fn action_possible(&mut self, at: At, action: Action) -> Result<bool, String> {
        match action {
            Action::Start(_) => Ok(true),
            Action::Sync(SyncOp {
                group,
                reg,
                value,
                wait,
                ..
            }) => {
                let now = self.sync_registers(at.core, group).get(&reg);
                Ok(!wait || now.is_some_and(|v| *v >= value))
            }
            Action::Wait { disable } => self
                .unit(at)
                .wait_done(at.index, disable)
                .map_err(|e| place(at, e)),
        }
    }

    fn sync_registers(&mut self, core: usize, group: u8) -> &mut HashMap<u16, u16> {
        if group == SyncOp::SHARED_GROUP {
            &mut self.shared_sync
        } else {
            &mut self.cores[core].sync
        }
    }

    fn post(&mut self, core: usize, group: u8, reg: u16, value: u16) {
        self.sync_registers(core, group).insert(reg, value);
        self.shared_sync_changed |= group == SyncOp::SHARED_GROUP;
    }

    /// A stream arrives at an action.
    fn reach(&mut self, at: At) -> Result<(), String> {
        let index = at.index;
        let StreamState::Scheduled(action) = self.unit(at).slots[index].state else {
            return Err(place(at, "stream event without an action".into()));
        };
        if !self.action_possible(at, action)? {
            self.unit(at).slots[index].state = StreamState::Blocked(action);
            return Ok(());
        }
        self.unit(at).slots[index].state = StreamState::Idle;
        match action {
            Action::Sync(SyncOp {
                wait: false,
                group,
                reg,
                value,
                ..
            }) => {
                self.post(at.core, group, reg, value);
            }
            Action::Start(value) => self.start(at, value).map_err(|e| place(at, e))?,
            Action::Sync(_) | Action::Wait { .. } => {}
        }
        Ok(())
    }

    fn start(&mut self, at: At, value: u32) -> Result<(), String> {
        let costs = self.costs;
        let unit = self.unit(at);
        let slot = &mut unit.slots[at.index];
        let regs: &Regs = &slot.stream.regs;
        if slot.port == Port::Core {
            let mut job = core_job(unit.kind, value, regs, costs)?;
            if job.selected.is_some() {
                // The stream has one beat, and the core repeats it for all rows.
                job.ports.push((SELECTED_ROWS_STREAM, 1));
            }
            unit.lanes[job.lane].queue.push_back(job);
            return Ok(());
        }
        if is_selected(slot.port, value, regs)? {
            if slot.port == Port::ReadSystem {
                slot.transfers.push_back(Transfer {
                    beats_left: 1,
                    dram: DramState::Selected,
                });
            }
            return Ok(());
        }
        let beats = transfer_beats(slot.port, regs)?;
        let mut dram = DramState::None;
        let mut read = None;
        if uses_dram(slot.port, regs)? {
            let transfer = dram_transfer(slot.port, regs, slot.stream.address, costs)?;
            dram = DramState::Waiting(transfer);
            read = Some(transfer).filter(|_| slot.port == Port::ReadSystem);
        }
        slot.transfers.push_back(Transfer {
            beats_left: beats,
            dram,
        });
        if let Some(transfer) = read {
            self.start_dram(at, transfer);
        }
        Ok(())
    }

    fn start_dram(&mut self, at: At, transfer: DramTransfer) {
        let mut transfers = self.unit(at).slots[at.index].transfers.iter_mut();
        let next = transfers
            .find(|t| matches!(t.dram, DramState::Selected | DramState::Waiting(_)))
            .expect("a transfer waits");
        next.dram = DramState::Active;
        let writes = self.unit(at).slots[at.index].port == Port::WriteSystem;
        let event = if writes {
            Event::StoreStart(at, transfer)
        } else {
            Event::DramStart(at, transfer)
        };
        self.schedule(self.costs.dram_latency, event);
    }

    /// Complete the store that waits, if the buffer has space for its data.
    fn end_store(&mut self, at: At) -> Result<(), String> {
        let space = self.costs.store_buffer;
        let unit = self.unit(at);
        if !unit.store_waits || unit.storing > space {
            return Ok(());
        }
        unit.store_waits = false;
        self.end_dram(at)?;
        self.settle(at.core)
    }

    fn end_dram(&mut self, at: At) -> Result<(), String> {
        let slot = &mut self.unit(at).slots[at.index];
        let mut found = false;
        for transfer in &mut slot.transfers {
            if transfer.dram == DramState::Active {
                transfer.dram = DramState::Done;
                found = true;
                break;
            }
        }
        slot.transfers
            .retain(|t| t.beats_left > 0 || t.dram == DramState::Active);
        if found {
            Ok(())
        } else {
            Err(place(at, "DRAM transfer ended without a start".into()))
        }
    }

    /// Start or continue the job of a lane. Returns whether the state changed.
    fn settle_lane(&mut self, at: At) -> bool {
        let now = self.now;
        let unit = self.unit(at);
        let lane = &mut unit.lanes[at.index];
        let mut progress = false;
        if lane.active.is_none() {
            let Some(job) = lane.queue.pop_front() else {
                return false;
            };
            progress = true;
            lane.active = Some(ActiveJob {
                left: Vec::new(),
                cycles_left: job.cycles,
                started: None,
                part: Part::NeedsTransfer,
                job,
            });
        }
        let active = lane.active.as_mut().expect("set above");
        match active.part {
            Part::Running { .. } => return progress,
            Part::NeedsDram { beats_fraction } => {
                if reads_ready(active, &unit.slots, beats_fraction) {
                    self.schedule(0.0, Event::Part(at));
                    let unit = self.unit(at);
                    let active = unit.lanes[at.index].active.as_mut().expect("active job");
                    active.part = Part::Running { beats_fraction };
                    return true;
                }
                return progress;
            }
            Part::NeedsTransfer => {}
        }
        for (slot, _) in &active.job.ports {
            if !unit.slots[*slot].transfers.iter().any(|t| t.beats_left > 0) {
                return progress;
            }
        }
        let mut cycles = 0.0;
        if active.started.is_none() {
            active.started = Some(now);
            cycles += active.job.latency;
            active.left = active.job.ports.clone();
        }
        // The part ends where the first transfer ends.
        let mut beats_fraction = 1.0f64;
        for (slot, left) in &active.left {
            if *left > 0 {
                let available = front(&unit.slots[*slot]).beats_left;
                beats_fraction = beats_fraction.min(available as f64 / *left as f64);
            }
        }
        cycles += active.cycles_left * beats_fraction;
        active.part = Part::Running { beats_fraction };
        let mut writes = Vec::new();
        for (slot, _) in &active.job.ports {
            let transfer = match front(&unit.slots[*slot]).dram {
                DramState::Waiting(transfer) => Some(transfer),
                DramState::Selected => active.job.selected,
                _ => None,
            };
            writes.extend(transfer.map(|t| (*slot, t)));
        }
        self.schedule(cycles, Event::Part(at));
        for (index, transfer) in writes {
            self.start_dram(At { index, ..at }, transfer);
        }
        true
    }

    fn end_part(&mut self, at: At) -> Result<(), String> {
        let now = self.now;
        let unit = self.unit(at);
        let lane = &mut unit.lanes[at.index];
        let Some(active) = lane.active.as_mut() else {
            return Err(place(at, "job event without a job".into()));
        };
        let Part::Running { beats_fraction } = active.part else {
            return Err(place(at, "job event in the wrong state".into()));
        };
        if !reads_ready(active, &unit.slots, beats_fraction) {
            active.part = Part::NeedsDram { beats_fraction };
            return Ok(());
        }
        let mut beats_remain = false;
        for (slot, left) in &mut active.left {
            let used = part_beats(*left, beats_fraction);
            *left -= used;
            beats_remain |= *left > 0;
            let transfers = &mut unit.slots[*slot].transfers;
            for transfer in transfers.iter_mut() {
                if used > 0 && transfer.beats_left > 0 {
                    transfer.beats_left -= used;
                    break;
                }
            }
            transfers.retain(|t| t.beats_left > 0 || t.dram == DramState::Active);
        }
        active.cycles_left *= 1.0 - beats_fraction;
        active.part = Part::NeedsTransfer;
        if !beats_remain {
            unit.busy += now - active.started.expect("a job that ends has started");
            lane.active = None;
        }
        Ok(())
    }

    fn run_dispatcher(&mut self, core: usize, program: usize) -> Result<(), String> {
        const GOES_OUT: &str = "a jump goes out of the program";
        let error = |pc: usize, e: String| format!("core {core} program {program} at {pc}: {e}");
        let (inst_cost, jump_cost) = (self.costs.inst, self.costs.jump);
        // `split` left only runs that do the same here.
        let until_passes = self.runs[0].1;
        let back_cost = self.costs.jump_back;
        let dispatcher = &mut self.cores[core].programs[program];
        let pc = dispatcher.pc;
        let inst = *dispatcher
            .source
            .insts
            .get(pc)
            .ok_or_else(|| error(pc, "program has no EXIT".into()))?;
        dispatcher.pc += 1;
        dispatcher.state = DispatcherState::Scheduled;
        let mut cycles = inst_cost;
        match inst {
            Decoded::Nop | Decoded::Interrupt | Decoded::WaitAuth { .. } => {}
            Decoded::Sleep { cycles_m1 } => cycles += f64::from(cycles_m1),
            Decoded::Wait { disable } => {
                dispatcher.state = DispatcherState::WaitIdle { disable };
                return Ok(());
            }
            Decoded::Barrier => {
                dispatcher.state = DispatcherState::Barrier;
                return Ok(());
            }
            Decoded::Exit => {
                dispatcher.state = DispatcherState::Exited;
                self.cores[core].done = self.cores[core].done.max(self.now);
                return Ok(());
            }
            Decoded::Add {
                kind,
                gpr_x,
                gpr_y,
                imm,
            } => {
                // Only loops use the other types, for counts that the model does not need.
                let known = [AddType::SetImm as u8, AddType::SetGprAndImm as u8];
                if known.contains(&kind) {
                    let gprs = &mut dispatcher.gprs;
                    gprs.add(kind, gpr_x, gpr_y, imm)
                        .map_err(|e| error(pc, e))?;
                } else {
                    dispatcher.gprs.set(gpr_x, None);
                }
            }
            Decoded::Mv {
                eu,
                gpr_start,
                addr,
                count_m1,
                wr_en: u32::MAX,
            } => {
                for i in 0..=count_m1 {
                    let value = dispatcher.gprs.get(gpr_start + i);
                    dispatcher.regs.insert((eu as usize, addr + i), value);
                }
            }
            // The model has no data. It runs all optional parts, and each `repeat` one time.
            Decoded::Ldm {
                gpr_start,
                count_m1,
                wr_start_en: false,
                ..
            } => {
                for index in gpr_start..=gpr_start + count_m1 {
                    dispatcher.gprs.set(index, None);
                }
            }
            Decoded::BranchZ { imm, .. } | Decoded::Jump { imm, .. }
                if dispatcher.source.branches.is_some() =>
            {
                let next = dispatcher.source.branches.as_mut();
                let taken = next.and_then(VecDeque::pop_front);
                if taken.ok_or_else(|| error(pc, "the run does not have this branch".into()))? {
                    let back = matches!(inst, Decoded::Jump { inc_dec: false, .. });
                    let target = match back {
                        true => pc.checked_sub(imm as usize),
                        false => pc.checked_add(imm as usize),
                    };
                    let target = target.ok_or_else(|| error(pc, GOES_OUT.into()))?;
                    dispatcher.pc = target;
                    cycles = if back { back_cost } else { jump_cost };
                }
            }
            Decoded::BranchZ { gpr, imm }
                if gpr == ZERO_GPR || dispatcher.gprs.get(gpr) == Some(0) =>
            {
                dispatcher.pc = pc + imm as usize;
                cycles = jump_cost;
            }
            Decoded::BranchZ { imm, .. } => {
                let target = pc + imm as usize;
                if runs_again(&dispatcher.source.insts, target) {
                    dispatcher.passes += 1;
                    dispatcher.goes_back = f64::from(dispatcher.passes) < until_passes;
                    if dispatcher.goes_back {
                        dispatcher.pc = target;
                        cycles = jump_cost;
                    } else {
                        dispatcher.passes = 0;
                    }
                }
            }
            Decoded::Jump {
                inc_dec: false,
                imm,
                ..
            } => {
                if std::mem::take(&mut dispatcher.goes_back) {
                    let target = pc.checked_sub(imm as usize);
                    dispatcher.pc = target.ok_or_else(|| error(pc, GOES_OUT.into()))?;
                    cycles = back_cost;
                }
            }
            Decoded::Ldi { eu: 0, addr, .. } => {
                if addr == 0 {
                    self.start_idma(core, program, pc)
                        .map_err(|e| error(pc, e))?;
                }
            }
            Decoded::Ldi { eu, addr, value } => {
                dispatcher.regs.insert((eu as usize, addr), Some(value));
                if addr == unit::DOORBELL {
                    push_streams(dispatcher, eu as usize, value).map_err(|e| error(pc, e))?;
                }
            }
            Decoded::Sync(op) if !op.wait => {
                check_sync(&op).map_err(|e| error(pc, e))?;
                self.post(core, op.group, op.reg, op.value);
            }
            other => return Err(error(pc, format!("{other:?} is not supported"))),
        }
        self.schedule(cycles, Event::Dispatcher { core, program });
        Ok(())
    }

    fn start_idma(&mut self, core: usize, program: usize, pc: usize) -> Result<(), String> {
        let costs = self.costs;
        let dispatcher = &mut self.cores[core].programs[program];
        if dispatcher.idma_active {
            return Err("microcode copy starts before the last copy ends".into());
        }
        let (_, raw) = dispatcher
            .source
            .copies
            .get(&pc)
            .ok_or("microcode copy without data")?;
        let cycles = costs.idma_latency + raw.len() as f64 / costs.idma_bytes;
        dispatcher.idma_active = true;
        dispatcher.idma_busy += cycles;
        self.schedule(
            cycles,
            Event::IdmaDone {
                core,
                program,
                copy: pc,
            },
        );
        Ok(())
    }

    fn report(&self) -> Report {
        let mut report = Report {
            total: 0.0,
            launch: self.costs.launch(self.buffers),
            core_cycles: Vec::new(),
            unit_busy: BTreeMap::new(),
            idma_busy: 0.0,
            dram_bytes: self.dram.bytes_moved,
            dram_busy: self.dram.busy,
        };
        for (at, core) in self.cores.iter().enumerate() {
            report.total = report.total.max(report.launch + core.done);
            report
                .core_cycles
                .push(core.done - self.costs.core_start(at));
            for program in &core.programs {
                report.idma_busy = report.idma_busy.max(program.idma_busy);
                for unit in program.units.iter().flatten() {
                    let busy = report.unit_busy.entry(unit.kind).or_insert(0.0);
                    *busy = busy.max(unit.busy);
                }
            }
        }
        report
    }
}

/// Whether the instructions at `target` start a segment with `until` again: they set the sync
/// registers, and then they go back.
fn runs_again(insts: &[Decoded], target: usize) -> bool {
    let is_reset = |inst: &&Decoded| match inst {
        Decoded::Sync(op) => !op.wait,
        Decoded::Wait { .. } => true,
        _ => false,
    };
    let mut rest = insts.iter().skip(target).skip_while(is_reset);
    let next = (rest.next(), rest.next());
    matches!(
        next,
        (
            Some(Decoded::Barrier),
            Some(Decoded::Jump { inc_dec: false, .. })
        )
    )
}

fn place(at: At, error: String) -> String {
    format!(
        "core {} program {} unit {} stream {}: {error}",
        at.core, at.program, at.eu, at.index
    )
}

/// Beats of a port in a part. The transfer that ends the part has no rounding error.
fn part_beats(left: u64, fraction: f64) -> u64 {
    (left as f64 * fraction).round() as u64
}

fn front(slot: &Slot) -> &Transfer {
    let mut open = slot.transfers.iter().filter(|t| t.beats_left > 0);
    open.next().expect("the caller checked for a transfer")
}

/// Whether DRAM delivered all reads that end with the current part.
fn reads_ready(active: &ActiveJob, slots: &[Slot], fraction: f64) -> bool {
    let mut ready = true;
    for (slot, left) in &active.left {
        let used = part_beats(*left, fraction);
        if slots[*slot].port == Port::ReadSystem && used > 0 {
            let transfer = front(&slots[*slot]);
            ready &= transfer.beats_left > used || transfer.dram != DramState::Active;
        }
    }
    ready
}

/// Queue the stream code that the doorbell bits select.
fn push_streams(dispatcher: &mut Dispatcher, eu: usize, doorbell: u32) -> Result<(), String> {
    const FIFO_REGS: u8 = unit::FIFO1_ADDRESS - unit::FIFO0_ADDRESS;
    const CODE_UNIT: usize = 32;
    let kind = UnitKind::of(EuId::from_index(eu as u8)?)?;
    for slot in 0..32u8 {
        if doorbell & (1 << slot) == 0 {
            continue;
        }
        kind.port(slot as usize)?;
        let reg = |addr: u8| match dispatcher.regs.get(&(eu, addr)) {
            Some(Some(value)) => Ok(*value as usize),
            _ => Err(format!("unit {eu} register {addr:#x} has no known value")),
        };
        let fifo = unit::FIFO0_ADDRESS + FIFO_REGS * slot;
        let addr = reg(fifo)? * CODE_UNIT;
        let len = (reg(fifo + 1)? + 1) * CODE_UNIT;
        let code = dispatcher
            .ocm
            .read(addr, len)
            .ok_or_else(|| format!("unit {eu} code at {addr:#x} is not in OCM"))?;
        let mut insts = Vec::new();
        for word in code.chunks_exact(8) {
            insts.push(Inst(u64::from_le_bytes(word.try_into().expect("8 bytes"))).decode()?);
        }
        let unit = dispatcher.units[eu].get_or_insert_with(|| Unit::new(kind));
        unit.slots[slot as usize].stream.push(insts);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: u8 = 0;

    fn words(insts: &[Inst]) -> Vec<u8> {
        let mut out = Vec::new();
        for inst in insts {
            out.extend(inst.0.to_le_bytes());
        }
        out.resize(out.len().next_multiple_of(32), 0);
        out
    }

    fn ldi(addr: u8, value: u32) -> Inst {
        Inst::ldi(EuId::Dispatcher, addr, value)
    }

    /// A transfer of one line of `beats`. `target` selects OCM or DRAM.
    fn transfer(beats: u32, target: u32) -> Vec<Inst> {
        let mut out = vec![ldi(0x2, beats * 32 - 1), ldi(0xa, 0), ldi(0xe, target)];
        out.extend([
            ldi(0xb, 0),
            ldi(0xc, 0),
            ldi(0xd, 0),
            ldi(START, 1),
            Inst::wait_idle(0),
        ]);
        out
    }

    /// One SDMA copy from DRAM to OCM, with a write stream of `written` beats.
    fn copy(beats: u32, written: u32) -> Source {
        let from_dram = 2;
        let mut job = vec![
            ldi(0x2, from_dram),
            ldi(0x3, beats - 1),
            ldi(0x5, beats - 1),
        ];
        job.extend([ldi(START, 1), Inst::wait_idle(0)]);
        let mut microcode = Vec::new();
        let mut dispatcher = vec![ldi(START, 1), Inst::wait_idle(1)];
        for (slot, code) in [
            (0, transfer(beats, 0x40)),
            (2, job),
            (3, transfer(written, 0)),
        ] {
            let code = words(&code);
            let fifo = 0x40 + 3 * slot;
            let sdma = |addr, value| Inst::ldi(EuId::Sdma0, addr, value);
            dispatcher.push(sdma(fifo, microcode.len() as u32 / 32));
            dispatcher.push(sdma(fifo + 1, code.len() as u32 / 32 - 1));
            dispatcher.push(sdma(0x52, 1 << slot));
            microcode.extend(code);
        }
        dispatcher.extend([Inst::wait_idle(2), Inst::exit()]);
        let insts = dispatcher.iter().map(|inst| inst.decode().expect("decode"));
        let mut source = Source {
            insts: Arc::new(insts.collect()),
            ..Source::default()
        };
        source.copies = Arc::new(HashMap::from([(0, (0, microcode.into()))]));
        source
    }

    fn run_cores(cores: Vec<Vec<Source>>, costs: &Costs) -> Result<Report, String> {
        run_once(&Programs { cores, buffers: 0 }, costs)
    }

    fn core_time(cores: Vec<Vec<Source>>, costs: &Costs) -> f64 {
        run_cores(cores, costs).expect("run").core_cycles[0]
    }

    #[test]
    fn cores_share_the_dram_rate() {
        // All cores start together.
        let costs = Costs {
            launch_next_core: 0.0,
            ..Costs::MAIX2027
        };
        let one = core_time(vec![vec![copy(12_800, 12_800)]], &costs);
        let many = core_time(vec![vec![copy(12_800, 12_800)]; 16], &costs);
        let shared = costs.idma_latency + 16.0 * 409_600.0 / costs.dram_bytes;
        let alone = costs.idma_latency + 12_800.0;
        assert!((alone..alone + 500.0).contains(&one), "{one}");
        assert!((shared..shared + 500.0).contains(&many), "{many}");
    }

    #[test]
    fn a_stream_that_never_completes_is_an_error() {
        let error = run_cores(vec![vec![copy(100, 101)]], &Costs::MAIX2027).expect_err("must stop");
        assert!(
            error.contains("unit 9 stream 3: transfer has 1 beats left"),
            "{error}"
        );
    }
}
