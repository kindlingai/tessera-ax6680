//! Checks that a kernel sets the order of all accesses to the same bytes of OCM, and of the loads
//! after a store to the same beats of DRAM. The cores are checked one by one.
//!
//! Streams and dispatcher programs run at the same time. An access is safe if it comes after the
//! earlier accesses to its bytes because of a sync register, a WAIT, a barrier or the data of a
//! job. Each program has a clock with the accesses of all programs that are complete for it.

use npu_client::protocol;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

/// The streams of all units, then the dispatcher programs, then the microcode copies of each one.
const THREADS: usize = 96;
/// Reads of the same bytes that the check remembers.
const READS: usize = 4;
/// The bytes of one entry of the tables.
const GRAIN: usize = 2;
const EPOCH_BITS: u32 = 24;
/// The bytes of one entry of a page of stores to DRAM, and the entries of a page.
pub const DRAM_BEAT: u64 = 32;
const PAGE_BEATS: u64 = 128;

#[derive(Clone)]
pub struct Clock([u32; THREADS]);

impl Clock {
    pub fn new() -> Self {
        Self([0; THREADS])
    }

    pub fn join(&mut self, other: &Self) {
        for (ours, theirs) in self.0.iter_mut().zip(&other.0) {
            *ours = (*ours).max(*theirs);
        }
    }

    fn includes(&self, access: u32) -> bool {
        let epoch = access & ((1 << EPOCH_BITS) - 1);
        access == 0 || self.0[thread_of(access)] >= epoch
    }
}

fn thread_of(access: u32) -> usize {
    (access >> EPOCH_BITS) as usize
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
}

/// The accesses of one core.
pub struct Order {
    clocks: Vec<Clock>,
    /// The values of each sync register, with the clock of the program that set each one.
    posts: HashMap<u32, Vec<(u16, Arc<Clock>)>>,
    /// The bytes of the table of DRAM pointers at address 0, which a kernel does not change.
    pointers: usize,
    writes: Vec<u32>,
    reads: Vec<[u32; READS]>,
    /// The last store to each beat of DRAM, by page.
    stores: HashMap<u64, [u32; PAGE_BEATS as usize]>,
}

impl Order {
    pub fn new(ocm_bytes: usize, pointers: usize) -> Self {
        Self {
            clocks: vec![Clock::new(); THREADS],
            posts: HashMap::new(),
            pointers,
            writes: vec![0; ocm_bytes / GRAIN],
            reads: vec![[0; READS]; ocm_bytes / GRAIN],
            stores: HashMap::new(),
        }
    }

    pub fn clock(&mut self, thread: usize) -> &mut Clock {
        &mut self.clocks[thread]
    }

    /// `thread` starts after all accesses that are complete for `earlier`.
    pub fn follow(&mut self, thread: usize, earlier: usize) {
        let clock = self.clocks[earlier].clone();
        self.clocks[thread].join(&clock);
    }

    /// `thread` starts after all accesses until now.
    pub fn follow_all(&mut self, thread: usize) {
        for earlier in 0..THREADS {
            self.follow(thread, earlier);
        }
    }

    pub fn post(&mut self, thread: usize, register: u32, value: u16) {
        let clock = Arc::new(self.clocks[thread].clone());
        let posts = self.posts.entry(register).or_default();
        if posts.last().is_some_and(|(last, _)| *last > value) {
            posts.clear();
        }
        posts.push((value, clock));
    }

    /// `thread` has waited until the register has this value or more.
    pub fn awaited(&mut self, thread: usize, register: u32, value: u16) {
        let posts = self.posts.get(&register).map_or(&[][..], Vec::as_slice);
        let first = posts.partition_point(|(posted, _)| *posted < value);
        if let Some((_, clock)) = posts.get(first) {
            self.clocks[thread].join(clock);
        }
    }

    /// Start a transfer of `thread`. Its accesses are new for all other programs.
    pub fn tick(&mut self, thread: usize) -> Result<(), String> {
        let epoch = &mut self.clocks[thread].0[thread];
        *epoch += 1;
        match *epoch >> EPOCH_BITS {
            0 => Ok(()),
            _ => Err("a stream has too many transfers for the order check".into()),
        }
    }

    /// A write to OCM. An SDMA unit can wait with a job that copies a pointer to its own address.
    pub fn write(
        &mut self,
        thread: usize,
        range: &Range<usize>,
        [before, after]: [&[u8]; 2],
    ) -> Result<(), String> {
        match range.start < self.pointers {
            true if before == after => Ok(()),
            true => Err(format!("a write changes the pointer at {:#x}", range.start)),
            false => self.access(thread, Access::Write, range),
        }
    }

    /// Give an error if an earlier access to these bytes can come after this one.
    pub fn access(
        &mut self,
        thread: usize,
        kind: Access,
        bytes: &Range<usize>,
    ) -> Result<(), String> {
        let clock = &self.clocks[thread];
        let this = (thread as u32) << EPOCH_BITS | clock.0[thread];
        let fault = |at: usize, now: &str, before: &str, other: u32| {
            Err(format!(
                "a {now} at {:#x} does not wait for a {before} of {}",
                at * GRAIN,
                thread_name(thread_of(other))
            ))
        };
        for at in bytes.start.div_ceil(GRAIN)..bytes.end / GRAIN {
            let written = self.writes[at];
            if kind == Access::Read {
                if !clock.includes(written) {
                    return fault(at, "read", "write", written);
                }
                let reads = &mut self.reads[at];
                let free = reads.iter().position(|&read| clock.includes(read));
                reads[free.unwrap_or(0)] = this;
                continue;
            }
            if !clock.includes(written) {
                return fault(at, "write", "write", written);
            }
            for read in std::mem::take(&mut self.reads[at]) {
                if !clock.includes(read) {
                    return fault(at, "write", "read", read);
                }
            }
            self.writes[at] = this;
        }
        Ok(())
    }
}

/// A beat of DRAM with an earlier store that can come after the transfer.
pub struct Conflict {
    pub address: u64,
    store: u32,
}

impl Conflict {
    pub fn error(&self) -> String {
        let name = thread_name(thread_of(self.store));
        let address = self.address;
        format!("an access to DRAM at {address:#x} does not wait for a store of {name}")
    }
}

impl Order {
    /// Find the earlier stores to these beats that can come after this transfer.
    pub fn dram(
        &mut self,
        thread: usize,
        kind: Access,
        ranges: &[protocol::Range],
    ) -> Vec<Conflict> {
        let clock = &self.clocks[thread];
        let this = (thread as u32) << EPOCH_BITS | clock.0[thread];
        let mut conflicts = Vec::new();
        for range in ranges {
            // Two stores can share the beat at the end of a range.
            let mut beat = range.address.div_ceil(DRAM_BEAT);
            let end = (range.address + range.bytes) / DRAM_BEAT;
            while beat < end {
                let page = beat / PAGE_BEATS;
                let first = (beat % PAGE_BEATS) as usize;
                let count = (PAGE_BEATS - beat % PAGE_BEATS).min(end - beat) as usize;
                if kind == Access::Write {
                    self.stores.entry(page).or_insert([0; PAGE_BEATS as usize]);
                }
                if let Some(stores) = self.stores.get_mut(&page) {
                    for (i, store) in stores[first..first + count].iter_mut().enumerate() {
                        if !clock.includes(*store) {
                            conflicts.push(Conflict {
                                address: (beat + i as u64) * DRAM_BEAT,
                                store: *store,
                            });
                        }
                        if kind == Access::Write {
                            *store = this;
                        }
                    }
                }
                beat += count as u64;
            }
        }
        conflicts
    }
}

const SLOTS: usize = 5;
const UNITS: usize = 16;
/// The most dispatcher programs of a core.
pub const PROGRAMS: usize = (THREADS - UNITS * SLOTS) / 2;

pub fn stream_thread(eu: u8, slot: usize) -> usize {
    eu as usize * SLOTS + slot
}

pub fn program_thread(index: usize) -> usize {
    UNITS * SLOTS + index
}

/// The microcode copies of a dispatcher program.
pub fn copy_thread(program: usize) -> usize {
    program_thread(PROGRAMS + program)
}

fn thread_name(thread: usize) -> String {
    match thread.checked_sub(UNITS * SLOTS) {
        Some(copy) if copy >= PROGRAMS => {
            format!("the microcode copy of program {}", copy - PROGRAMS)
        }
        Some(program) => format!("program {program}"),
        None => {
            let unit = super::chip::eu_name((thread / SLOTS) as u8);
            format!("{unit} stream {}", thread % SLOTS)
        }
    }
}
