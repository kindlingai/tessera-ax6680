//! Loads of a command that run while the command before it still calculates.
//!
//! The SDMA units have no work between the last load of a command and its stores. The first loads
//! of the next command can run there, if no kernel of the block writes their data, and if the last
//! segment does not use their OCM. All other jobs of the next command wait as before.
//!
//! The far loads of a command run one command earlier, if no segment of the command between uses
//! their OCM. The host can skip each command. Thus the command between loads the same data again
//! if the far loads did not run.
//!
//! The last segment of a command does not run each time if it is in a `when`. Then each segment that
//! can be the last one that runs has the loads. It starts them only if the flags show that no other
//! segment of its command runs, and the core continues with the next command.
//!
//! At a stop, the kernel waits for the host, and no unit has work. The loads of the two commands
//! after the stop can run before this wait, in the same way as far loads.

use super::footprint::Footprint;
use super::kernel::{DramAddress, Job, Kernel, TensorId, View, Write};
use crate::isa::EuId;
use std::collections::BTreeMap;
use std::ops::Range;

/// The segments of a command on one core.
#[derive(Clone, Debug)]
pub struct CommandSegments {
    /// The position of the command in the block, from 0.
    pub position: i32,
    pub segments: Range<usize>,
    /// OCM addresses of the 32-bit values that are not 0 if the command runs.
    pub words: Vec<u32>,
    /// The table with the addresses of the arguments. The first segment loads it.
    pub table: TensorId,
    /// OCM addresses of the pointers to the inputs that no kernel of the block writes.
    pub fixed: Vec<u32>,
}

/// A part of a resident block on one core.
#[derive(Clone, Debug)]
pub enum BlockPart {
    Command(CommandSegments),
    /// `host` is the segment that can load data before the kernel waits.
    Stop {
        segments: Range<usize>,
        host: usize,
    },
}

impl BlockPart {
    fn segments(&self) -> &Range<usize> {
        match self {
            Self::Command(command) => &command.segments,
            Self::Stop { segments, .. } => segments,
        }
    }

    fn host(&self) -> usize {
        match self {
            Self::Command(command) => command.segments.end - 1,
            Self::Stop { host, .. } => *host,
        }
    }

    fn is_stop(&self) -> bool {
        matches!(self, Self::Stop { .. })
    }
}

/// The most bytes that each unit loads for a command before it starts.
#[derive(Clone, Debug)]
pub struct AheadLimits {
    /// In the command before, for each part of the block.
    pub near: Vec<u32>,
    /// In the command before that one, for each part of the block.
    pub far: Vec<u32>,
    /// At a stop, for each of the two commands after it.
    pub stop: u32,
}

impl CommandSegments {
    /// Whether no command changes the data at an address. `offset` is the tensor that the
    /// address depends on.
    fn is_fixed(&self, from: &DramAddress, offset: Option<TensorId>) -> bool {
        match offset {
            Some(tensor) => tensor == self.table && self.fixed.contains(&from.pointer_at),
            // Only a constant has an address that depends on no tensor.
            None => true,
        }
    }
}

/// Loads that run in the last segment of the command before, if all `words` are not 0.
#[derive(Clone, Debug)]
pub struct Ahead {
    pub words: Vec<u32>,
    /// The load of the table of addresses, which the other loads use.
    pub table: (EuId, Job),
    /// Loads that can also run in the last segment of the command before that one.
    pub far: Vec<(EuId, Job)>,
    pub loads: Vec<(EuId, Job)>,
    /// The position of the command in the block. It is not 0.
    pub command: i32,
    /// The segment before the command in the block has the loads.
    pub after_last: bool,
}

/// A segment from which a core can go to the next command, past other segments of its command.
#[derive(Clone, Debug)]
pub struct Exit {
    /// OCM addresses of the flags of these other segments. The segment is the last one of its
    /// command if all of them are 0.
    pub zeros: Vec<u32>,
    /// The first segment of the next command, which uses the loads.
    pub to: usize,
}

impl Ahead {
    /// Take loads from the start of `jobs`, with at most `most` bytes for each unit. Gives them
    /// and the other jobs. `busy` is the memory that the segment before uses.
    fn take(
        jobs: &[(EuId, Job)],
        command: &CommandSegments,
        busy: &Footprint,
        most: u32,
    ) -> Option<(Self, Vec<(EuId, Job)>)> {
        let mut table = None;
        let mut loads = Vec::new();
        let mut rest = Vec::new();
        let mut earlier = Footprint::default();
        let mut bytes: BTreeMap<u8, u32> = BTreeMap::new();
        for (eu, job) in jobs {
            let used = bytes.entry(*eu as u8).or_default();
            match job {
                Job::Load {
                    from,
                    offset,
                    after: None,
                    source,
                    to,
                } if from.start.is_none()
                    && from.offset_at.is_none()
                    && !busy.uses_ocm(&to.view)
                    && !earlier.uses_ocm(&to.view) =>
                {
                    let size = to.view.bytes();
                    if to.tensor == command.table && table.is_none() {
                        table = Some((*eu, job.clone()));
                        continue;
                    }
                    let is_known = command.is_fixed(from, *offset);
                    if is_known && *used + size <= most {
                        *used += size;
                        loads.push((*eu, job.clone()));
                        continue;
                    }
                    // The device checks the CRC of the full transfer.
                    let free = if is_known && from.crc == 0 {
                        most - *used
                    } else {
                        0
                    };
                    if let Some(copies) = View::split_copy(source, &to.view, free) {
                        let [first, second] = copies.map(|(source, view)| Job::Load {
                            from: *from,
                            offset: *offset,
                            after: None,
                            source,
                            to: Write {
                                tensor: to.tensor,
                                view,
                            },
                        });
                        *used = most;
                        loads.push((*eu, first));
                        earlier.add(&second);
                        rest.push((*eu, second));
                        continue;
                    }
                }
                _ => {}
            }
            earlier.add(job);
            rest.push((*eu, job.clone()));
        }
        let ahead = Self {
            words: command.words.clone(),
            table: table?,
            far: Vec::new(),
            loads,
            command: command.position,
            after_last: true,
        };
        (!ahead.loads.is_empty()).then_some((ahead, rest))
    }
}

impl Kernel {
    /// Let the first loads of each command run during the command before it, one command earlier,
    /// or at a stop. The loads that run earlier come first.
    pub fn load_ahead(&mut self, parts: &[BlockPart], limits: &AheadLimits) {
        let mut firsts = Vec::new();
        let mut all = Vec::new();
        // The segment that loads, and the first segment of the command that it loads for.
        let mut hosts = Vec::new();
        let mut exits = Vec::new();
        for (at, part) in parts.iter().enumerate().skip(1) {
            let BlockPart::Command(next) = part else {
                continue;
            };
            let before = &parts[at - 1];
            let first = next.segments.start;
            let after_last = self.can_load(before, next);
            let own_exits = match before {
                BlockPart::Command(before)
                    if before.segments.end == first && self.always_starts(&next.segments) =>
                {
                    self.exits_of(&before.segments)
                }
                _ => Vec::new(),
            };
            if !after_last && own_exits.is_empty() {
                continue;
            }
            let jobs = &self.segments()[first];
            let source = match before {
                BlockPart::Stop { .. } => Some(before),
                BlockPart::Command(between) => {
                    let source = at.checked_sub(2).map(|at| &parts[at]);
                    source.filter(|source| self.can_load(source, between))
                }
            };
            let mut early = None;
            if let Some(source) = source {
                let host = source.host();
                let busy = self.footprint(host..first);
                let most = match source {
                    BlockPart::Stop { .. } => limits.stop,
                    BlockPart::Command(_) => limits.far[at],
                };
                early = Ahead::take(jobs, next, &busy, most).map(|taken| (host, taken));
            }
            let most = if before.is_stop() { 0 } else { limits.near[at] };
            let mut busy = Footprint::default();
            let last = after_last.then_some(first - 1);
            for host in own_exits.iter().map(|(host, _)| *host).chain(last) {
                let jobs = &self.segments()[host];
                jobs.iter().for_each(|(_, job)| busy.add(job));
            }
            let Some((host, (mut ahead, rest))) = early else {
                let taken = Ahead::take(jobs, next, &busy, most);
                if let Some((mut ahead, rest)) = taken {
                    ahead.after_last = after_last;
                    exits.extend(own_exits.into_iter().map(|exit| (exit, first)));
                    firsts.push(first);
                    all.push((ahead, rest));
                }
                continue;
            };
            hosts.push((host, first));
            ahead.far = std::mem::take(&mut ahead.loads);
            let mut left = vec![ahead.table.clone()];
            left.extend(rest);
            let rest = match Ahead::take(&left, next, &busy, most) {
                Some((near, rest)) => {
                    ahead.loads = near.loads;
                    rest
                }
                None => left.split_off(1),
            };
            ahead.after_last = after_last;
            exits.extend(own_exits.into_iter().map(|exit| (exit, first)));
            firsts.push(first);
            all.push((ahead, rest));
        }
        // The last one first, so that the numbers of the other segments do not change.
        for (&first, (ahead, rest)) in firsts.iter().zip(all).rev() {
            self.add_alternative(first, ahead, rest);
        }
        let moved = |at: usize| at + firsts.iter().filter(|&&first| first < at).count();
        for (host, first) in hosts {
            let key = moved(first) + 1;
            self.set_far(moved(host), key);
            // The core can run the other first segment of the command in place of this one.
            if firsts.contains(&host) {
                self.set_far(moved(host) + 1, key);
            }
        }
        for ((host, zeros), first) in exits {
            let to = moved(first) + 1;
            let exit = Exit { zeros, to };
            if firsts.contains(&host) {
                self.set_exit(moved(host) + 1, exit.clone());
            }
            self.set_exit(moved(host), exit);
        }
    }

    /// The segments of a command that can be the last ones that run, without the last one in the
    /// block. Each has the flags that are all 0 then.
    fn exits_of(&self, command: &Range<usize>) -> Vec<(usize, Vec<u32>)> {
        let mut exits = Vec::new();
        for host in command.start..command.end - 1 {
            let mut channels = self.channels().range(host + 1..=command.end);
            if channels.next().is_some() || self.until().contains_key(&host) {
                continue;
            }
            let Some(zeros) = self.flags_after(host, command.end) else {
                continue;
            };
            // The test occurs while the jobs of the segment run.
            let used = self.footprint(host..host + 1);
            let writes = |&flag: &u32| used.writes_ocm(&View::line(flag, size_of::<u32>() as u32));
            if !zeros.iter().any(writes) {
                exits.push((host, zeros));
            }
        }
        exits
    }

    /// The flags of all segments from `host` to `end`. None if one of them always runs after
    /// `host`.
    fn flags_after(&self, host: usize, end: usize) -> Option<Vec<u32>> {
        let mut flags = Vec::new();
        let mut at = host + 1;
        while at < end {
            let whens = self.when().iter().filter(|when| when.segments.start == at);
            let longest = whens.max_by_key(|when| when.segments.end)?;
            flags.push(longest.word);
            at = longest.segments.end;
        }
        Some(flags)
    }

    fn footprint(&self, segments: Range<usize>) -> Footprint {
        Footprint::of(self.segments()[segments].iter().flatten())
    }

    /// Whether a part of the block can load data for the command after it.
    fn can_load(&self, before: &BlockPart, next: &CommandSegments) -> bool {
        before.segments().end == next.segments.start
            && self.ends_once(before.segments())
            && self.always_starts(&next.segments)
    }

    /// Whether a command runs its last segment at most one time, and no channel comes after it.
    fn ends_once(&self, command: &Range<usize>) -> bool {
        !self.until().contains_key(&(command.end - 1))
            && !self.channels().contains_key(&command.end)
    }

    /// Whether a command always runs its first segment one time.
    fn always_starts(&self, command: &Range<usize>) -> bool {
        let is_part = |when: &Range<usize>| when.start == command.start && when.end < command.end;
        !self.when().iter().any(|when| is_part(&when.segments))
            && !self.until().contains_key(&command.start)
    }
}
