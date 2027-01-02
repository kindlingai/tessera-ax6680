//! Loads of a command that run while the command before it still calculates.
//!
//! The SDMA units have no work between the last load of a command and its stores. The first loads
//! of the next command can run there, if no kernel of the block writes their data, and if the last
//! segment does not use their OCM. All other jobs of the next command wait as before.
//!
//! The far loads of a command run one command earlier, if no segment of the command between uses
//! their OCM. The host can skip each command. Thus the command between loads the same data again
//! if the far loads did not run.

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
        };
        (!ahead.loads.is_empty()).then_some((ahead, rest))
    }
}

impl Kernel {
    /// Let the first loads of each command run during the command before it, with at most `most`
    /// bytes for each unit. `far` has the same limit of each command for the loads that run one
    /// command earlier. They come first.
    pub fn load_ahead(&mut self, commands: &[CommandSegments], most: u32, far: &[u32]) {
        let mut firsts = Vec::new();
        let mut all = Vec::new();
        // The last segment of a command, and the first segment of the command that it loads for.
        let mut hosts = Vec::new();
        for (at, next) in commands.iter().enumerate().skip(1) {
            let before = &commands[at - 1];
            let first = next.segments.start;
            if !self.can_load(before, next) {
                continue;
            }
            let jobs = &self.segments()[first];
            let mut early = None;
            if at > 1 && self.can_load(&commands[at - 2], before) {
                let host = commands[at - 2].segments.end - 1;
                let busy = self.footprint(host..before.segments.end);
                early = Ahead::take(jobs, next, &busy, far[at]).map(|taken| (host, taken));
            }
            let busy = self.footprint(first - 1..first);
            let Some((host, (mut ahead, rest))) = early else {
                let taken = Ahead::take(jobs, next, &busy, most);
                if let Some(taken) = taken {
                    firsts.push(first);
                    all.push(taken);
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
    }

    fn footprint(&self, segments: Range<usize>) -> Footprint {
        Footprint::of(self.segments()[segments].iter().flatten())
    }

    /// Whether the last segment of a command can load data for the command after it.
    fn can_load(&self, before: &CommandSegments, next: &CommandSegments) -> bool {
        before.segments.end == next.segments.start
            && self.always_ends(&before.segments)
            && self.always_starts(&next.segments)
    }

    /// Whether a command always runs its last segment one time, and no channel comes after it.
    fn always_ends(&self, command: &Range<usize>) -> bool {
        let is_part = |when: &Range<usize>| when.end == command.end && when.start > command.start;
        !self.when().iter().any(|when| is_part(&when.segments))
            && !self.until().contains_key(&(command.end - 1))
            && !self.channels().contains_key(&command.end)
    }

    /// Whether a command always runs its first segment one time.
    fn always_starts(&self, command: &Range<usize>) -> bool {
        let is_part = |when: &Range<usize>| when.start == command.start && when.end < command.end;
        !self.when().iter().any(|when| is_part(&when.segments))
            && !self.until().contains_key(&command.start)
    }
}
