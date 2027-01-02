//! The memory that jobs use.

use super::kernel::{DramAddress, Job, Pass, SelectedRows, View, POINTER_BYTES};
use crate::isa::EuId;
use std::ops::Range;

/// Bytes of one DRAM tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DramPart {
    /// OCM address of the pointer to the tensor.
    pub pointer_at: u32,
    /// From the first byte to the last one. None if the kernel calculates the address.
    pub bytes: Option<Range<u64>>,
}

impl DramPart {
    fn new(address: &DramAddress, view: &View) -> Self {
        Self {
            pointer_at: address.pointer_at,
            bytes: address.start.is_none().then(|| extent(view)),
        }
    }

    fn rows(rows: &SelectedRows) -> Self {
        Self {
            pointer_at: rows.base.pointer_at,
            bytes: None,
        }
    }
}

/// The first byte of a view in DRAM, and the byte after the last one. A stride has a sign.
fn extent(view: &View) -> Range<u64> {
    let (mut first, mut last) = (u64::from(view.address), u64::from(view.address));
    for level in &view.loops {
        let step = i64::from(level.stride as i32) * i64::from(level.count - 1);
        first = first.saturating_add_signed(step.min(0));
        last = last.saturating_add_signed(step.max(0));
    }
    first..last + u64::from(view.line_bytes)
}

/// The DRAM and the OCM that a list of jobs uses.
#[derive(Clone, Debug, Default)]
pub struct Footprint {
    pub loads: Vec<DramPart>,
    pub stores: Vec<DramPart>,
    ocm: Vec<View>,
    /// The part of `ocm` that the jobs write.
    written: Vec<View>,
}

impl Footprint {
    pub fn of<'a>(jobs: impl IntoIterator<Item = &'a (EuId, Job)>) -> Self {
        let mut all = Self::default();
        for (_, job) in jobs {
            all.add(job);
        }
        all
    }

    pub fn add(&mut self, job: &Job) {
        match job {
            Job::Load {
                from, source, to, ..
            } => {
                self.loads.push(DramPart::new(from, source));
                self.address(from);
                self.write(&to.view);
            }
            Job::Store {
                from, to, target, ..
            } => {
                self.stores.push(DramPart::new(to, target));
                self.address(to);
                self.ocm.push(from.view.clone());
            }
            Job::Gather { rows, to, .. } => {
                self.loads.push(DramPart::rows(rows));
                self.selected(rows);
                self.write(&to.view);
            }
            Job::Scatter { from, rows, .. } => {
                self.stores.push(DramPart::rows(rows));
                self.selected(rows);
                self.ocm.push(from.view.clone());
            }
            Job::Conv(job) => {
                let views = [&job.weights.view, &job.params.view, &job.input.view];
                self.ocm.extend(views.into_iter().cloned());
                self.write(&job.output.view);
                if let Pass::Last { sums } = &job.pass {
                    self.ocm.push(sums.view.clone());
                }
            }
            Job::Lookup(job) => {
                let views = [&job.table.view, &job.codes.view];
                self.ocm.extend(views.into_iter().cloned());
                self.write(&job.output.view);
            }
            Job::Vector(job) => {
                let inputs = job.inputs.iter().map(|(_, read)| read.view.clone());
                self.ocm.extend(inputs);
                self.write(&job.output.1.view);
            }
            Job::Function(job) => {
                let inputs = job.inputs().into_iter().map(|(_, (_, read))| &read.view);
                self.ocm.extend(inputs.cloned());
                self.ocm.push(job.table.view.clone());
                self.write(&job.output.1.view);
            }
            Job::Arrange(job) => {
                self.ocm.push(job.input.view.clone());
                self.write(&job.output.view);
            }
            // It uses only the table of DRAM pointers, which does not change.
            Job::Exchange(_) => {}
        }
    }

    fn write(&mut self, view: &View) {
        self.ocm.push(view.clone());
        self.written.push(view.clone());
    }

    /// The words in OCM from which a stream gets a DRAM address.
    fn address(&mut self, address: &DramAddress) {
        self.ocm.push(View::line(address.pointer_at, POINTER_BYTES));
        let word = size_of::<u32>() as u32;
        let words = address.offset_at.into_iter();
        let words = words.chain(address.start.map(|(_, at)| at));
        self.ocm.extend(words.map(|at| View::line(at, word)));
    }

    fn selected(&mut self, rows: &SelectedRows) {
        self.address(&rows.base);
        self.ocm.push(rows.order.view.clone());
    }

    /// Whether a job writes one of these bytes.
    pub fn writes_ocm(&self, view: &View) -> bool {
        self.written.iter().any(|written| written.overlaps(view))
    }

    /// Whether a job reads or writes one of these bytes.
    pub fn uses_ocm(&self, view: &View) -> bool {
        self.ocm.iter().any(|used| used.overlaps(view))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::kernel::{Kernel, Loop, Read, TensorId, Write};

    const POINTER: u32 = 0x40;

    fn address(start: Option<(TensorId, u32)>) -> DramAddress {
        DramAddress {
            pointer_at: POINTER,
            offset_at: None,
            start,
            crc: 0,
        }
    }

    /// A copy of two rows of 64 bytes from row 1 of a tensor, and a store of the first row.
    fn jobs(start: Option<(TensorId, u32)>) -> [(EuId, Job); 2] {
        let tensor = Kernel::default().tensor_id();
        let rows = |address, stride| View {
            address,
            line_bytes: 64,
            loops: vec![Loop { stride, count: 2 }],
        };
        let load = Job::Load {
            from: address(start),
            offset: None,
            after: None,
            source: rows(256, 256),
            to: Write {
                tensor,
                view: rows(0x1000, 128),
            },
        };
        let store = Job::Store {
            from: Read {
                tensor,
                view: View::line(0x1000, 64),
            },
            to: address(None),
            offset: None,
            after: None,
            target: View::line(0, 64),
        };
        [(EuId::Sdma0, load), (EuId::Sdma0, store)]
    }

    #[test]
    fn a_footprint_has_the_bytes_of_each_transfer() {
        let used = Footprint::of(&jobs(None));
        let part = |bytes| DramPart {
            pointer_at: POINTER,
            bytes,
        };
        assert_eq!(used.loads, [part(Some(256..256 + 256 + 64))]);
        assert_eq!(used.stores, [part(Some(0..64))]);
        for (at, is_used) in [(0x1000, true), (0x1040, false), (0x1080, true)] {
            assert_eq!(used.uses_ocm(&View::line(at, 64)), is_used, "{at:#x}");
            assert_eq!(used.writes_ocm(&View::line(at, 64)), is_used, "{at:#x}");
        }
        let pointer = View::line(POINTER, 4);
        assert!(used.uses_ocm(&pointer) && !used.writes_ocm(&pointer));
    }

    #[test]
    fn a_calculated_address_has_no_known_bytes() {
        let start_at = 0x2000;
        let used = Footprint::of(&jobs(Some((Kernel::default().tensor_id(), start_at))));
        assert_eq!(used.loads[0].bytes, None);
        assert!(used.uses_ocm(&View::line(start_at, 4)));
    }
}
