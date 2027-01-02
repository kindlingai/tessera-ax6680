//! A kernel in the numeric simulator, with memory for each of its tensors.
use npu_client::protocol::Range;
use npu_sim::exec::{Chip, Dram, Kernel, Memory, ADDRESS_UNIT};
use npu_sim::timing::Branches;
use npu_tinyc::asm::{write_axmodel, Module};

pub struct Simulator {
    memory: Memory,
    kernel: Kernel,
    arguments: Vec<u64>,
}

impl Simulator {
    pub fn new(module: &Module) -> Self {
        let axmodel = write_axmodel(module).expect("a kernel");
        let kernel = Kernel::from_axmodel(&axmodel).expect("an image");
        let memory = Memory::new();
        let regions = kernel.inputs().iter().chain(kernel.outputs());
        let block = |bytes| memory.alloc(bytes, ADDRESS_UNIT, false).expect("memory").0;
        let arguments = regions.map(|region| block(region.bytes)).collect();
        Self {
            memory,
            kernel,
            arguments,
        }
    }

    pub fn alloc(&mut self, bytes: u64) -> u64 {
        let block = self.memory.alloc(bytes, ADDRESS_UNIT, false);
        block.expect("memory").0
    }

    pub fn write(&mut self, address: u64, data: &[u8]) {
        self.memory.write(address, data).expect("a buffer");
    }

    pub fn read(&self, address: u64, bytes: usize) -> Vec<u8> {
        let mut out = vec![0; bytes];
        self.memory.read(address, &mut out).expect("a buffer");
        out
    }

    /// The address and the size of a tensor.
    pub fn tensor(&self, name: &str) -> (u64, usize) {
        let mut regions = self.kernel.inputs().iter().chain(self.kernel.outputs());
        let index = regions.position(|region| region.name == name);
        let index = index.expect(name);
        let regions = self.kernel.inputs().iter().chain(self.kernel.outputs());
        let sizes: Vec<_> = regions.map(|region| region.bytes as usize).collect();
        (self.arguments[index], sizes[index])
    }

    pub fn set(&mut self, name: &str, data: &[u8]) {
        let (address, bytes) = self.tensor(name);
        assert_eq!(bytes, data.len(), "{name}");
        self.write(address, data);
    }

    pub fn fp32(&self, name: &str) -> Vec<f32> {
        let (address, bytes) = self.tensor(name);
        let data = self.read(address, bytes);
        let words = data.chunks_exact(4);
        words
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    pub fn bf16(&self, name: &str) -> Vec<f32> {
        let (address, bytes) = self.tensor(name);
        let data = self.read(address, bytes);
        let values = data.chunks_exact(2);
        values
            .map(|b| f32::from_le_bytes([0, 0, b[0], b[1]]))
            .collect()
    }

    /// Run the kernel with a host that can work before each load of the start of `command`.
    pub fn run_with_host(&mut self, work: &mut dyn FnMut(&mut Memory)) -> Branches {
        let command = self.tensor("command").0;
        let mut dram = Hosted {
            memory: &mut self.memory,
            command,
            work,
        };
        Chip::default()
            .run(&self.kernel, &self.arguments, &mut dram)
            .expect("a run")
    }

    /// Run the kernel. Gives the branches that it took.
    pub fn run(&mut self) -> Branches {
        Chip::default()
            .run(&self.kernel, &self.arguments, &mut self.memory)
            .expect("a run")
    }
}

/// Memory that the host and a kernel use together.
struct Hosted<'a> {
    memory: &'a mut Memory,
    command: u64,
    work: &'a mut dyn FnMut(&mut Memory),
}

impl Dram for Hosted<'_> {
    fn check(&mut self, address: u64, bytes: u64) -> Result<(), String> {
        self.memory.check(address, bytes)
    }

    fn read(&mut self, ranges: Vec<Range>) -> Result<Vec<u8>, String> {
        if ranges.first().is_some_and(|r| r.address == self.command) {
            (self.work)(self.memory);
        }
        self.memory.read_all(&ranges)
    }

    fn write(&mut self, ranges: Vec<Range>, data: Vec<u8>) -> Result<(), String> {
        self.memory.write_all(&ranges, &data)
    }
}

/// The values must be exact in bf16.
pub fn bf16(values: &[f32]) -> Vec<u8> {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()[2..].to_vec());
    bytes.collect()
}
