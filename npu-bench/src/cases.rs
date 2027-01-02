//! Kernels from the compiler, with the checksums of their correct output.
use npu_tinyc::asm::{ElementType, Module};
use npu_tinyc::compile::{CodeTable, Error, FloatType, Format, Fused, MatMul, Source, Stage};
use npu_tinyc::DEFAULT_S4_LUT_FP8_E4M3;

/// A kernel, and CRC-32/MPEG-2 of each output in the order of the container.
pub struct Case {
    pub name: &'static str,
    pub kernel: fn() -> Result<Module, Error>,
    pub outputs: &'static [u32],
}

const G128: Format = Format::group128(DEFAULT_S4_LUT_FP8_E4M3, FloatType::Bf16);
const NVFP4: Format = Format::Nvfp4 {
    results: FloatType::Bf16,
};

const fn s8(scale: f32) -> Format {
    Format::S8 { scale }
}

const fn matmul(cores: u32, batch: u32, inputs: u32, outputs: u32, format: Format) -> MatMul {
    MatMul {
        cores,
        batch,
        inputs,
        outputs,
        format,
        codes: None,
    }
}

/// Each code of the table has a different set of weights.
fn code_table() -> CodeTable {
    let mut table = [0; 256];
    for (code, weights) in (0u16..).zip(&mut table) {
        *weights = code.wrapping_mul(40503) ^ 0x5a3c;
    }
    CodeTable(table)
}

/// Stages with their input and output. Weights and scales have the number of the stage.
fn fused(stages: &[(MatMul, &str, &str)]) -> Result<Module, Error> {
    let mut kernel = Fused {
        name: "fused".into(),
        stages: Vec::new(),
        outputs: Vec::new(),
    };
    for (index, (matmul, input, output)) in stages.iter().enumerate() {
        let scales = !matches!(matmul.format, Format::S8 { .. });
        kernel.outputs.push(output.to_string());
        kernel.stages.push(Stage {
            matmul: *matmul,
            input: input.to_string(),
            weights: format!("w{index}"),
            scales: scales.then(|| format!("s{index}")),
            output: output.to_string(),
        });
    }
    kernel.module()
}

macro_rules! cases {
    ($($name:ident = $kernel:expr, [$($crc:literal),*];)*) => {
        pub const CASES: &[Case] = &[$(Case {
            name: stringify!($name),
            kernel: || $kernel,
            outputs: &[$($crc),*],
        }),*];
    };
}

cases! {
    s8_1c_b1_1024x1024 = matmul(1, 1, 1024, 1024, s8(0.02)).module(), [0xa0e2_93f5];
    s8_4c_b8_2048x4096 = matmul(4, 8, 2048, 4096, s8(0.015)).module(), [0xe8e2_0a78];
    s8_4c_b64_2048x4096 = matmul(4, 64, 2048, 4096, s8(0.015)).module(), [0x1611_2e22];
    s8_4c_b256_2048x4096 = matmul(4, 256, 2048, 4096, s8(0.015)).module(), [0x22a5_73ef];
    s8_4c_b256_3072x2048 = matmul(4, 256, 3072, 2048, s8(0.015)).module(), [0x2c2d_bec3];
    s8_4c_b2048_2048x1024 = matmul(4, 2048, 2048, 1024, s8(0.015)).module(), [0xc335_6806];
    g128_1c_b12_1024x256 = matmul(1, 12, 1024, 256, G128).module(), [0x999f_7317];
    g128_4c_b1_2048x8192 = matmul(4, 1, 2048, 8192, G128).module(), [0x6971_e82a];
    g128_4c_b64_4096x2048 = matmul(4, 64, 4096, 2048, G128).module(), [0xc702_a680];
    g128_codes_4c_b64_2048x1024 = MatMul {
        codes: Some(code_table()),
        ..matmul(4, 64, 2048, 1024, G128)
    }
    .module(), [0xbe0a_937e];
    nvfp4_4c_b64_2048x4096 = matmul(4, 64, 2048, 4096, NVFP4).module(), [0xd56d_551f];
    nvfp4_4c_b256_3072x2048 = matmul(4, 256, 3072, 2048, NVFP4).module(), [0x755d_81de];
    fused_s8_gate_up_down = fused(&[
        (matmul(4, 64, 2048, 4096, s8(0.015)), "x", "gate"),
        (matmul(4, 64, 2048, 4096, s8(0.006)), "x", "up"),
        (matmul(4, 64, 4096, 2048, s8(0.0035)), "gate", "down"),
    ]), [0x1611_2e22, 0xb27f_19cd, 0xeba4_14ef];
    fused_g128_gate_up_down = fused(&[
        (matmul(4, 64, 2048, 4096, G128), "x", "gate"),
        (matmul(4, 64, 2048, 4096, G128), "x", "up"),
        (matmul(4, 64, 4096, 2048, G128), "gate", "down"),
    ]), [0xdfd2_0169, 0xcad0_b658, 0x1ef0_cbc5];
    fused_s8_chain = fused(&[
        (matmul(4, 64, 2048, 2048, s8(0.008)), "x", "y"),
        (matmul(4, 64, 2048, 2048, s8(0.008)), "y", "z"),
    ]), [0xb2b2_2f48, 0xb690_0b90];
    g128_1c_b12_128x256 = matmul(1, 12, 128, 256, G128).module(), [0x6435_2c7f];
    nvfp4_1c_b12_640x256 = matmul(1, 12, 640, 256, NVFP4).module(), [0x1b0a_3fc3];
    silu_gate_nvfp4_1c_b12 = mxk("silu_gate_nvfp4.mxk", &[]), [0xb694_8cb5];
    mxk_nvfp4_4c_b64_2048x4096 = mxk(
        "matmul_nvfp4.mxk",
        &["n_cores=4", "batch=64", "inputs=2048", "outputs=4096"],
    ), [0xd56d_551f];
    mxk_nvfp4_4c_b64_2048x4096_joined = mxk(
        "matmul_nvfp4.mxk",
        &["n_cores=4", "batch=64", "inputs=2048", "outputs=4096", "joined=4", "sum_buffers=4"],
    ), [0xd56d_551f];
    experts_nvfp4_1c_3 = mxk("experts_nvfp4.mxk", &["n_cores=1", "experts=3"]), [0x64ff_6113];
    experts_nvfp4_4c_9 = mxk("experts_nvfp4.mxk", &[]), [0xc890_101d, 0x644b_1e9f];
    echo_100 = mxk("echo.mxk", &["n_cores=1", "times=100"]), [0x4736_4e55];
}

macro_rules! files {
    ($($name:literal),*) => {
        [$(($name, include_str!(concat!("../kernels/", $name)))),*]
    };
}

/// The kernels of the cases, and the files that they include.
const FILES: [(&str, &str); 7] = files![
    "echo.mxk",
    "experts.mxk",
    "experts_nvfp4.mxk",
    "matmul.mxk",
    "matmul_nvfp4.mxk",
    "nvfp4.mxk",
    "silu_gate_nvfp4.mxk"
];

fn mxk(name: &str, definitions: &[&str]) -> Result<Module, Error> {
    let read = |name: &str| {
        let file = FILES.iter().find(|(file, _)| *file == name);
        let (_, text) = file.ok_or_else(|| format!("no file has the name {name}"))?;
        Ok(text.to_string())
    };
    Source::with_files(&read(name)?, &read)?.module(definitions)
}

/// The `xorshift64*` generator.
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    }

    /// An integer from `low` to `high`, without `high`.
    fn range(&mut self, low: i32, high: i32) -> i32 {
        let span = u64::from(high.abs_diff(low));
        low + ((u64::from(self.next()) * span) >> 32) as i32
    }

    /// Random values that keep the results of a matmul in the range of its output type.
    pub fn fill(&mut self, element: ElementType, bytes: &mut [u8]) -> Result<(), String> {
        match element {
            ElementType::U8 | ElementType::S32 => bytes.fill_with(|| self.next() as u8),
            ElementType::S8 => bytes.fill_with(|| self.range(-20, 21) as u8),
            // From 0.0625 to 1.875.
            ElementType::FP8_E4M3 => bytes.fill_with(|| self.range(0x18, 0x40) as u8),
            ElementType::BF16 => {
                for value in bytes.chunks_exact_mut(2) {
                    let bits = (self.range(-256, 257) as f32 / 128.0).to_bits();
                    value.copy_from_slice(&((bits >> 16) as u16).to_le_bytes());
                }
            }
            ElementType::FP32 => {
                for value in bytes.chunks_exact_mut(4) {
                    let scale = self.range(32, 320) as f32 / 16384.0;
                    value.copy_from_slice(&scale.to_le_bytes());
                }
            }
            other => return Err(format!("no random values for {}", other.name())),
        }
        Ok(())
    }
}
