//! Products with 4-bit weights and group scales.
use crate::simulator::{bf16, Simulator};
use npu_sim::fp8_e4m3_to_f32;
use npu_tinyc::asm::Module;
use npu_tinyc::compile::{FloatType, Format, MatMul, Source};
use npu_tinyc::pack_lut_fp8_e4m3;

const VALUES: [f32; 16] = [
    -8.0, -5.5, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.625, 1.125, 1.75, 2.5, 3.5, 5.0, 9.0,
];
const PRODUCT_OUTPUTS: usize = 128;
const GROUP: usize = 16;

/// Run a kernel. `inputs` has the data of each input of the module. The byte offsets stay 0.
fn run(module: &Module, inputs: &[&[u8]]) -> Vec<f32> {
    let mut simulator = Simulator::new(module);
    for (input, data) in module.inputs.iter().zip(inputs) {
        simulator.set(&input.name, data);
    }
    simulator.run();
    simulator.fp32(&module.outputs[0].name)
}

/// Activations, weight codes and scales, and the product of them.
struct Example {
    activations: Vec<u8>,
    codes: Vec<u8>,
    scales: Vec<u8>,
    product: Vec<f32>,
}

fn example(batch: usize, inputs: usize, outputs: usize) -> Example {
    // The values are small multiples of powers of two, so fp32 sums are exact.
    let activation = |row: usize, input: usize| ((row * 7 + input * 3) % 17) as f32 - 8.0;
    let code = |output: usize, input: usize| (output * 5 + input * 11 + input / 16) % 16;
    let scale = |output: usize, group: usize| 0x30 + ((output * 3 + group * 5) % 16) as u8;
    let mut activations = Vec::new();
    let mut product = Vec::new();
    for row in 0..batch {
        for input in 0..inputs {
            activations.extend(&activation(row, input).to_le_bytes()[2..]);
        }
        for output in 0..outputs {
            let mut sum = 0.0;
            for input in 0..inputs {
                // The code is a signed number, and the table starts at the code -8.
                let value = VALUES[(code(output, input) + 8) % 16];
                let scale = fp8_e4m3_to_f32(scale(output, input / GROUP));
                sum += activation(row, input) * value * scale;
            }
            product.push(sum);
        }
    }
    let mut codes = Vec::new();
    for output in 0..outputs {
        for input in (0..inputs).step_by(2) {
            codes.push((code(output, input) | code(output, input + 1) << 4) as u8);
        }
    }
    let mut scales = Vec::new();
    for first in (0..outputs).step_by(PRODUCT_OUTPUTS) {
        for group in 0..inputs / GROUP {
            scales.extend((first..first + PRODUCT_OUTPUTS).map(|output| scale(output, group)));
        }
    }
    Example {
        activations,
        codes,
        scales,
        product,
    }
}

impl Example {
    fn check(&self, module: &Module) {
        let out = run(module, &[&self.activations, &self.codes, &self.scales]);
        assert!(out == self.product, "the product is not correct");
    }
}

#[test]
fn a_matmul_uses_a_table_and_a_scale_for_each_16_inputs() {
    let matmul = MatMul {
        cores: 4,
        batch: 3,
        inputs: 2048,
        outputs: 1024,
        format: Format::group16(
            pack_lut_fp8_e4m3(&VALUES).expect("a table"),
            FloatType::Fp32,
        ),
        codes: None,
    };
    example(3, 2048, 1024).check(&matmul.module().expect("a module"));
}

/// The parameter buffer holds the FP32 scales of fewer inputs than the weight buffer.
#[test]
fn a_matmul_divides_scales_that_do_not_fit_in_a_bank() {
    let table = pack_lut_fp8_e4m3(&VALUES).expect("a table");
    let format = Format::named("g16_fp32", table, FloatType::Fp32);
    let matmul = MatMul {
        cores: 1,
        batch: 3,
        inputs: 1024,
        outputs: 256,
        format: format.expect("a format"),
        codes: None,
    };
    let mut example = example(3, 1024, 256);
    let scales = example.scales.iter();
    example.scales = scales
        .flat_map(|&scale| fp8_e4m3_to_f32(scale).to_le_bytes())
        .collect();
    example.check(&matmul.module().expect("a module"));
}

/// The weights of the core do not fit in OCM together, so loads wait for products.
#[test]
fn a_matmul_can_use_its_weight_buffers_again() {
    let matmul = MatMul {
        cores: 1,
        batch: 1,
        inputs: 1024,
        outputs: 16384,
        format: Format::group16(
            pack_lut_fp8_e4m3(&VALUES).expect("a table"),
            FloatType::Fp32,
        ),
        codes: None,
    };
    example(1, 1024, 16384).check(&matmul.module().expect("a module"));
}

const PRODUCT: &str = "kernel product
param table = [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7]
input a bf16[2, 768]
input w s4[128, 768]
input scales fp8[48, 128]
output out fp32[2, 128]
segment {
    x = load a
    weights = load w
    params = dau.add_zeros(load scales)
    buffer y fp32[2, 128]
    y[:] = conv.g16(x, weights, params, table)
    out[:] = store y
}
";

#[test]
fn a_source_can_have_the_table_as_a_parameter() {
    let source = Source::parse(PRODUCT).expect("a source");
    let module = source.module(&[&format!("table={VALUES:?}")]);
    example(2, 768, 128).check(&module.expect("a module"));
}

#[test]
fn incorrect_tables_are_errors() {
    let build = |text: &str, table: &str| Source::parse(text)?.module(&[table]).map(|_| ());
    let long = |last: &str| format!("table=[{}{last}]", "0, ".repeat(15));
    for (table, error) in [
        (long("0.3"), "fp8 cannot hold 0.3"),
        ("table=[1, 2]".into(), "table must be a list of 16 numbers"),
        ("table=1".into(), "table must be a list of 16 numbers"),
        ("table=[1, x]".into(), "is not <name>=<number>"),
    ] {
        let found = build(PRODUCT, &table).expect_err(error);
        assert!(found.to_string().contains(error), "{found}");
    }
    let text = PRODUCT.replace("conv.g16", "conv.nvfp4");
    let found = build(&text, &long("0")).expect_err("a format with fixed values");
    assert!(found.to_string().contains("does not use a list"), "{found}");
}

/// Each product has weights of 1 and one activation in each row, so the results are scales.
#[test]
fn products_have_the_scale_order_of_the_units() {
    const INPUTS: usize = 128;
    const BLOCK: usize = 16;
    type At = fn(usize, usize) -> usize;
    type Encode = fn(i8) -> Vec<u8>;
    let fp8: Encode = |exponent| vec![((exponent + 7) << 3) as u8];
    let e8m0: Encode = |exponent| vec![(i32::from(exponent) + 127) as u8];
    let fp32: Encode = |exponent| 2f32.powi(exponent.into()).to_le_bytes().to_vec();
    let one_row: At = |_, output| output;
    let formats: [(&str, &str, u8, usize, At, Encode); 4] = [
        (
            "nvfp4",
            "fp4",
            0x22,
            16,
            |b, o| (b / 2 * 128 + o) * 2 + b % 2,
            fp8,
        ),
        ("mxfp4", "fp4", 0x22, 32, |b, o| b / 2 * 128 + o, e8m0),
        ("mxfp8", "fp8", 0x38, 16, |b, o| b * 128 + o, e8m0),
        ("fp8_g128_fp32", "fp8", 0x38, 128, one_row, fp32),
    ];
    const BLOCKS: usize = INPUTS / BLOCK;
    let activations: Vec<f32> = (0..BLOCKS * INPUTS)
        .map(|at| f32::from(at % INPUTS == at / INPUTS * BLOCK + 5))
        .collect();
    for (name, weights, one, group, at, encode) in formats {
        let exponent =
            |block: usize, output: usize| ((block * BLOCK / group * 3 + output) % 7) as i8 - 3;
        let size = encode(0).len();
        let last = at(BLOCKS - 1, PRODUCT_OUTPUTS - 1) + 1;
        let mut params = vec![0; 4 * PRODUCT_OUTPUTS + size * last];
        let mut expected = Vec::new();
        for block in 0..BLOCKS {
            for output in 0..PRODUCT_OUTPUTS {
                let exponent = exponent(block, output);
                let start = 4 * PRODUCT_OUTPUTS + size * at(block, output);
                params[start..start + size].copy_from_slice(&encode(exponent));
                expected.push(2f32.powi(exponent.into()));
            }
        }
        let source = format!(
            "kernel product
input a bf16[{BLOCKS}, {INPUTS}]
input w {weights}[128, {INPUTS}]
input params u8[1, {}]
output out fp32[{BLOCKS}, 128]
segment {{
    x = load a
    weights = load w
    ps = load params
    buffer y fp32[{BLOCKS}, 128]
    y[:] = conv.{name}(x, weights, ps)
    out[:] = store y
}}
",
            params.len()
        );
        let source = Source::parse(&source).expect("a source");
        let module = source.module(&[]).expect("a module");
        let weights = vec![one; module.inputs[1].shape.iter().product::<u32>() as usize];
        let out = run(&module, &[&bf16(&activations), &weights, &params]);
        assert_eq!(out, expected, "{name}");
    }
}

#[test]
fn products_that_the_units_cannot_calculate_are_errors() {
    for (format, error) in [
        ("g16_fp32", "from 64 to 448 inputs"),
        ("s8_g16_fp8", "is not a format"),
    ] {
        let product = PRODUCT
            .replace("conv.g16", &format!("conv.{format}"))
            .replace(", table)", ")");
        let source = Source::parse(&product).expect("a source");
        let found = source.module(&[]).map(|_| ()).expect_err(format);
        assert!(found.to_string().contains(error), "{found}");
    }
}

/// A product of S8 activations with more inputs than a weight bank holds.
#[test]
fn a_matmul_of_s8_activations_has_a_scale_for_each_group() {
    let (batch, inputs, outputs) = (9, 2048, 1024);
    let activation = |row: usize, input: usize| ((row * 7 + input * 3) % 19) as i8 - 9;
    let code = |output: usize, input: usize| (output * 5 + input * 11 + input / 16) % 16;
    let scale = |output: usize, group: usize| 0x30 + ((output * 3 + group * 5) % 16) as u8;
    let mut activations = Vec::new();
    for row in 0..batch {
        activations.extend((0..inputs).map(|input| activation(row, input) as u8));
    }
    let mut codes = Vec::new();
    for output in 0..outputs {
        let pairs = (0..inputs).step_by(2);
        codes.extend(pairs.map(|i| (code(output, i) | code(output, i + 1) << 4) as u8));
    }
    for (name, group) in [("s8_g128_fp8", 128), ("s8_g64_fp8", 64)] {
        let format = Format::named(name, [0; 8], FloatType::Fp32);
        let matmul = MatMul {
            cores: 4,
            batch: batch as u32,
            inputs: inputs as u32,
            outputs: outputs as u32,
            format: format.expect("a format"),
            codes: None,
        };
        let mut scales = Vec::new();
        for first in (0..outputs).step_by(PRODUCT_OUTPUTS) {
            for group in 0..inputs / group {
                scales.extend((first..first + PRODUCT_OUTPUTS).map(|o| scale(o, group)));
            }
        }
        let mut product = Vec::new();
        for row in 0..batch {
            for output in 0..outputs {
                let mut sum = 0.0;
                for input in 0..inputs {
                    let weight = (code(output, input) as f32 + 8.0) % 16.0 - 8.0;
                    let scale = fp8_e4m3_to_f32(scale(output, input / group));
                    sum += f32::from(activation(row, input)) * weight * scale;
                }
                product.push(sum);
            }
        }
        let module = matmul.module().expect("a module");
        let out = run(&module, &[&activations, &codes, &scales]);
        assert!(out == product, "{name}");
    }
}
