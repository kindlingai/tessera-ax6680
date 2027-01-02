//! The functions of the kernel language.
use crate::simulator::{bf16, Simulator};
use npu_sim::timing::{simulate, simulate_passes, simulate_path, Costs};
use npu_tinyc::asm::write_axmodel;
use npu_tinyc::compile::Source;

const ROWS: usize = 4;
const COLUMNS: usize = 64;
/// The output channels of one product.
const OUTPUTS: usize = 128;

fn run(source: &str, x: &[f32], outputs: &[&str]) -> Vec<Vec<f32>> {
    let module = Source::parse(source).and_then(|source| source.module(&[]));
    let mut simulator = Simulator::new(&module.expect("a module"));
    simulator.set("x", &bf16(x));
    simulator.run();
    outputs.iter().map(|name| simulator.fp32(name)).collect()
}

fn run_fp32(source: &str, x: &[f32]) -> Vec<f32> {
    let module = Source::parse(source).and_then(|source| source.module(&[]));
    let mut simulator = Simulator::new(&module.expect("a module"));
    let bytes: Vec<u8> = x.iter().flat_map(|x| x.to_le_bytes()).collect();
    simulator.set("x", &bytes);
    simulator.run();
    simulator.fp32("y")
}

#[test]
fn a_pack_into_a_list_closes_the_gaps() {
    let source = "kernel k
input x bf16[4, 64]
output y bf16[4, 32]
segment {
    buffer a bf16[4, 64]
    buffer list bf16[128]
    a[:] = load x
    list[:] = dau.pack((bf16[128, 2] of a)[:, ..1])
    y[:] = store (bf16[4, 32] of list)
}";
    let x: Vec<f32> = (0..256).map(|i| i as f32).collect();
    let module = Source::parse(source).and_then(|source| source.module(&[]));
    let mut simulator = Simulator::new(&module.expect("a module"));
    simulator.set("x", &bf16(&x));
    simulator.run();
    let even: Vec<f32> = x.iter().copied().step_by(2).collect();
    assert_eq!(simulator.bf16("y"), even);
}

#[test]
fn a_transpose_of_bf16_exchanges_rows_and_columns() {
    // The source and the target are parts of wider rows.
    let kernel = |columns: usize| {
        format!(
            "kernel k
input x bf16[128, 64]
output y bf16[{columns}, 256]
segment {{
    a = load x
    buffer b bf16[{columns}, 256]
    b[:] = teng.min(a[0, ..1], a[0, ..1])
    b[:, 128..] = dau.transpose(a[:, 16..+{columns}])
    y[:] = store b
}}"
        )
    };
    let x: Vec<f32> = (0..128 * 64).map(|i| (i * 7 % 251) as f32).collect();
    for columns in [16, 48] {
        let module = Source::parse(&kernel(columns)).and_then(|source| source.module(&[]));
        let mut simulator = Simulator::new(&module.expect("a module"));
        simulator.set("x", &bf16(&x));
        simulator.run();
        let y = simulator.bf16("y");
        for (at, value) in y.iter().enumerate() {
            let (column, row) = (at / 256, at % 256);
            let expected = row
                .checked_sub(128)
                .map_or(0.0, |row| x[row * 64 + 16 + column]);
            assert_eq!(
                *value, expected,
                "{columns} columns, row {row}, column {column}"
            );
        }
    }
    let error = Source::parse(&kernel(24)).and_then(|source| source.module(&[]));
    let error = error.map(|_| ()).expect_err("half a block");
    assert!(
        error.to_string().contains("a multiple of 16 columns"),
        "{error}"
    );
}

/// A clear of a row, then a load of a part of it.
const CLEAR_AND_LOAD: &str = "kernel k
input x fp32[1, 8]
output y fp32[1, 32]
const zero_value = teng.fp32(0.0)
segment {
    zero = load zero_value
    buffer h fp32[1, 32]
    h[:] = teng.min(zero, zero)
    h[:, ..8] = load x
    y[:] = store h
}";

#[test]
fn a_write_waits_for_an_overlapping_write_of_another_unit() {
    let x: Vec<f32> = (1..=8).map(|i| i as f32).collect();
    let y = run_fp32(CLEAR_AND_LOAD, &x);
    assert_eq!(y[..8], x);
    assert!(y[8..].iter().all(|&value| value == 0.0));
}

#[test]
#[should_panic(expected = "does not wait for a write of teng0")]
fn the_simulator_finds_a_write_without_an_order() {
    let module = Source::parse(CLEAR_AND_LOAD).and_then(|source| source.module(&[]));
    let listing = npu_tinyc::asm::print(&module.expect("a module")).expect("a listing");
    // The last of these waits is before the load. The first is before the store.
    let (before, after) = listing.rsplit_once("await s9, 1\n").expect("a wait");
    let module = npu_tinyc::asm::parse(&format!("{before}{after}")).expect("a module");
    let mut simulator = Simulator::new(&module);
    simulator.set("x", &[0; 32]);
    simulator.run();
}

#[test]
#[should_panic(expected = "does not wait for a write of the microcode copy of program")]
fn the_simulator_finds_a_copy_over_microcode_that_runs() {
    let source = "kernel k
input x fp32[1, 8]
output y fp32[1, 8]
segment {
    keep h = load x
}
segment {
    y[:] = store h
}";
    let module = |source: &str| {
        let module = Source::parse(source).and_then(|source| source.module(&[]));
        module.expect("a module")
    };
    let late = module(&source.replacen('\n', "\nearly_copy 0\n", 1));
    assert_eq!(late.cores[0].code[0].ocm, late.cores[0].code[1].ocm);
    let mut module = module(source);
    let code = &mut module.cores[0].code;
    assert_ne!(code[0].ocm, code[1].ocm);
    code[1].ocm = code[0].ocm.clone();
    let mut simulator = Simulator::new(&module);
    simulator.set("x", &[0; 32]);
    simulator.run();
}

/// These rules are from measurements on a maix2027.
#[test]
fn sums_round_as_on_the_chip() {
    const SOURCE: &str = "kernel k
input x fp32[4, 8]
output y fp32[4, 8]
segment {
    a = load x
    buffer r fp32[4, 8]
    r[..1, :] = teng.mul_sub(a[..1, :], a[..1, :], a[1..2, :])
    r[1..2, :] = teng.max(a[3.., :], a[..1, :])
    buffer total fp32[2, 1]
    total[:] = teng.sum(a[2.., :])
    r[2..3, :] = teng.mul(a[..1, :], total[..1, :])
    r[3.., :] = teng.min(a[3.., :], a[..1, :])
    y[:] = store r
}";
    let a = 1.0 + 1.0 / 4096.0;
    let mut x = vec![0.0; 32];
    x[..8].fill(1.0);
    (x[0], x[8]) = (a, 1.0 + 1.0 / 2048.0);
    x[16..20].copy_from_slice(&[16_777_216.0, 1.0, 1.0, 1.0]);
    (x[24], x[25]) = (f32::NAN.copysign(1.0), f32::NAN.copysign(-1.0));
    let y = run_fp32(SOURCE, &x);
    // The product rounds before the sum.
    assert_eq!(y[0], 0.0);
    // Each row has four sums.
    assert_eq!(y[17], 16_777_218.0);
    // A NaN is an infinity with the same sign.
    assert_eq!((y[8], y[9]), (f32::INFINITY, 1.0));
    assert_eq!((y[24], y[25]), (a, f32::NEG_INFINITY));
}

/// The type of the results, a call in the language, and the function.
type Function = (&'static str, &'static str, fn(f64) -> f64);

#[test]
fn vector_functions_agree_with_f64() {
    const FUNCTIONS: [Function; 13] = [
        ("bf16", "silu(silu_table, a)", |x| x / (1.0 + (-x).exp())),
        ("bf16", "sigmoid(sigmoid_table, a)", |x| {
            1.0 / (1.0 + (-x).exp())
        }),
        ("fp32", "exp2(exp2_table, a, two)", |x| (2.0 * x).exp2()),
        ("fp32", "log2(log2_table, exact)", f64::log2),
        ("fp32", "sqrt(exact)", f64::sqrt),
        ("fp32", "reciprocal(exact)", f64::recip),
        ("bf16", "mul_add(a, a, a)", |x| x * x + x),
        ("bf16", "add(a, half)", |x| x + 0.5),
        ("bf16", "mul_sub(a, a, half)", |x| x * x - 0.5),
        ("bf16", "min(a, half)", |x| x.min(0.5)),
        ("bf16", "mul_max(a, a, half)", |x| (x * x).max(0.5)),
        ("fp32", "div(exact, two)", |x| x / 2.0),
        ("bf16", "silu_min(silu_table, a, half)", |x| {
            (x / (1.0 + (-x).exp())).min(0.5)
        }),
    ];
    let mut source = String::from(
        "kernel k
input x bf16[4, 64]
const silu = teng.silu_table()
const sigmoid = teng.sigmoid_table()
const exp2 = teng.exp2_table()
const log2 = teng.log2_table()
const one32 = teng.fp32(1.0)
const two32 = teng.fp32(2.0)
const half16 = teng.value(0.5)
output sum fp32[4, 1]
output largest fp32[4, 1]
",
    );
    let names: Vec<_> = (0..FUNCTIONS.len()).map(|i| format!("y{i}")).collect();
    for name in &names {
        source += &format!("output {name} fp32[4, 64]\n");
    }
    source += "segment {
    a = load x
    silu_table = load silu
    sigmoid_table = load sigmoid
    exp2_table = load exp2
    log2_table = load log2
    one = load one32
    two = load two32
    half = load half16
    buffer exact fp32[4, 64]
    exact[:] = teng.mul(a, one)
    buffer total fp32[4, 1]
    total[:] = teng.sum(exact)
    sum[:] = store total
    buffer most fp32[4, 1]
    most[:] = teng.row_max(exact)
    largest[:] = store most
";
    for (name, (results, call, _)) in names.iter().zip(FUNCTIONS) {
        source += &format!(
            "    buffer r_{name} {results}[4, 64]\n    r_{name}[:] = teng.{call}\n    \
             buffer w_{name} fp32[4, 64]\n    w_{name}[:] = teng.mul(r_{name}, one)\n    \
             {name}[:] = store w_{name}\n"
        );
    }
    source += "}\n";

    let x: Vec<f32> = (1..=ROWS * COLUMNS).map(|i| i as f32 / 64.0).collect();
    let names: Vec<_> = names.iter().map(String::as_str).collect();
    for (results, (kind, call, function)) in run(&source, &x, &names).iter().zip(FUNCTIONS) {
        // Half of the distance between two bf16 values, and the accuracy of the tables.
        let limit = if kind == "bf16" { 1.0 / 256.0 } else { 1e-5 };
        for (&x, &result) in x.iter().zip(results) {
            let want = function(x.into());
            let error = (f64::from(result) - want).abs();
            assert!(
                error <= limit * want.abs().max(1.0),
                "{call}: {x} gives {result}, not {want}"
            );
        }
    }
    let sums: Vec<f32> = x
        .chunks_exact(COLUMNS)
        .map(|row| row.iter().sum())
        .collect();
    let largest: Vec<f32> = x
        .chunks_exact(COLUMNS)
        .map(|row| row[COLUMNS - 1])
        .collect();
    assert_eq!(run(&source, &x, &["sum", "largest"]), [sums, largest]);
}

#[test]
fn the_kernels_of_the_readme_are_correct() {
    const README: &str = include_str!("../../../README.md");
    const SWIGLU: &str = include_str!("../../../npu-bench/kernels/swiglu.mxk");
    const PAIR_SUM: &str = include_str!("../../../npu-bench/kernels/pair_sum.mxk");
    const SERVER: &str = include_str!("../../../npu-bench/kernels/swiglu_server.mxk");
    for text in [SWIGLU, PAIR_SUM, SERVER] {
        assert!(
            README.contains(text),
            "the README has a different text: {text}"
        );
    }
    let server = Source::with_files(SERVER, &|_| Ok(SWIGLU.into())).expect("a source");
    assert_eq!(server.commands(&[]).expect("commands").commands.len(), 2);

    let sizes = ["rows=16", "width=64", "block=2"];
    let module = Source::parse(SWIGLU).and_then(|source| source.module(&sizes));
    let mut simulator = Simulator::new(&module.expect("a module"));
    let a: Vec<f32> = (0..1024).map(|i| (i % 128) as f32 / 16.0 - 4.0).collect();
    let b: Vec<f32> = (0..1024).map(|i| (i / 128) as f32 - 3.0).collect();
    simulator.set("a", &bf16(&a));
    simulator.set("b", &bf16(&b));
    simulator.run();
    for ((a, b), y) in a.iter().zip(&b).zip(simulator.bf16("y")) {
        let want = a / (1.0 + (-a).exp()) * b;
        assert!(
            (y - want).abs() <= want.abs() / 64.0 + 0.02,
            "{a} {b}: {y}, not {want}"
        );
    }
}

/// The unit needs full beats of a value that it repeats.
#[test]
fn one_value_applies_to_a_row_of_any_number_of_beats() {
    let source = "kernel k
input x bf16[4, 64]
output long fp32[4, 24]
output short fp32[4, 24]
const two32 = teng.fp32(2.0)
const two16 = teng.value(2.0)
segment {
    a = load x
    two = load two32
    also = load two16
    buffer exact fp32[4, 24]
    buffer l fp32[4, 24]
    buffer s fp32[4, 24]
    exact[:] = teng.mul(a[:, ..24], two)
    l[:] = teng.mul(exact, two)
    s[:] = teng.mul(exact, also)
    long[:] = store l
    short[:] = store s
}
";
    let x: Vec<f32> = (0..ROWS * COLUMNS).map(|i| (i % 100) as f32).collect();
    let rows = x.chunks_exact(COLUMNS).flat_map(|row| &row[..24]);
    let expected: Vec<f32> = rows.map(|x| 4.0 * x).collect();
    let results = run(source, &x, &["long", "short"]);
    assert_eq!(results, [expected.clone(), expected]);
}

/// The unit gives infinity for a result that is not a number, and zero for a subnormal value.
#[test]
fn vector_functions_have_no_nan_and_no_subnormal_values() {
    let source = "kernel k
input x bf16[4, 64]
output differences fp32[4, 64]
output bounded fp32[4, 64]
const zero32 = teng.fp32(0.0)
segment {
    a = load x
    zero = load zero32
    buffer d fp32[4, 64]
    buffer b fp32[4, 64]
    d[:] = teng.sub(a, a)
    b[:] = teng.max(a, zero)
    differences[:] = store d
    bounded[:] = store b
}
";
    let mut x = vec![1.0; ROWS * COLUMNS];
    x[..3].copy_from_slice(&[f32::INFINITY, f32::NEG_INFINITY, 1e-39]);
    let results = run(source, &x, &["differences", "bounded"]);
    assert_eq!(results[0][..4], [f32::INFINITY, f32::INFINITY, 0.0, 0.0]);
    assert_eq!(results[1][..4], [f32::INFINITY, 0.0, 0.0, 1.0]);
}

#[test]
fn products_with_constant_matrices_arrange_and_add_channels() {
    let source = "kernel k
input x bf16[4, 64]
output turned fp32[64, 128]
output running fp32[4, 128]
output all fp32[4, 128]
const unity = conv.scale(1.0)
const identity = conv.identity(64)
const running_sum = conv.running_sum(64)
const ones = conv.ones(64)
const zero16 = teng.value(0.0)
segment {
    a = load x
    one = load unity
    eye = load identity
    lower = load running_sum
    full = load ones
    zero = load zero16
    buffer weights bf16[128, 64]
    weights[..4, :] = teng.add(a, zero)
    for r in 4..128 {
        weights[r, :] = teng.mul(a[0, :], zero)
    }
    buffer t fp32[64, 128]
    buffer r fp32[4, 128]
    buffer s fp32[4, 128]
    t[:] = conv.bf16(eye[..64, :], weights, one)
    r[:] = conv.bf16(a, lower, one)
    s[:] = conv.bf16(a, full, one)
    turned[:] = store t
    running[:] = store r
    all[:] = store s
}
";
    let x: Vec<f32> = (0..ROWS * COLUMNS).map(|i| (i * 7 % 33) as f32).collect();
    let names = ["turned", "running", "all"];
    let results = run(source, &x, &names);
    // The address of the weights does not change the results.
    let small = source.replace("kernel k\n", "kernel k\nprogram_bytes 65536\n");
    assert_eq!(run(&small, &x, &names), results);
    let [turned, running, all] = results.as_slice() else {
        panic!("three outputs");
    };
    for (row, values) in x.chunks_exact(COLUMNS).enumerate() {
        let mut sum = 0.0;
        for (column, value) in values.iter().enumerate() {
            sum += value;
            assert_eq!(turned[column * OUTPUTS + row], *value);
            assert_eq!(running[row * OUTPUTS + column], sum);
        }
        assert_eq!(all[row * OUTPUTS..][..OUTPUTS], [sum; OUTPUTS]);
    }
}

#[test]
fn a_list_selects_rows_of_a_tensor_in_dram() {
    let source = "kernel k
input x bf16[8, 128]
output taken fp32[8, 128]
output put fp32[1, 8, 128]
const from = sdma.words(6, 1, 1, 0, 7, 3, 2, 6)
const to = sdma.words(3, 0, 7, 1, 6, 2, 5, 4)
const unity32 = teng.fp32(1.0)
segment {
    source = load from
    target = load to
    one = load unity32
    rows = load x[source, :]
    buffer exact fp32[8, 128]
    exact[:] = teng.mul(rows, one)
    taken[:] = store exact
    put[0, target, :] = store exact
}
";
    let x: Vec<f32> = (0..8 * 128).map(|i| (i % 251) as f32).collect();
    let row = |r: usize| &x[128 * r..][..128];
    let taken = [6, 1, 1, 0, 7, 3, 2, 6].map(row).concat();
    // Row 3 of `put` is row 0 of the selected rows, and so on.
    let put = [1, 3, 5, 0, 7, 6, 4, 2].map(|r| &taken[128 * r..][..128]);
    let module = Source::parse(source).and_then(|source| source.module(&[]));
    let mut simulator = Simulator::new(&module.expect("a module"));
    simulator.set("x", &bf16(&x));
    simulator.run();
    assert_eq!(simulator.fp32("taken"), taken);
    assert_eq!(simulator.fp32("put"), put.concat());
}

/// A list of row numbers selects the number of bytes to each part of the weights.
#[test]
fn a_load_can_start_where_the_kernel_calculates() {
    const SOURCE: &str = "kernel k
input unused_first bf16[1, 16]
input w fp32[8, 2, 32]
input ids s32[8]
input starts s32[8, 8]
output y fp32[8, 32]
output copies fp32[8, 2, 32]
segment {
    list = load ids
    begins = load starts[list, :]
    for i in 0..8 {
        # The second row of the part.
        let part = fp32[2, 32] at w + begins[i, ..1]
        a = load part[1, :] on sdma[i % 2]
        y[i, :] = store a on sdma[i % 2]
        b = load part on sdma[i % 2]
        let copy = fp32[2, 32] at copies + begins[i, ..1]
        copy[:] = store b on sdma[i % 2]
    }
}";
    const IDS: [i32; 8] = [5, 0, 7, 2, 1, 6, 3, 4];
    let source = Source::parse(SOURCE).expect("a source");
    let module = source.module(&[]).expect("a module");
    let axmodel = write_axmodel(&module).expect("a kernel");
    simulate(&axmodel, &Costs::MAIX2027).expect("a time");
    let mut simulator = Simulator::new(&module);
    let words =
        |values: &[i32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let weights: Vec<f32> = (0..8 * 64).map(|i| i as f32).collect();
    let mut starts = [0; 64];
    for (part, row) in starts.chunks_mut(8).enumerate() {
        row[0] = part as i32 * 256;
    }
    simulator.set("unused_first", &[0; 32]);
    simulator.set(
        "w",
        &weights
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    simulator.set("ids", &words(&IDS));
    simulator.set("starts", &words(&starts));
    simulator.run();
    let y = simulator.fp32("y");
    for (row, &id) in y.chunks(32).zip(&IDS) {
        let first = 64 * id as usize + 32;
        assert_eq!(row, &weights[first..first + 32]);
    }
    assert_eq!(simulator.fp32("copies"), weights);
}

/// The words are exact also if fp32 cannot hold them.
#[test]
fn a_list_selects_rows_of_a_constant() {
    const WORDS: [i32; 24] = [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7, //
        16_777_217,
        9,
        10,
        11,
        12,
        13,
        14,
        -2_147_483_647, //
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        2_147_483_647,
    ];
    const IDS: [i32; 8] = [2, 0, 1, 1, 2, 0, 0, 1];
    let words: Vec<_> = WORDS.iter().map(i32::to_string).collect();
    let source = format!(
        "kernel k
input ids s32[8]
output y s32[8, 8]
const first = teng.fp32(1.0)
const words = sdma.words({})
segment {{
    list = load ids
    let table = s32[3, 8] of words
    rows = load table[list, :]
    y[:] = store rows
}}",
        words.join(", ")
    );
    let module = Source::parse(&source).and_then(|source| source.module(&[]));
    let mut simulator = Simulator::new(&module.expect("a module"));
    let bytes: Vec<u8> = IDS.iter().flat_map(|id| id.to_le_bytes()).collect();
    simulator.set("ids", &bytes);
    simulator.run();
    let y: Vec<_> = simulator
        .fp32("y")
        .iter()
        .map(|v| v.to_bits().cast_signed())
        .collect();
    for (row, &id) in y.chunks(8).zip(&IDS) {
        assert_eq!(row, &WORDS[8 * id as usize..][..8]);
    }
}

/// The rows of each part are in the order of the list. The parts use two buffers in turn, and a
/// load must wait until the other unit has stored the last part.
#[test]
fn a_list_selects_rows_after_a_start() {
    const PARTS: usize = 8;
    const SOURCE: &str = "kernel k
input w fp32[8, 16, 32]
input ids s32[8]
input starts s32[8, 8]
output y fp32[8, 8, 32]
output copies fp32[8, 16, 32]
segment {
    list = load ids
    begins = load starts
    buffer rows[2] fp32[8, 32]
    for i in 0..8 {
        let part = fp32[16, 32] at w + begins[i, ..1]
        rows[i % 2][:] = load part[list, :] on sdma[0]
        y[i, :] = store rows[i % 2] on sdma[1]
        let copy = fp32[16, 32] at copies + begins[i, ..1]
        copy[list, :] = store rows[i % 2] on sdma[1]
    }
}";
    const IDS: [i32; 8] = [5, 0, 15, 2, 1, 6, 3, 4];
    let module = Source::parse(SOURCE).and_then(|source| source.module(&[]));
    let module = module.expect("a module");
    let axmodel = write_axmodel(&module).expect("a kernel");
    simulate(&axmodel, &Costs::MAIX2027).expect("a time");
    let mut simulator = Simulator::new(&module);
    let weights: Vec<f32> = (0..PARTS * 16 * 32).map(|i| i as f32).collect();
    let bytes: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
    simulator.set("w", &bytes);
    let ids: Vec<u8> = IDS.iter().flat_map(|id| id.to_le_bytes()).collect();
    simulator.set("ids", &ids);
    let start = |i: usize| if i % 8 == 0 { (7 - i / 8) * 2048 } else { 0 };
    let starts: Vec<u8> = (0..64)
        .flat_map(|i| (start(i) as i32).to_le_bytes())
        .collect();
    simulator.set("starts", &starts);
    simulator.run();
    let (y, copies) = (simulator.fp32("y"), simulator.fp32("copies"));
    for i in 0..PARTS {
        for (row, &id) in IDS.iter().enumerate() {
            let first = ((7 - i) * 16 + id as usize) * 32;
            let expected = &weights[first..first + 32];
            assert_eq!(
                &y[(i * 8 + row) * 32..][..32],
                expected,
                "part {i} row {row}"
            );
            assert_eq!(&copies[first..first + 32], expected, "part {i} row {row}");
        }
    }
}

/// Each row of a constant has the starts of a pass, the start of the next row, and a flag that is
/// not 0 after the last pass.
#[test]
fn a_segment_goes_through_a_table() {
    const PASSES: usize = 5;
    const SOURCE: &str = "kernel k
input x fp32[20, 64]
output y fp32[20, 64]
include \"table\"
segment {
    keep buffer pass s32[8]
    pass[:] = load steps[0, :]
}
segment until pass[3] {
    let from = fp32[4, 64] at x + pass[0]
    let to = fp32[4, 64] at y + pass[1]
    let next = s32[8] at steps + pass[2]
    one = load ones
    a = load from
    buffer b fp32[4, 64]
    b[:] = teng.add(a, one)
    to[:] = store b on sdma[0]
    pass[:] = load next on sdma[1]
}";
    let row = |pass: usize| {
        let from = pass % PASSES * 1024;
        let to = (PASSES - 1 - pass % PASSES) * 1024;
        let last = usize::from(pass == PASSES);
        format!("{from}, {to}, {}, {last}, 0, 0, 0, 0", (pass + 1) * 32)
    };
    let rows: Vec<_> = (0..=PASSES).map(row).collect();
    let table = format!(
        "const ones = teng.fp32(1.0)\nconst words = sdma.words({})\nlet steps = s32[6, 8] of words",
        rows.join(", ")
    );
    let read = |_: &str| Ok(table.clone());
    let module = Source::with_files(SOURCE, &read).and_then(|source| source.module(&[]));
    let module = module.expect("a module");
    let axmodel = write_axmodel(&module).expect("a kernel");
    let time = |passes: f64| {
        let mut costs = Costs::MAIX2027;
        costs.set("until_passes", passes).expect("a cost");
        simulate(&axmodel, &costs).expect("a time").total
    };
    let numbers = [3.0, 1.0, 2.0, 5.0, 2.5];
    let together = simulate_passes(&axmodel, &Costs::MAIX2027, &numbers).expect("times");
    let totals: Vec<f64> = together.iter().map(|report| report.total).collect();
    assert_eq!(totals, numbers.map(time));
    let pass = time(2.0) - time(1.0);
    assert!(pass > Costs::MAIX2027.jump && ((time(5.0) - time(1.0)) / pass - 4.0).abs() < 0.1);

    let mut simulator = Simulator::new(&module);
    let x: Vec<f32> = (0..20 * 64).map(|i| i as f32).collect();
    let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    simulator.set("x", &bytes);
    let branches = simulator.run();
    let path = simulate_path(&axmodel, &Costs::MAIX2027, &branches).expect("a time");
    assert!((path.total - time(PASSES as f64)).abs() < 1e-6 * path.total);
    let y = simulator.fp32("y");
    for (from, to) in x.chunks(256).zip(y.rchunks(256)) {
        let expected: Vec<f32> = from.iter().map(|v| v + 1.0).collect();
        assert_eq!(to, expected);
    }
}
