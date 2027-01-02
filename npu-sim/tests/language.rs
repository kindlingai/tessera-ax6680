//! Kernels in the kernel language.
use npu_sim::timing::{simulate, Costs, Programs};
use npu_tinyc::asm::{print, read_image, write_axmodel, Module};
use npu_tinyc::axmodel::{core_programs, find_core_streams, find_dot_neu_span};
use npu_tinyc::compile::{flatten, Error, FloatType, Format, MatMul, Source};
use npu_tinyc::isa::Decoded;
use std::collections::HashSet;

const MATMUL: &str = include_str!("../../npu-bench/kernels/matmul.mxk");
const MATMUL_NVFP4: &str = include_str!("../../npu-bench/kernels/matmul_nvfp4.mxk");
const ECHO: &str = include_str!("../../npu-bench/kernels/echo.mxk");
const SIZES: [&str; 4] = ["n_cores=4", "batch=64", "inputs=2048", "outputs=4096"];

fn time(module: &Module) -> f64 {
    let axmodel = write_axmodel(module).expect("a kernel");
    let report = simulate(&axmodel, &Costs::MAIX2027).expect("a time");
    let programs = Programs::new(module).expect("programs");
    assert_eq!(programs.simulate(&Costs::MAIX2027).as_ref(), Ok(&report));
    report.total
}

fn matmul_nvfp4() -> Source {
    Source::with_files(MATMUL_NVFP4, &|_| Ok(MATMUL.into())).expect("a source")
}

#[test]
fn a_matmul_is_as_fast_as_the_built_in_one() {
    let matmul = MatMul {
        cores: 4,
        batch: 64,
        inputs: 2048,
        outputs: 4096,
        format: Format::Nvfp4 {
            results: FloatType::Bf16,
        },
        codes: None,
    };
    let source = matmul_nvfp4();
    let ratio =
        time(&source.module(&SIZES).expect("a module")) / time(&matmul.module().expect("a module"));
    assert!(ratio < 1.01, "{ratio}");
}

#[test]
fn stores_are_not_faster_than_the_dram() {
    const STORES: &str = "kernel stores
cores 4
input x bf16[2, 8192]
output y bf16[4, 1024, 8192]
segment {
    buffer a bf16[2, 8192]
    a[:] = load x
    for i in 0..512 {
        y[core, 2 * i..+2, :] = store a
    }
}";
    let module = Source::parse(STORES).expect("a source").module(&[]);
    let axmodel = write_axmodel(&module.expect("a module")).expect("a kernel");
    let costs = Costs::MAIX2027;
    let report = simulate(&axmodel, &costs).expect("a time");
    // Two SDMA units of each core can have data in the buffer when the kernel stops.
    let stored = 4.0 * 1024.0 * 16_384.0 - 8.0 * costs.store_buffer;
    let least = stored / costs.dram_bytes;
    let time = report.total - report.launch;
    assert!((least..1.1 * least).contains(&time), "{time}: {least}");
}

#[test]
fn a_resident_matmul_takes_the_measured_time() {
    const RESIDENT: &str = "kernel resident
cores 4
resident {
    run product = \"product.mxk\" (n_cores = 4, batch = rows, inputs = 5120, outputs = 5120)
}";
    // The microcode stays in OCM on the device, so a command does not copy it.
    let mut costs = Costs::MAIX2027;
    costs.set("idma_latency", 0.0).expect("a cost");
    costs.set("idma_bytes", f64::INFINITY).expect("a cost");
    // All cores already run when a command comes.
    costs.set("launch_next_core", 0.0).expect("a cost");
    // Time from the start of a command to its answer, in us.
    for (rows, measured) in [(1, 95.1), (4, 96.5), (8, 98.7), (16, 102.5), (64, 138.8)] {
        let files = |name: &str| match name {
            "product.mxk" => Ok(MATMUL_NVFP4.into()),
            _ => Ok(MATMUL.into()),
        };
        let text = RESIDENT.replace("= rows", &format!("= {rows}"));
        let source = Source::with_files(&text, &files).expect("a source");
        let axmodel = write_axmodel(&source.module(&[]).expect("a module")).expect("a kernel");
        let report = simulate(&axmodel, &costs).expect("a time");
        let ratio = (report.total - report.launch) / 1e3 / measured;
        assert!((ratio - 1.0).abs() < 0.07, "{rows} rows: {ratio}");
    }
}

/// A run records its branches in the order of the image, and the time model uses them by position.
#[test]
fn the_programs_of_a_core_have_the_order_of_the_image() {
    let module = matmul_nvfp4().module(&SIZES).expect("a module");
    let axmodel = write_axmodel(&module).expect("a kernel");
    let span = find_dot_neu_span(&axmodel).expect("a kernel");
    let image = read_image(&axmodel[span.offset..span.offset + span.len]).expect("an image");
    let cores = find_core_streams(&axmodel).expect("the cores");
    assert_eq!(cores.len(), image.cores.len());
    for (core, image) in cores.iter().zip(&image.cores) {
        let programs = core_programs(&axmodel, core).expect("the programs");
        assert_eq!(programs.len(), image.programs.len());
        for (program, words) in programs.iter().zip(&image.programs) {
            let insts: Result<Vec<_>, _> = words.iter().map(|word| word.decode()).collect();
            assert_eq!(Ok(&program.insts), insts.as_ref());
        }
    }
}

/// A source with one segment, and part of the error that it must give.
#[test]
fn incorrect_sources_give_the_line_and_the_reason() {
    for (segment, error) in [
        ("a = load y", "line 7: no value has the name y"),
        ("a = load x[0..9]", "line 7: 0..9 is not in 0..8"),
        (
            "out[:] = store x",
            "line 7: a unit can use only data in OCM",
        ),
        (
            "a = load x\n b = teng.mul(a[..4], a)",
            "line 8: an operand is bf16[4]",
        ),
        ("buffer a bf16[1 << 26]", "line 7: tensors need"),
        (
            "a = load x on sdma[2]",
            "line 7: sdma[2] cannot run this job",
        ),
    ] {
        let source = format!(
            "kernel k\nparam n = 8 in 8..=64 step 8\ninput x bf16[n]\noutput out bf16[n]\n\n\
             segment {{\n {segment}\n}}"
        );
        let found = Source::parse(&source)
            .and_then(|s| s.module(&[]))
            .map(|_| ());
        let found = found.expect_err(segment);
        assert!(found.to_string().contains(error), "{segment}: {found}");
        let is_large = matches!(found, Error::TooLarge(_));
        assert_eq!(is_large, error.contains("tensors need"), "{segment}");
    }
}

#[test]
fn a_definition_must_have_a_name_and_a_valid_value() {
    let source = matmul_nvfp4();
    for definition in ["batch=0", "inputs=1000", "n_cores=2", "rows=4", "batch"] {
        assert!(source.params(&[definition]).is_err(), "{definition}");
    }
}

#[test]
fn cores_that_exchange_data_must_stop_together() {
    let source = Source::parse(ECHO).expect("a source");
    for cores in ["n_cores=1", "n_cores=4"] {
        let module = source.module(&[cores]).expect("a module");
        write_axmodel(&module).expect("a kernel");
    }
    let own_flag = ECHO.replace("while run[0]", "while data[0]");
    let source = Source::parse(&own_flag).expect("a source");
    let error = source.module(&["n_cores=4"]).map(|_| ()).expect_err("own");
    assert!(
        error
            .to_string()
            .contains("all cores must have the same flag"),
        "{error}"
    );
}

/// A kernel that gets its commands and its addresses from DRAM.
const COMMANDS: &str = "kernel k
cores 4
input unused s32[8]
output command s32[8]
output addresses s32[1, 2]
if core == 0 {
    segment until go[0] {
        keep go = load unused
        command[:] = store go
    }
}
segment {
    exchange
    keep words = load command
    keep table = load addresses
}
when words[1] {
    segment {
        let block = bf16[4, 64] at table[0, :]
        a = load block[core, :]
        b = teng.add(a, a)
        block[core, :] = store b
    }
}
repeat 100 while words[0]
";

#[test]
fn commands_and_addresses_come_from_dram() {
    let build = |source: &str| {
        let module = Source::parse(source)?.module(&[])?;
        write_axmodel(&module).map(|_| ())
    };
    build(COMMANDS).expect("a kernel");
    for (from, to, error) in [
        ("] at table[0, :]", "]", "expected at"),
        ("at table[0, :]", "at words", "two s32 elements"),
        ("at table[0, :]", "at table", ""),
        ("at table[0, :]", "at addresses + words[0]", ""),
        ("at table[0, :]", "at addresses + words", "one s32 element"),
        (
            "at table[0, :]",
            "at table[0, :] + words[0]",
            "data in DRAM",
        ),
        (
            "    segment {\n        let",
            "    segment {\n        exchange\n        let",
            "",
        ),
        ("when words[1]", "when table[0, :]", "one s32 element"),
        (
            "when words[1] {",
            "when words[2] {\n segment {\n again = load addresses\n }\n }\n when words[1] {",
            "",
        ),
        (
            "segment until go[0] {",
            "segment until go {",
            "one s32 element",
        ),
    ] {
        assert!(COMMANDS.contains(from), "{from}");
        let result = build(&COMMANDS.replacen(from, to, 1));
        match error {
            "" => result.expect(to),
            _ => assert!(result.expect_err(to).contains(error), "{to}"),
        }
    }
}

#[test]
fn a_when_can_be_in_another_when() {
    let source = COMMANDS
        .replace("when words[1] {", "when words[2] {\nwhen words[1] {")
        .replace(
            "\nrepeat",
            "\nsegment {\nagain = load addresses\n}\n}\nrepeat",
        );
    let module = Source::parse(&source).expect("a source");
    let module = module.module(&[]).expect("a module");
    let axmodel = write_axmodel(&module).expect("a kernel");

    // The other program of the core can read a register until the next barrier.
    for core in find_core_streams(&axmodel).expect("the cores") {
        for program in core_programs(&axmodel, &core).expect("the programs") {
            let mut tested = HashSet::new();
            for inst in program.insts {
                match inst {
                    Decoded::Barrier => tested.clear(),
                    Decoded::BranchZ { gpr, .. } => {
                        tested.insert(gpr);
                    }
                    Decoded::Ldm { gpr_start, .. } => assert!(!tested.contains(&gpr_start)),
                    _ => {}
                }
            }
        }
    }
}

#[test]
fn a_kept_tensor_belongs_to_the_block_that_has_its_segment() {
    // Each block needs more than half of OCM.
    let source = "kernel k
input x u8[1024]
output y u8[1024]
def copy() {
    segment {
        keep buffer big u8[4 * 1024 * 1024]
        big[..1024] = load x
    }
    segment {
        y[:] = store big[..1024]
    }
}
copy()
copy()
";
    let build = |source: &str| Source::parse(source)?.module(&[]).map(|_| ());
    build(source).expect("the second group uses the memory of the first");
    let passes = source.replace("copy()\ncopy()\n", "for i in 0..2 {\n    copy_pass\n}\n");
    let body = source
        .split("def copy() {")
        .nth(1)
        .and_then(|s| s.split("\n}\n").next());
    let passes = passes.replace("copy_pass", body.expect("the body of the group"));
    build(&passes).expect("the second pass uses the memory of the first");
    let outside = format!("{source}segment {{\n    y[:] = store big[..1024]\n}}\n");
    let error = build(&outside).expect_err("a name of the group");
    assert!(
        error.to_string().contains("no value has the name big"),
        "{error}"
    );
}

#[test]
fn a_group_and_a_name_can_have_a_kept_tensor_between_segments() {
    let source = |double: &str| {
        let text = format!(
            "kernel k
input x bf16[2, 32]
output y bf16[2, 32]
def double(rows) {{
    segment {{
        rows[:] = teng.add(rows, rows)
    }}
}}
segment {{
    if 1 == 1 {{
        keep buffer all bf16[2, 32]
        all[:] = load x
    }}
}}
{double}
segment {{
    y[:] = store all
}}
"
        );
        let module = Source::parse(&text)?.module(&[])?;
        Ok::<_, String>(print(&module).expect("the kernel prints"))
    };
    let direct = source("segment {\n    all[1, :] = teng.add(all[1, :], all[1, :])\n}");
    let direct = direct.expect("a segment with the tensor");
    for text in [
        "double(all[1, :])",
        "let row = all[1, :]\ndouble(row)",
        "let flat = bf16[64] of all\ndouble(flat[32..])",
    ] {
        assert_eq!(source(text).as_ref(), Ok(&direct), "{text}");
    }
}

#[test]
fn a_vector_operand_can_have_one_element_for_each_row() {
    let build = |factor: &str| {
        let source = format!(
            "kernel k\ninput x bf16[4, 64]\noutput y bf16[4, 64]\nsegment {{\n a = load x\n \
             b = teng.mul(a, a[{factor}])\n y[:] = store b\n}}"
        );
        Source::parse(&source)?.module(&[]).map(|_| ())
    };
    for factor in ["0, 0", "0, :", ":, ..1"] {
        build(factor).expect(factor);
    }
    for factor in ["..3, ..1", ":, ..2", "..2, :"] {
        let error = build(factor).expect_err(factor);
        assert!(
            error.to_string().contains("an operand is"),
            "{factor}: {error}"
        );
    }
}

#[test]
fn a_lookup_gives_four_weights_for_each_code() {
    let build = |codes: &str, weights: &str| {
        let source = format!(
            "kernel k\ninput t u8[512]\ninput c u8[{codes}]\noutput y fp4[{weights}]\n\
             segment {{\n table = load t\n codes = load c\n buffer w fp4[{weights}]\n \
             w[:] = teng.lookup(table, codes)\n y[:] = store w\n}}"
        );
        Source::parse(&source)?.module(&[]).map(|_| ())
    };
    build("128, 512", "128, 2048").expect("one row for all codes");
    build("256, 512", "256, 2048").expect("more codes than one row can have");
    let error = build("128, 512", "128, 1024").expect_err("two weights for each code");
    assert!(error.to_string().contains("the target is"), "{error}");
}

#[test]
fn a_sum_gives_one_value_for_each_row() {
    let build = |rows: &str, shape: &str| {
        let source = format!(
            "kernel k\ninput x fp32[4, 64]\noutput y fp32[{shape}]\nsegment {{\n a = load x\n \
             buffer b fp32[{shape}]\n b[:] = teng.sum_squares(a[{rows}, :])\n y[:] = store b\n}}"
        );
        Source::parse(&source)?.module(&[]).map(|_| ())
    };
    build("..2", "2, 1").expect("two rows");
    build(":", "4, 1").expect("four rows");
    let error = build("0", "1, 1").expect_err("one row");
    assert!(
        error.to_string().contains("needs two rows or more"),
        "{error}"
    );
}

#[test]
fn microcode_does_not_replace_the_pointers_of_many_inputs() {
    let source = "kernel k
for i in 0..200 {
    input x[i] u8[1024]
}
output y u8[1024]
segment {
    last = load x[199]
    y[:] = store last
}
";
    let module = Source::parse(source).expect("a source");
    let mut module = module.module(&[]).expect("a module");
    write_axmodel(&module).expect("a kernel");
    module.cores[0].code[0].ocm[0] = 0x800;
    let error = write_axmodel(&module).expect_err("an overlap");
    assert!(error.contains("DRAM pointers"), "{error}");
}

#[test]
fn program_bytes_divides_the_ocm_between_microcode_and_tensors() {
    let build = |bytes: &str, tensor: &str, adds: u32| {
        let source = format!(
            "kernel k\nprogram_bytes {bytes}\ninput x bf16[{tensor}]\noutput y bf16[{tensor}]\n\
             segment {{\n a = load x\n for i in 0..{adds} {{\n  a[:] = teng.add(a, a)\n }}\n \
             y[:] = store a\n}}"
        );
        Source::parse(&source)?.module(&[]).map(|m| m.ocm.start)
    };
    assert_eq!(
        build("480 * 1024", "4096, 512", 8).expect("more code"),
        0x83c00
    );
    let error = build("16", "64", 800).expect_err("no space for the microcode");
    assert!(
        error.to_string().contains("program_bytes sets the size"),
        "{error}"
    );
    let error = build("4 << 20", "4096, 512", 8).expect_err("no space for the tensor");
    assert!(error.to_string().contains("bytes of OCM"), "{error}");
}

#[test]
fn a_kernel_that_is_too_large_stops_early() {
    let error = |passes: u32, adds: u32| {
        // The kernel never gets to the statement with an error.
        let source = format!(
            "kernel k\ninput x bf16[64]\noutput y bf16[64]\n\
             segment {{\n keep buffer a bf16[64]\n a[:] = load x\n}}\n\
             for p in 0..{passes} {{\n segment {{\n  buffer b bf16[2, 64]\n  \
             b[0, :] = teng.add(a, a) on teng[0]\n  for i in 1..{adds} {{\n   \
             b[i % 2, :] = teng.add(b[1 - i % 2, :], a) on teng[0]\n  }}\n }}\n}}\n\
             segment {{\n c = load nothing\n}}"
        );
        let source = Source::parse(&source).expect("a source");
        source.module(&[]).expect_err("a kernel that is too large")
    };
    let overflow = Error::TooLarge("sync register overflow".into());
    assert_eq!(error(1 << 12, 16), overflow);
    let large = error(1, 1 << 13);
    assert!(
        matches!(&large, Error::TooLarge(text) if text.contains("program_bytes sets the size")),
        "{large}"
    );
    let fits = error((1 << 12) - 1, 16);
    assert!(fits.to_string().contains("nothing"), "{fits}");
    let wide = "kernel k\noutput y bf16[64]\nsegment {\n buffer a bf16[1 << 26]\n}";
    let wide = Source::parse(wide).expect("a source");
    let block = Source::resident("all", &[&wide]).expect("a source");
    let found = block.module(&[]).expect_err("a command that is too large");
    assert!(matches!(found, Error::TooLarge(_)), "{found}");
}

#[test]
fn a_resident_block_has_the_most_program_bytes_of_its_commands() {
    let start = |own: &str, first: &str, tensor: u32| {
        let command = |bytes: &str| {
            format!(
                "kernel k\n{bytes}\ninput x bf16[{tensor}, 512]\noutput y bf16[{tensor}, 512]\n\
                 segment {{\n a = load x\n y[:] = store a\n}}"
            )
        };
        let files = |name: &str| match name {
            "first" => Ok(command(first)),
            _ => Ok(command("")),
        };
        let text =
            format!("kernel r\n{own}\nresident {{\n run a = \"first\"\n run b = \"second\"\n}}");
        let module = Source::with_files(&text, &files)?.module(&[])?;
        write_axmodel(&module).map(|_| module.ocm.start)
    };
    let default = start("", "", 8).expect("the default");
    assert_eq!(start("", "program_bytes 480 * 1024", 8), Ok(0x83c00));
    // The second command has the default space.
    assert_eq!(start("", "program_bytes 65536", 8), Ok(default));
    assert_eq!(
        start("program_bytes 65536", "program_bytes 480 * 1024", 8),
        Ok(0x83c00)
    );
    let error = start("", "program_bytes 4 << 20", 4096).expect_err("no space for the tensors");
    assert!(error.contains("bytes of OCM"), "{error}");
}

#[test]
fn a_list_of_rows_must_be_in_ocm_and_have_full_beats() {
    let build = |line: &str| {
        let source = format!(
            "kernel k\ninput x bf16[64, 64]\ninput order s32[16]\noutput y bf16[64, 64]\n\
             segment {{\n    list = load order\n    {line}\n    y[..8, ..8] = store a[..8, ..8]\n}}\n"
        );
        let module = Source::parse(&source)?.module(&[])?;
        write_axmodel(&module).map(|_| ())
    };
    build("a = load x[list, :]").expect("all rows of the list");
    build("a = load x[list[8..], ..16]").expect("a part of the list and of the row");
    for (line, error) in [
        ("a = load x[order, :]", "use load or store"),
        ("a = load x[list[..12], :]", "a multiple of 8"),
        ("a = load x[list, ..8]", "full beats"),
        ("a = load x[:, list]", "the first dimension"),
        ("a = load x[list, :][..8, :]", "have no parts"),
    ] {
        let result = build(line).expect_err(line);
        assert!(result.contains(error), "{line}: {result}");
    }
}

/// The address register has 32 bits, and a distance between lines has 31.
#[test]
fn a_tensor_can_have_more_than_4_gb() {
    let build = |shape: &str, part: &str| {
        let source = format!(
            "kernel k\ninput x bf16[{shape}]\noutput y bf16[64]\n\
             segment {{\n    a = load x[{part}]\n    y[:] = store a[0, :]\n}}\n"
        );
        Source::parse(&source)?.module(&[])
    };
    let text = print(&build("1000000, 4096", "524287..+1, 1024..1088").unwrap()).unwrap();
    assert!(text.contains(&format!("{:#x}", 524_287_u64 * 8192 + 2048)));
    for (shape, part, reason) in [
        ("1000000, 4096", "524288..+1, ..64", "start at most 4 GB"),
        ("3, 1 << 30", "..2, ..64", "less than 2 GB"),
        ("1 << 31, 1 << 31", "..1, ..64", "less than 2^64"),
    ] {
        let error = build(shape, part).map(|_| ()).expect_err(reason);
        assert!(error.to_string().contains(reason), "{error}");
    }
}

/// The microcode of the transfers can use the space that the compute microcode does not need.
#[test]
fn a_segment_can_have_many_transfers() {
    let build = |bytes: &str| {
        let source = format!(
            "kernel k\nprogram_bytes {bytes}\ninput x bf16[4096, 64]\noutput y bf16[4096, 64]\n\
             segment {{\n for i in 0..512 {{\n  a = load x[8 * i..+3, :]\n  \
             b = teng.add(a, a)\n  y[8 * i..+3, :] = store b\n }}\n}}"
        );
        let module = Source::parse(&source)?.module(&[])?;
        write_axmodel(&module).map(|_| ())
    };
    build("400 * 1024").expect("more than the default space");
    let error = build("1024").expect_err("no space for the microcode");
    assert!(error.contains("program_bytes sets the size"), "{error}");
}

#[test]
fn a_buffer_can_have_data_of_different_types() {
    let build = |view: &str| {
        let source = format!(
            "kernel k\ninput x fp8[8, 64]\noutput y fp8[8, 64]\nsegment {{\n    \
             buffer a fp4[8, 128]\n    let b = {view}\n    b[:] = load x\n    y[:] = store b\n}}\n"
        );
        let module = Source::parse(&source)?.module(&[])?;
        write_axmodel(&module).map(|_| ())
    };
    build("fp8[8, 64] of a").expect("the same number of bits");
    let error = build("fp8[8, 128] of a").expect_err("two times the data");
    assert!(error.contains("is not all data of"), "{error}");
}

#[test]
fn selected_rows_share_the_dram_rate() {
    let text = "
        kernel pick
        param n_cores = 1 in [1, 4]
        cores n_cores
        input ids s32[8]
        input table u8[64, 262144]
        output out u8[4, 8, 262144]
        segment {
            order = load ids
            for i in 0..2 {
                rows = load table[order, 131072 * i..+131072] on sdma[i]
                out[core, :, 131072 * i..+131072] = store rows on sdma[i]
            }
        }";
    let source = Source::parse(text).expect("the kernel parses");
    let mut reports = Vec::new();
    for cores in ["n_cores=1", "n_cores=4"] {
        let axmodel = write_axmodel(&source.module(&[cores]).expect("compile")).expect("write");
        reports.push(simulate(&axmodel, &Costs::MAIX2027).expect("a time"));
    }
    let moved = 2.0 * 8.0 * 262_144.0;
    assert!(reports[0].dram_bytes >= moved);
    assert!(reports[1].dram_bytes >= 4.0 * moved);
    // Each core asks for 64 bytes in a cycle in each direction, and DRAM moves 216 in all.
    let least = 4.0 * moved / Costs::MAIX2027.dram_bytes;
    assert!(reports[1].total - reports[1].launch >= least);
}

#[test]
fn one_file_gives_the_same_kernel() {
    const INNER: &str = "param n = 1 in 1..=8 step 1\nparam scale = 1.0\n";
    const LOOP: &str = "for i in 0..n {\n    include \"body\"  # each row\n}\n";
    const BODY: &str =
        "segment {\n a = load x[i]\n one = load s\n buffer b fp32[64]\n b[:] = teng.mul(a, one)\n y[i, :] = store b\n}\n";
    let read = |name: &str| match name {
        "params" => Ok(INNER.to_string()),
        "loop" => Ok(LOOP.to_string()),
        "body" => Ok(BODY.to_string()),
        _ => Err(format!("no file has the name {name}")),
    };
    let source = "# A comment.\nkernel k  # a name\ninclude \"params\"
input x fp32[n, 64]\noutput y fp32[n, 64]\nconst s = teng.fp32(scale)\ninclude \"loop\"\n";
    let definitions = ["n=3", "scale=2.5"];
    let build = |source: &Source, definitions: &[&str]| {
        let module = source.module(definitions).expect("a module");
        print(&module).expect("a text")
    };
    let files = Source::with_files(source, &read).expect("a source");
    let flat = flatten(source, &read, &definitions).expect("one file");
    let one = Source::parse(&flat).expect("a source");
    assert_eq!(build(&one, &[]), build(&files, &definitions));
    assert_eq!(build(&one, &["n=2"]), build(&files, &["n=2", "scale=2.5"]));

    let none = |_: &str| Err("no files".into());
    assert_eq!(flatten(&flat, &none, &[]).as_ref(), Ok(&flat));
    let error = |definition| flatten(&flat, &none, &[definition]).expect_err("an error");
    assert!(error("m=1").contains("the file has no parameter m"));
    assert!(error("n=1").contains("n is defined more than once"));
}
