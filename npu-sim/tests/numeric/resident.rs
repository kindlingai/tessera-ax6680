//! Resident blocks of the kernel language.
use crate::simulator::{bf16, Simulator};
use npu_sim::exec::ADDRESS_UNIT;
use npu_sim::timing::{simulate, Costs};
use npu_tinyc::asm::{pointer_names, print, write_axmodel, Module, StreamCode, PARAMS};
use npu_tinyc::compile::{Commands, Error, Source};
use npu_tinyc::isa::{Decoded, Inst};
use npu_tinyc::regs::system_dma;
use std::collections::HashSet;

const RESIDENT: &str = "kernel k
param rows = 4 in [4, 8]
cores 4
resident {
    run first = \"double.mxk\" (rows, n_cores = 4)
    run second = \"double.mxk\" (rows, groups = 3)
}
";

/// `y[g] = 2 * x[g]` for each group that the host selects.
const DOUBLE: &str = "kernel double
param n_cores = 4 in [1, 4]
param rows = 4 in [4, 8]
param groups = 2 in 1..=4
cores n_cores
flag used[groups]
for g in 0..groups {
    input x[g] bf16[rows, 64]
}
for g in 0..groups {
    output y[g] bf16[rows, 64]
}
for g in 0..groups {
    when used[g] {
        segment {
            let own = core * (rows / cores)..+rows / cores
            a = load x[g][own, :]
            b = teng.add(a, a)
            y[g][own, :] = store b
        }
    }
}
";

fn parse(source: &str) -> Result<Source, Error> {
    Source::with_files(source, &|name| match name {
        "double.mxk" => Ok(DOUBLE.into()),
        _ => Err(format!("no file has the name {name}")),
    })
}

#[test]
fn each_kernel_has_its_own_words() {
    let source = parse(RESIDENT).expect("a source");
    for group in 1..=2 {
        let definitions = [format!("command_group={group}")];
        let definitions = [definitions[0].as_str()];
        let commands = source.commands(&definitions).expect("commands");
        let names: Vec<_> = commands.commands.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["first", "second"]);
        let mut words = vec![0, 1, 2];
        for command in &commands.commands {
            assert_eq!(command.table % 2, 0);
            words.extend(command.select.last());
            words.extend([command.table, command.table + 1]);
            words.extend(command.flags.iter().flat_map(|f| f.word..f.word + f.count));
        }
        let used = words.len();
        words.sort_unstable();
        words.dedup();
        assert_eq!(
            words.len(),
            used,
            "two parts of a command use the same word"
        );
        assert!(words.iter().all(|w| *w < commands.words));
    }
}

#[test]
fn a_command_runs_only_the_parts_that_the_host_selects() {
    const VALUES: usize = 4 * 64;
    let source = parse(RESIDENT).expect("a source");
    let commands = source.commands(&[]).expect("commands");
    let module = source.module(&[]).expect("a module");
    let mut simulator = Simulator::new(&module);
    let command = &commands.commands[1];

    // The table has an address for each tensor of the command.
    let data: Vec<f32> = (0..VALUES).map(|i| i as f32 / 4.0).collect();
    let mut table = Vec::new();
    let mut outputs = Vec::new();
    for tensor in &command.inputs {
        let address = simulator.alloc(tensor.bytes());
        simulator.write(address, &bf16(&data));
        table.push(address);
    }
    for tensor in &command.outputs {
        let address = simulator.alloc(tensor.bytes());
        outputs.push(address);
        table.push(address);
    }
    let rows: Vec<u8> = table
        .iter()
        .flat_map(|address| (address / ADDRESS_UNIT).to_le_bytes())
        .collect();
    let rows_address =
        simulator.alloc((u64::from(command.rows) * 8).next_multiple_of(ADDRESS_UNIT));
    simulator.write(rows_address, &rows);

    // Word 1 stays 0, so the kernel stops after this command.
    let mut words = vec![0u32; commands.words as usize];
    words[0] = 1;
    for &word in &command.select {
        words[word as usize] = 1;
    }
    let row = rows_address / ADDRESS_UNIT;
    words[command.table as usize] = row as u32;
    words[command.table as usize + 1] = (row >> 32) as u32;
    let flag = &command.flags[0];
    assert_eq!((flag.name.as_str(), flag.count), ("used", 3));
    words[flag.word as usize] = 1;
    words[flag.word as usize + 2] = 1;
    let words: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    simulator.set("command", &words);

    simulator.run();
    let doubled: Vec<f32> = data.iter().map(|v| 2.0 * v).collect();
    let bytes = 2 * VALUES;
    assert_eq!(simulator.read(outputs[0], bytes), bf16(&doubled));
    assert_eq!(simulator.read(outputs[1], bytes), vec![0; bytes]);
    assert_eq!(simulator.read(outputs[2], bytes), bf16(&doubled));
}

#[test]
fn a_block_from_kernels_is_the_same() {
    let double = |groups| {
        let text = DOUBLE.replace("groups = 2", &format!("groups = {groups}"));
        Source::parse(&text).expect("a source")
    };
    let block = Source::resident("k", &[&double(2), &double(3)]).expect("a source");
    let text = |source: Source| {
        let module = source.module(&["command_chain=1"]).expect("a module");
        print(&module).expect("a text")
    };
    let written = parse(RESIDENT).expect("a source");
    assert_eq!(text(block), text(written));
}

#[test]
fn the_kernel_clears_the_command_with_zeros() {
    let module = parse(RESIDENT).expect("a source");
    let module = module.module(&[]).expect("a module");
    let names = pointer_names(&module);
    let pointer = names.iter().position(|n| n == PARAMS).expect("constants") as u32 * 8;

    // Core 0 loads the zeros before the constants of all commands.
    let streams = module.cores[0].code.iter().flat_map(|c| &c.streams);
    let mut from_constants = false;
    let start = streams.flat_map(|s| &s.insts).find_map(|inst| {
        match inst.decode().expect("an instruction") {
            Decoded::Ldm { offset_4b, .. } => {
                from_constants = offset_4b * 4 == pointer;
                None
            }
            Decoded::Ldi { addr, value, .. } if addr == system_dma::ADDRESS && from_constants => {
                Some(value as usize)
            }
            _ => None,
        }
    });
    let start = start.expect("a load of a constant");
    assert_eq!(module.constants[start..start + 32], [0; 32]);
}

#[test]
fn incorrect_blocks_give_the_reason() {
    for (from, to, error) in [
        ("resident {", "if 1 {", "run must be in a resident block"),
        ("run second", "run first", "the name first is in use"),
        ("groups = 3", "groups = 3, width = 1", "no parameter width"),
        ("cores 4\nres", "cores 1\nres", "command first: cores = 4"),
        (
            "resident {",
            "input x s32[8]\nresident {",
            "no tensors and segments of its own",
        ),
        ("groups = 3", "groups = 5", "groups"),
        (
            "    run second",
            "    resident {\n    }\n    run second",
            "cannot be in another one",
        ),
    ] {
        assert!(RESIDENT.contains(from), "{from}");
        let source = parse(&RESIDENT.replacen(from, to, 1)).expect(to);
        let found = source.module(&[]).map(|_| ()).expect_err(to);
        assert!(found.to_string().contains(error), "{to}: {found}");
    }
    let found = Source::parse(DOUBLE)
        .and_then(|s| s.module(&[]))
        .map(|_| ());
    let found = found.expect_err("flags");
    assert!(found.to_string().contains("can have flags"), "{found}");
    let ahead = ["command_ahead=64", "early_copy=0"];
    let found = parse(RESIDENT).and_then(|s| s.module(&ahead)).map(|_| ());
    let found = found.expect_err("two settings");
    assert!(found.to_string().contains("needs command_merge"), "{found}");
    assert!(
        Source::parse(RESIDENT).is_err(),
        "a kernel without its files"
    );
}

#[test]
fn the_kernel_starts_the_next_command() {
    const VALUES: usize = 4 * 64;
    const COMMANDS: usize = 5;
    // The first kernel runs on one core, and the second one on four.
    let source = RESIDENT.replace("n_cores = 4", "n_cores = 1");
    let source = parse(&source).expect("a source");
    let commands = source.commands(&["command_chain=1"]).expect("commands");
    let module = source.module(&["command_chain=1"]).expect("a module");
    let cores: Vec<_> = commands.commands.iter().map(|c| c.cores).collect();
    assert_eq!(cores, [1, 4]);
    let next = commands.next.expect("the address of the next command") as usize;
    let mut simulator = Simulator::new(&module);
    let bytes = 4 * u64::from(commands.words);
    let records: Vec<u64> = (0..COMMANDS).map(|_| simulator.alloc(bytes)).collect();
    let data: Vec<f32> = (0..VALUES).map(|i| i as f32 / 4.0).collect();
    let rows: Vec<u64> = (0..=COMMANDS)
        .map(|_| simulator.alloc(2 * VALUES as u64))
        .collect();
    simulator.write(rows[0], &bf16(&data));

    // Each command doubles the output of the command before it.
    let mut all = Vec::new();
    for at in 0..COMMANDS {
        let command = &commands.commands[at % 2];
        let mut table = vec![0u64; command.rows as usize];
        table[0] = rows[at] / ADDRESS_UNIT;
        table[command.inputs.len()] = rows[at + 1] / ADDRESS_UNIT;
        let place = simulator.alloc((8 * table.len()) as u64);
        let table: Vec<u8> = table.iter().flat_map(|row| row.to_le_bytes()).collect();
        simulator.write(place, &table);
        let mut words = vec![0u32; commands.words as usize];
        // The last command stops the kernel.
        (words[0], words[1], words[2]) = (1, u32::from(at + 1 < COMMANDS), at as u32);
        for &word in &command.select {
            words[word as usize] = 1;
        }
        words[command.flags[0].word as usize] = 1;
        let after = records[(at + 1) % COMMANDS] / ADDRESS_UNIT;
        for (first, address) in [(command.table, place / ADDRESS_UNIT), (next as u32, after)] {
            words[first as usize] = address as u32;
            words[first as usize + 1] = (address >> 32) as u32;
        }
        let words: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        simulator.write(records[at], &words);
        all.push(words);
    }
    simulator.set("command", &all[0]);

    simulator.run();
    let factor = f32::from(1u8 << COMMANDS);
    let want: Vec<f32> = data.iter().map(|v| factor * v).collect();
    assert_eq!(simulator.read(rows[COMMANDS], 2 * VALUES), bf16(&want));
}

/// `y = w - x`. Each part has jobs of its own. No kernel writes `w`, so its load can run during
/// the command before. `gap` moves the tensors to OCM that a command without it does not use.
pub(crate) const SUBTRACT: &str = "kernel subtract
param n_cores = 4 in [1, 4]
param parts = 1 in [1, 32]
param gap = 0 in 0..=131072
cores n_cores
program_bytes 8192
input x fp32[128, 16]
fixed input w fp32[128, 16]
output y fp32[128, 16]
segment {
    if gap > 0 {
        buffer unused fp32[gap, 16]
    }
    let rows = 128 / cores / parts
    for part in 0..parts {
        let own = (core * parts + part) * rows..+rows
        a = load x[own, :]
        b = load w[own, :]
        buffer c fp32[rows, 16]
        c[:] = teng.sub(b, a)
        y[own, :] = store c
    }
}
";

#[test]
fn a_run_line_names_the_fixed_inputs() {
    let text = |kernel: &str, fixed: &str| {
        let runs = format!("run a = \"file\"{fixed}\n run b = \"file\"{fixed}");
        let block = format!("kernel k\ncores 4\nresident {{\n {runs}\n}}\n");
        let source = Source::with_files(&block, &|_| Ok(kernel.into())).expect("a source");
        let module = source.module(&["command_ahead=65536"])?;
        print(&module)
    };
    let plain = SUBTRACT.replace("fixed input", "input");
    let fixed = text(SUBTRACT, "");
    assert_eq!(text(&plain, " fixed w"), fixed);
    assert_ne!(text(&plain, " fixed x"), fixed);
    let error = text(&plain, " fixed v").expect_err("no input v");
    assert!(error.contains("no input has the name v"), "{error}");
}

/// The same function. On cores 0 to 2, only one of the segments runs, and it is a different one on
/// each core. All of them run on core 3, and only the last one gives the correct data.
pub(crate) const CHOICES: &str = "kernel choices
cores 4
program_bytes 8192
input x fp32[128, 16]
fixed input w fp32[128, 16]
output y fp32[128, 16]
const words = sdma.words(1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0)
let own = core * 32..+32
segment {
    keep runs = load (s32[4, 8] of words)[core, :]
}
for part in 0..3 {
    when runs[part] {
        segment {
            a = load x[own, :]
            b = load w[own, :]
            buffer c fp32[32, 16]
            if core == 3 && part < 2 {
                c[:] = teng.add(b, a)
            } else {
                c[:] = teng.sub(b, a)
            }
            y[own, :] = store c
        }
    }
}
";

/// The same function, in a segment that runs for each half.
pub(crate) const HALVES: &str = "kernel halves
program_bytes 8192
input x fp32[128, 16]
fixed input w fp32[128, 16]
output y fp32[128, 16]
const words = sdma.words(0, 32, 0, 0, 0, 0, 0, 0, 4096, 64, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)
let steps = s32[3, 8] of words
segment {
    keep buffer pass s32[8]
    pass[:] = load steps[0, :]
}
segment until pass[2] {
    let next = s32[8] at steps + pass[1]
    a = load fp32[64, 16] at x + pass[0]
    b = load fp32[64, 16] at w + pass[0]
    buffer c fp32[64, 16]
    c[:] = teng.sub(b, a)
    let to = fp32[64, 16] at y + pass[0]
    to[:] = store c on sdma[0]
    pass[:] = load next on sdma[1]
}
";

#[test]
fn a_list_has_the_early_bytes_of_each_command() {
    let kernel = Source::parse(SUBTRACT).expect("a source");
    let block = Source::resident("k", &[&kernel; 4]).expect("a source");
    let labels = |setting: &str| -> HashSet<String> {
        let module = block.module(&[setting]).expect("a module");
        let codes = module.cores.into_iter().flat_map(|core| core.code);
        let labels = codes.flat_map(|code| code.streams).map(|s| s.label);
        labels.filter(|label| label.contains(".near")).collect()
    };
    let all = labels("command_ahead=1024");
    assert_eq!(labels("command_ahead=[0, 1024, 1024, 1024]"), all);
    let parts = [
        labels("command_ahead=[0, 1024, 0, 0]"),
        labels("command_ahead=[0, 0, 1024, 0]"),
        labels("command_ahead=[0, 0, 0, 1024]"),
    ];
    assert!(parts.iter().all(|part| !part.is_empty()));
    assert!(parts[0].is_disjoint(&parts[1]) && parts[1].is_disjoint(&parts[2]));
    assert!(block.module(&["command_ahead=[0, 0.5, 0, 0]"]).is_err());
}

#[test]
fn each_choice_of_commands_gives_the_data_of_the_commands_in_turn() {
    let one_core = SUBTRACT.replace("n_cores = 4", "n_cores = 1");
    let gap = |text: &str, rows: u32| text.replace("gap = 0", &format!("gap = {rows}"));
    check_choices([SUBTRACT, SUBTRACT, &one_core, &gap(SUBTRACT, 256)], true);
    // One core has no exchange between the commands.
    let after = gap(&one_core, 256);
    check_choices([&one_core, &one_core, &after, &after], true);
    check_choices([HALVES, &one_core, HALVES, SUBTRACT], true);
    check_choices([CHOICES, &one_core, CHOICES, SUBTRACT], true);
    // The microcode of all commands does not fit in OCM, so each command copies its own.
    let large = SUBTRACT.replace("parts = 1", "parts = 32");
    let after_large = gap(&large, 256);
    check_choices([&large, &large, &after_large, &after_large], true);
    // The place of `w` is the place of `c` two commands before.
    let same = gap(&one_core, 128);
    check_choices([&one_core, &one_core, &same, &same], false);
    // The place of `w` in the last command is the place of `c` in the command before.
    let full = gap(&one_core, 112_976);
    check_choices([&one_core, &one_core, &full, &after], false);
}

#[test]
fn one_core_can_have_a_segment_before_the_first_exchange() {
    let body = SUBTRACT.find("segment {").expect("a segment");
    let texts = [0, 1, 2, 3].map(|core| {
        // The core replaces rows that core 0 stores after the exchange.
        let first = format!(
            "if core == {core} {{\n segment {{\n  a = load w[..32, :]\n  y[..32, :] = store a\n }}\n}}\n\
             segment {{\n exchange\n}}\n"
        );
        [&SUBTRACT[..body], &first, &SUBTRACT[body..]].concat()
    });
    let [a, b, c, d] = texts.each_ref().map(String::as_str);
    check_choices([a, b, c, d], false);
    check_choices([a, SUBTRACT, d, SUBTRACT], false);
}

/// `far` shows that the data of a command can be in OCM from two commands before.
fn check_choices(texts: [&str; 4], far: bool) {
    let kernels = texts.map(|text| Source::parse(text).expect("a source"));
    let block = Source::resident("k", &kernels.each_ref()).expect("a source");
    let mut all = HashSet::new();
    // The loads before a command are complete, in part, or not there.
    let choices: [&[&str]; 9] = [
        &[],
        &["command_merge=0"],
        &["early_copy=0"],
        &["early_copy=0", "command_merge=0"],
        &["command_ahead=65536"],
        &["command_ahead=512"],
        &["command_ahead=512", "command_far=512"],
        &["command_ahead=65536", "command_far=[0, 0, 256, 1024]"],
        &["command_ahead=[0, 1024, 256, 1536]"],
    ];
    for settings in choices {
        let definitions = [&["command_chain=1"], settings].concat();
        let commands = block.commands(&definitions).expect("commands");
        let module = block.module(&definitions).expect("a module");
        let text = print(&module).expect("a text");
        assert_eq!(npu_tinyc::asm::parse(&text).expect("a module"), module);
        let codes = module.cores.iter().flat_map(|core| &core.code);
        let streams = codes.flat_map(|code| &code.streams);
        let labels: Vec<_> = streams.map(|stream| stream.label.as_str()).collect();
        let is_set = |name| settings.iter().any(|s| s[8..].starts_with(name));
        let has = |name| labels.iter().any(|label| label.contains(name));
        assert_eq!(has("ahead"), is_set("ahead"));
        assert_eq!(has("far"), is_set("far") && far);
        let has_effect = far || !is_set("far");
        assert_eq!(all.insert(text), has_effect, "{settings:?}");

        // The time model also finds a microcode copy that starts before the last one ends.
        let file = write_axmodel(&module).expect("a file");
        simulate(&file, &Costs::MAIX2027).expect("a time");
        check_passes(&module, &commands, settings);
    }
}

/// The data of each pass is correct.
fn check_passes(module: &Module, commands: &Commands, settings: &[&str]) {
    const VALUES: usize = 128 * 16;
    let bytes =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let count = commands.commands.len();
    let mut simulator = Simulator::new(module);
    // Each pass runs one choice of the commands, with its own weights. Each command uses the
    // output of the last one.
    let weight = |choice: usize, kernel: usize, i: usize| (i % 7 + 10 * kernel + choice) as f32;
    // The second turn starts after a pass with all commands.
    let choices = 1usize << count;
    let passes = 2 * choices;
    let next = commands.next.expect("the address of the next command");
    let record = 4 * u64::from(commands.words);
    let records: Vec<u64> = (0..passes).map(|_| simulator.alloc(record)).collect();
    let mut x = simulator.alloc(4 * VALUES as u64);
    simulator.write(x, &bytes(&vec![0.0; VALUES]));
    let mut want = vec![0.0f32; VALUES];
    let mut first = Vec::new();
    for pass in 0..passes {
        let choice = pass % choices;
        let mut words = vec![0u32; commands.words as usize];
        (words[0], words[1]) = (1, u32::from(pass + 1 < passes));
        let mut set_address = |at: u32, address: u64| {
            let row = address / ADDRESS_UNIT;
            words[at as usize] = row as u32;
            words[at as usize + 1] = (row >> 32) as u32;
        };
        set_address(next, records[(pass + 1) % passes]);
        let mut selected: Vec<u32> = Vec::new();
        for (kernel, command) in commands.commands.iter().enumerate() {
            if choice >> kernel & 1 == 0 {
                continue;
            }
            let y = simulator.alloc(4 * VALUES as u64);
            let w = simulator.alloc(4 * VALUES as u64);
            let data: Vec<f32> = (0..VALUES).map(|i| weight(choice, kernel, i)).collect();
            simulator.write(w, &bytes(&data));
            let rows = [x, w, y, 0].map(|address| address / ADDRESS_UNIT);
            let table = simulator.alloc(8 * u64::from(command.rows));
            simulator.write(table, &rows.map(u64::to_le_bytes).concat());
            set_address(command.table, table);
            selected.extend(&command.select);
            for (i, value) in want.iter_mut().enumerate() {
                *value = weight(choice, kernel, i) - *value;
            }
            x = y;
        }
        for word in selected {
            words[word as usize] = 1;
        }
        let words: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        simulator.write(records[pass], &words);
        first = match pass {
            0 => words,
            _ => first,
        };
    }
    simulator.set("command", &first);
    simulator.run();
    assert_eq!(simulator.read(x, 4 * VALUES), bytes(&want), "{settings:?}");
}

/// Commands that copy their own microcode, with loads for the next commands.
fn early_loads() -> (Module, Commands) {
    let kernel = SUBTRACT.replace("parts = 1", "parts = 32");
    let kernel = Source::parse(&kernel).expect("a source");
    let block = Source::resident("k", &[&kernel; 4]).expect("a source");
    let settings = ["command_chain=1", "command_ahead=65536"];
    let module = block.module(&settings).expect("a module");
    (module, block.commands(&settings).expect("commands"))
}

#[test]
fn one_copy_has_the_microcode_of_a_segment_and_its_early_loads() {
    let (module, _) = early_loads();
    let mut early = 0;
    for code in module.cores.iter().flat_map(|core| &core.code) {
        let is_early = |s: &StreamCode| s.label.contains(".ahead");
        if code.streams.iter().any(is_early) {
            assert!(!is_early(&code.streams[0]), "{}", code.name);
            early += 1;
        }
    }
    assert!(early > 0, "no early loads");
}

/// Each segment that can be the last one of its command has the loads for the next command.
#[test]
fn each_last_segment_has_early_loads() {
    let kernel = Source::parse(CHOICES).expect("a source");
    let block = Source::resident("k", &[&kernel; 2]).expect("a source");
    let module = block.module(&["command_ahead=65536"]).expect("a module");
    for core in &module.cores {
        let streams = core.code.iter().flat_map(|code| &code.streams);
        let is_load = |label: &str| label.contains(".core.") && label.ends_with(".near");
        assert_eq!(streams.filter(|stream| is_load(&stream.label)).count(), 3);
    }
}

#[test]
#[should_panic(expected = "does not wait for a write of the microcode copy of program 0")]
fn early_loads_need_their_microcode_first() {
    let (mut module, commands) = early_loads();
    let wait = Inst::wait_idle(1);
    let programs = module.cores.iter_mut().flat_map(|core| &mut core.programs);
    for statement in programs.flat_map(|program| &mut program.statements) {
        if statement.inst == wait {
            statement.inst = Inst::nop();
        }
    }
    check_passes(&module, &commands, &[]);
}
