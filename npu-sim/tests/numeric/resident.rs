//! Resident blocks of the kernel language.
use crate::simulator::{bf16, Simulator};
use npu_sim::exec::ADDRESS_UNIT;
use npu_tinyc::asm::{pointer_names, print, PARAMS};
use npu_tinyc::compile::Source;
use npu_tinyc::isa::Decoded;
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

fn parse(source: &str) -> Result<Source, String> {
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
        assert!(found.contains(error), "{to}: {found}");
    }
    let found = Source::parse(DOUBLE)
        .and_then(|s| s.module(&[]))
        .map(|_| ());
    let found = found.expect_err("flags");
    assert!(found.contains("can have flags"), "{found}");
    let ahead = ["command_ahead=64", "early_copy=0"];
    let found = parse(RESIDENT).and_then(|s| s.module(&ahead)).map(|_| ());
    let found = found.expect_err("two settings");
    assert!(found.contains("needs command_merge"), "{found}");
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
/// the command before.
const SUBTRACT: &str = "kernel subtract
param n_cores = 4 in [1, 4]
param parts = 1 in [1, 32]
cores n_cores
program_bytes 8192
input x fp32[128, 16]
fixed input w fp32[128, 16]
output y fp32[128, 16]
segment {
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
fn each_choice_of_commands_gives_the_data_of_the_commands_in_turn() {
    let one_core = SUBTRACT.replace("n_cores = 4", "n_cores = 1");
    check_choices([SUBTRACT, SUBTRACT, &one_core, SUBTRACT]);
    // One core has no exchange between the commands.
    check_choices([&one_core; 4]);
    // The microcode of all commands does not fit in OCM, so each command copies its own.
    let large = SUBTRACT.replace("parts = 1", "parts = 32");
    check_choices([&large; 4]);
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
    check_choices([a, b, c, d]);
    check_choices([a, SUBTRACT, d, SUBTRACT]);
}

fn check_choices(texts: [&str; 4]) {
    const VALUES: usize = 128 * 16;
    let count = texts.len();
    let bytes =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let kernels = texts.map(|text| Source::parse(text).expect("a source"));
    let block = Source::resident("k", &kernels.each_ref()).expect("a source");
    let mut all = HashSet::new();
    // The loads before a command are complete, in part, or not there.
    let choices: [&[&str]; 6] = [
        &[],
        &["command_merge=0"],
        &["early_copy=0"],
        &["early_copy=0", "command_merge=0"],
        &["command_ahead=65536"],
        &["command_ahead=512"],
    ];
    for settings in choices {
        let definitions = [&["command_chain=1"], settings].concat();
        let commands = block.commands(&definitions).expect("commands");
        let module = block.module(&definitions).expect("a module");
        let text = print(&module).expect("a text");
        assert_eq!(npu_tinyc::asm::parse(&text).expect("a module"), module);
        assert!(all.insert(text), "{settings:?} has no effect");
        let names = module.cores.iter().flat_map(|core| &core.code);
        let loads = names.filter(|code| code.name.starts_with("ahead")).count();
        let ahead = settings.iter().any(|s| s.starts_with("command_ahead"));
        assert_eq!(loads > 0, ahead);

        let mut simulator = Simulator::new(&module);
        let weights: Vec<u64> = (0..count)
            .map(|kernel| {
                let address = simulator.alloc(4 * VALUES as u64);
                let data: Vec<f32> = (0..VALUES).map(|i| (i % 7 + 10 * kernel) as f32).collect();
                simulator.write(address, &bytes(&data));
                address
            })
            .collect();
        // Each pass runs one choice of the commands. Each command uses the output of the last one.
        let passes = 1usize << count;
        let next = commands.next.expect("the address of the next command");
        let record = 4 * u64::from(commands.words);
        let records: Vec<u64> = (0..passes).map(|_| simulator.alloc(record)).collect();
        let mut x = simulator.alloc(4 * VALUES as u64);
        simulator.write(x, &bytes(&vec![0.0; VALUES]));
        let mut want = vec![0.0f32; VALUES];
        let mut first = Vec::new();
        for choice in 0..passes {
            let mut words = vec![0u32; commands.words as usize];
            (words[0], words[1]) = (1, u32::from(choice + 1 < passes));
            let mut set_address = |at: u32, address: u64| {
                let row = address / ADDRESS_UNIT;
                words[at as usize] = row as u32;
                words[at as usize + 1] = (row >> 32) as u32;
            };
            set_address(next, records[(choice + 1) % passes]);
            let mut selected: Vec<u32> = Vec::new();
            for (kernel, command) in commands.commands.iter().enumerate() {
                if choice >> kernel & 1 == 0 {
                    continue;
                }
                let y = simulator.alloc(4 * VALUES as u64);
                let rows = [x, weights[kernel], y, 0].map(|address| address / ADDRESS_UNIT);
                let table = simulator.alloc(8 * u64::from(command.rows));
                simulator.write(table, &rows.map(u64::to_le_bytes).concat());
                set_address(command.table, table);
                selected.extend(&command.select);
                for (i, value) in want.iter_mut().enumerate() {
                    *value = (i % 7 + 10 * kernel) as f32 - *value;
                }
                x = y;
            }
            for word in selected {
                words[word as usize] = 1;
            }
            let words: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            simulator.write(records[choice], &words);
            first = match choice {
                0 => words,
                _ => first,
            };
        }
        simulator.set("command", &first);
        simulator.run();
        assert_eq!(simulator.read(x, 4 * VALUES), bytes(&want), "{settings:?}");
    }
}
