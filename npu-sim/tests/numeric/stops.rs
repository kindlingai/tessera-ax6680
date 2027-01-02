//! Stops in resident blocks. The host works between two commands of a pass.
use crate::resident::{CHOICES, HALVES, SUBTRACT};
use crate::simulator::Simulator;
use npu_sim::exec::{Memory, ADDRESS_UNIT};
use npu_sim::timing::{simulate_path, Costs};
use npu_tinyc::asm::write_axmodel;
use npu_tinyc::compile::{Commands, Part, Source};

const VALUES: usize = 128 * 16;
/// Elements of a command that all kernels have.
const START: usize = 0;
const CONTINUE: usize = 1;
const NUMBER: usize = 2;
/// The number of the record before stop `i` is `FIRST_MARK + i`.
const FIRST_MARK: u32 = 2;

fn fp32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Data that the host compares or writes.
type Data = Vec<(u64, Vec<u8>)>;

/// The work of the host at a stop.
#[derive(Default)]
struct Stop {
    results: Data,
    writes: Data,
}

/// Records for passes, and the work of the host between them.
struct Plan {
    first: Vec<u32>,
    last: Vec<u32>,
    records: Data,
    stops: Vec<Stop>,
    /// The output of each command, and the number of stops before the command.
    outputs: Vec<(u64, usize)>,
    result: (u64, Vec<u8>),
}

fn set_address(record: &mut [u32], at: u32, address: u64) {
    let row = address / ADDRESS_UNIT;
    record[at as usize] = row as u32;
    record[at as usize + 1] = (row >> 32) as u32;
}

/// Each pass has the parts of the block for which its bit is 1. `y = w - x` for each kernel, and
/// `x` is the output of the kernel before it. The host gives a new `x` at each stop. It gives the
/// `w` of the next kernels only at the stop before them, or all of them before the launch if they
/// are `fixed`.
fn plan(commands: &Commands, passes: &[usize], simulator: &mut Simulator, fixed: bool) -> Plan {
    let next = commands.next.expect("the address of the next command");
    let count = commands.words as usize;
    let weights = |kernel: usize, pass: usize| -> Vec<f32> {
        (0..VALUES)
            .map(|i| (i % 7 + 10 * kernel + pass) as f32)
            .collect()
    };
    let mut x = simulator.alloc(4 * VALUES as u64);
    let mut value = vec![1.0f32; VALUES];
    let mut stops = vec![Stop::default()];
    stops[0].writes.push((x, fp32(&value)));
    let mut outputs = Vec::new();
    let mut records = vec![vec![0u32; count]];
    for (pass, &parts) in passes.iter().enumerate() {
        if pass > 0 {
            records.push(vec![0; count]);
        }
        let more = u32::from(pass + 1 < passes.len());
        let record = records.last_mut().expect("a record");
        (record[START], record[CONTINUE]) = (1, more);
        for (part, command) in commands.commands.iter().enumerate() {
            if parts >> part & 1 == 0 {
                continue;
            }
            let record = records.last_mut().expect("a record");
            for &word in &command.select {
                record[word as usize] = 1;
            }
            if command.rows == 0 {
                record[NUMBER] = FIRST_MARK + stops.len() as u32 - 1;
                let results = vec![(x, fp32(&value))];
                value.iter_mut().for_each(|v| *v = 3.0 - *v);
                let writes = vec![(x, fp32(&value))];
                stops.push(Stop { results, writes });
                records.push(vec![0; count]);
                records.last_mut().expect("a record")[CONTINUE] = more;
                continue;
            }
            let [y, w] = [(); 2].map(|()| simulator.alloc(4 * VALUES as u64));
            let weights = weights(part, pass);
            for (value, weight) in value.iter_mut().zip(&weights) {
                *value = weight - *value;
            }
            let at = if fixed { 0 } else { stops.len() - 1 };
            stops[at].writes.push((w, fp32(&weights)));
            outputs.push((y, stops.len() - 1));
            let table = simulator.alloc(8 * u64::from(command.rows));
            let rows = [x, w, y, 0].map(|address| address / ADDRESS_UNIT);
            simulator.write(table, &rows.map(u64::to_le_bytes).concat());
            set_address(record, command.table, table);
            x = y;
        }
    }
    let bytes = 4 * count as u64;
    let places: Vec<u64> = records.iter().map(|_| simulator.alloc(bytes)).collect();
    let following = places.iter().cycle().skip(1);
    for (record, &after) in records.iter_mut().zip(following) {
        set_address(record, next, after);
    }
    let mut last = vec![0; count];
    last[START] = 1;
    set_address(&mut last, next, places[0]);
    Plan {
        first: records[0].clone(),
        last,
        records: places
            .into_iter()
            .zip(records.iter().map(|r| words(r)))
            .collect(),
        stops,
        outputs,
        result: (x, fp32(&value)),
    }
}

/// Run the plan. The host ends it at stop `cancel`, if there is one.
fn check(plan: &Plan, count: usize, simulator: &mut Simulator, file: &[u8], cancel: Option<usize>) {
    let wrong = fp32(&[f32::NAN; VALUES]);
    for stop in &plan.stops {
        for (address, _) in &stop.writes {
            simulator.write(*address, &wrong);
        }
    }
    for (address, _) in &plan.outputs {
        simulator.write(*address, &wrong);
    }
    for (address, data) in plan.records.iter().chain(&plan.stops[0].writes) {
        simulator.write(*address, data);
    }
    let (command, _) = simulator.tensor("command");
    let (done, bytes) = simulator.tensor("done");
    let mut at = 1;
    let mut work = |memory: &mut Memory| {
        let mut rows = vec![0; bytes];
        memory.read(done, &mut rows).expect("the rows of the cores");
        let mark = (FIRST_MARK + at as u32 - 1).to_le_bytes();
        let is_marked = |row: &[u8]| row[4 * NUMBER..][..4] == mark;
        if at == plan.stops.len() || !rows.chunks(4 * count).all(is_marked) {
            return;
        }
        for (address, want) in &plan.stops[at].results {
            let mut data = vec![0; want.len()];
            memory.read(*address, &mut data).expect("a result");
            assert!(data == *want, "the results before stop {at}");
        }
        if cancel == Some(at) {
            memory.write(command, &words(&plan.last)).expect("the end");
            return;
        }
        for (address, data) in &plan.stops[at].writes {
            memory.write(*address, data).expect("data of the host");
        }
        memory.write(command, &1u32.to_le_bytes()).expect("a start");
        at += 1;
    };
    let branches = simulator.run_with_host(&mut work);
    assert_eq!(at, cancel.unwrap_or(plan.stops.len()), "stops");
    simulate_path(file, &Costs::MAIX2027, &branches).expect("a time");
    match cancel {
        None => assert!(simulator.read(plan.result.0, 4 * VALUES) == plan.result.1),
        Some(stop) => {
            for (address, _) in plan.outputs.iter().filter(|(_, after)| *after >= stop) {
                assert!(simulator.read(*address, 4 * VALUES) == wrong, "{stop}");
            }
        }
    }
    // The kernel leaves its first command for the next launch.
    assert!(simulator.read(command, 4 * count) == words(&plan.first));
}

/// Run all choices of the parts, and end some of the runs at a stop.
fn check_choices(parts: &[Part], settings: &[&str]) {
    let block = Source::resident_parts("k", parts).expect("a source");
    let definitions = [&["command_chain=1"], settings].concat();
    let commands = block.commands(&definitions).expect("commands");
    let module = block.module(&definitions).expect("a module");
    let file = write_axmodel(&module).expect("a file");
    let mut simulator = Simulator::new(&module);
    // The pass with all parts is between passes that skip some of them.
    let choices = 1 << parts.len();
    let passes: Vec<usize> = (0..choices).map(|i| i * 37 % choices).collect();
    let fixed = settings.iter().any(|s| s.starts_with("stop_ahead"));
    let plan = plan(&commands, &passes, &mut simulator, fixed);
    simulator.set("command", &words(&plan.first));
    let count = commands.words as usize;
    for cancel in [Some(1), Some(plan.stops.len() - 1), None] {
        check(&plan, count, &mut simulator, &file, cancel);
    }
}

#[test]
fn the_host_works_at_each_choice_of_stops() {
    let one_core = SUBTRACT.replace("n_cores = 4", "n_cores = 1");
    // The microcode of all commands does not fit in OCM.
    let large = SUBTRACT.replace("parts = 1", "parts = 32");
    let settings: [&[&str]; 8] = [
        &[],
        &["early_copy=0", "command_merge=0"],
        &["command_ahead=65536"],
        &["command_ahead=65536", "command_far=65536"],
        &["command_group=1"],
        &["stop_ahead=65536"],
        &["stop_ahead=512", "command_group=1"],
        &["stop_ahead=65536", "command_ahead=65536", "command_far=512"],
    ];
    for texts in [
        [SUBTRACT, SUBTRACT, &one_core, HALVES],
        [&one_core, &large, &large, &large],
        // Without an exchange, only the word `fixed` shows which loads can run early.
        [&one_core, &one_core, &one_core, &one_core],
        [CHOICES, &one_core, CHOICES, CHOICES],
    ] {
        let kernels = texts.map(|text| Source::parse(text).expect("a source"));
        let [a, b, c, d] = kernels.each_ref().map(|k| Part::Run(k, &[]));
        for settings in settings {
            check_choices(&[a, Part::Stop, Part::Stop, b, c, d], settings);
            check_choices(&[b, c, d, Part::Stop, a], settings);
        }
    }
}

/// The two commands after a stop have their weights before the host starts them.
#[test]
fn weights_load_before_the_start() {
    let kernel = Source::parse(SUBTRACT).expect("a source");
    let run = Part::Run(&kernel, &[]);
    let block = Source::resident_parts("k", &[run, Part::Stop, run, run]).expect("a source");
    let definitions = ["command_chain=1", "stop_ahead=65536"];
    let commands = block.commands(&definitions).expect("commands");
    let module = block.module(&definitions).expect("a module");
    let file = write_axmodel(&module).expect("a file");
    let mut simulator = Simulator::new(&module);
    let mut plan = plan(&commands, &[0b1111], &mut simulator, true);
    // The writes before the launch are `x`, and then `w` of each command.
    let weights = plan.stops[0].writes.iter().skip(2);
    let other: Data = weights.map(|(w, data)| (*w, vec![0; data.len()])).collect();
    assert_eq!(other.len(), 2);
    plan.stops[1].writes.extend(other);
    simulator.set("command", &words(&plan.first));
    let count = commands.words as usize;
    check(&plan, count, &mut simulator, &file, None);
}

/// The commands after a stop run in the same pass.
#[test]
fn a_stop_takes_less_time_than_a_pass() {
    let kernel = Source::parse(SUBTRACT).expect("a source");
    let run = Part::Run(&kernel, &[]);
    let parts = [&[run, Part::Stop][..], &[run; 32]].concat();
    let block = Source::resident_parts("k", &parts).expect("a source");
    let definitions = ["command_chain=1"];
    let commands = block.commands(&definitions).expect("commands");
    let module = block.module(&definitions).expect("a module");
    let file = write_axmodel(&module).expect("a file");
    let last = 1 << (parts.len() - 1);
    let [stop, pass] = [vec![0b11 | last], vec![0b01, last]].map(|passes: Vec<usize>| {
        let mut simulator = Simulator::new(&module);
        let plan = plan(&commands, &passes, &mut simulator, false);
        let all = plan.records.iter().chain(&plan.stops[0].writes);
        all.for_each(|(address, data)| simulator.write(*address, data));
        simulator.set("command", &words(&plan.first));
        let (command, _) = simulator.tensor("command");
        // The host starts the second record at once.
        let mut polls = 0;
        let branches = simulator.run_with_host(&mut |memory| {
            polls += 1;
            if polls > 2 {
                memory.write(command, &1u32.to_le_bytes()).expect("a start");
            }
        });
        simulate_path(&file, &Costs::MAIX2027, &branches)
            .expect("a time")
            .total
    });
    assert!(stop < pass, "a stop: {stop} ns, a pass: {pass} ns");
}

#[test]
fn incorrect_stops_give_the_reason() {
    let kernel = Source::parse(SUBTRACT).expect("a source");
    let run = Part::Run(&kernel, &[]);
    let source = Source::resident_parts("k", &[run, Part::Stop, run]).expect("a source");
    let found = source.module(&["stop_ahead=64"]).map(|_| ());
    assert!(found
        .expect_err("no chain")
        .to_string()
        .contains("stop_ahead needs"));
    let block = |lines: &str| format!("kernel k\nresident {{\n{lines}\n}}");
    let run = |name: &str| format!("run {name} = \"one\"\n");
    let [a, b] = ["a", "b"].map(run);
    let link = "run l = \"link\"";
    for (text, error) in [
        (
            "kernel k\nstop s".into(),
            "stop must be in a resident block",
        ),
        (block(&format!("stop s\n{a}")), "between two commands"),
        (block(&format!("{a}stop s")), "between two commands"),
        (block(&format!("{a}stop a\n{b}")), "the name a is in use"),
        (
            block(&format!("{a}when a[0] {{\nstop s\n}}\n{b}")),
            "must not be in a when",
        ),
        (
            block(&format!("{a}stop s\n{link}")),
            "with channels cannot have a stop",
        ),
    ] {
        let one = SUBTRACT.replace("n_cores = 4", "n_cores = 1");
        let link = "kernel l\ninput x bf16[2, 64]\nchip 0\nchannel 0 {\n}";
        let read = |name: &str| match name {
            "link" => Ok(link.into()),
            _ => Ok(one.clone()),
        };
        let source = Source::with_files(&text, &read);
        let found = source.and_then(|s| s.module(&[])).map(|_| ());
        let found = found.expect_err(&text);
        assert!(found.to_string().contains(error), "{text}: {found}");
    }
}
