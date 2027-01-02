//! The `.axmodel` container: an ONNX model with one `neu mode` node.

use super::{Argument, FixedData, Module};
use flatbuffers::{FlatBufferBuilder, TableFinishedWIPOffset, WIPOffset};

/// Microcode of one core, in the layout of the container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreCode {
    pub words: Vec<u64>,
    pub programs: Vec<ProgramSpan>,
}

/// Byte range of a dispatcher program in the microcode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramSpan {
    pub vnpu: u8,
    pub offset: u32,
    pub bytes: u32,
}

/// Microcode of C2C, in the layout of the container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkCode {
    pub words: Vec<u64>,
    /// Channel, byte offset and size of each program.
    pub programs: Vec<(u8, u32, u32)>,
    pub sync_base: u8,
}

/// Names of the DRAM pointers that the runtime writes at OCM address 0, in order: memory that
/// is not for one core, each argument and its byte offset, the constants, then core memory.
pub fn pointer_names(module: &Module) -> Vec<String> {
    match &module.pointers {
        Some(names) => names.clone(),
        None => usual_pointer_names(module),
    }
}

pub(super) fn usual_pointer_names(module: &Module) -> Vec<String> {
    let core_region = |name: &str| name == CORE_SHARED_MEMORY;
    let mut names = Vec::new();
    for region in &module.shared {
        if !core_region(&region.name) {
            names.push(region.name.clone());
        }
    }
    for argument in module.inputs.iter().chain(&module.outputs) {
        names.push(argument.name.clone());
        names.push(offset_name(argument));
    }
    if !module.constants.is_empty() {
        names.push(PARAMS.into());
    }
    for fixed in &module.fixed {
        if !names.contains(&fixed.name) {
            names.push(fixed.name.clone());
        }
    }
    for region in &module.shared {
        if core_region(&region.name) {
            names.push(region.name.clone());
        }
    }
    names
}

type Table = WIPOffset<TableFinishedWIPOffset>;

enum Field {
    U8(u8),
    U32(u32),
    U64(u64),
    Ref(u32),
}

fn table(fbb: &mut FlatBufferBuilder, fields: &[(u16, Field)]) -> Table {
    let start = fbb.start_table();
    for (index, field) in fields {
        let slot = 4 + 2 * index;
        match field {
            Field::U8(v) => fbb.push_slot_always(slot, *v),
            Field::U32(v) => fbb.push_slot_always(slot, *v),
            Field::U64(v) => fbb.push_slot_always(slot, *v),
            Field::Ref(at) => fbb.push_slot_always(slot, Table::new(*at)),
        }
    }
    WIPOffset::new(fbb.end_table(start).value())
}

fn tables(fbb: &mut FlatBufferBuilder, items: &[Table]) -> Field {
    Field::Ref(fbb.create_vector(items).value())
}

fn text(fbb: &mut FlatBufferBuilder, value: &str) -> Field {
    Field::Ref(fbb.create_string(value).value())
}

/// Name and size of a DRAM tensor.
fn tensor(fbb: &mut FlatBufferBuilder, name: &str, bytes: u64) -> Table {
    let name = text(fbb, name);
    table(fbb, &[(0, name), (2, Field::U64(bytes))])
}

fn core_table(fbb: &mut FlatBufferBuilder, module: &Module, code: &CoreCode) -> Table {
    let words = Field::Ref(fbb.create_vector(&code.words).value());
    let mut programs = Vec::new();
    for span in &code.programs {
        let fields = [
            (0, Field::U8(span.vnpu)),
            (1, Field::U32(span.bytes)),
            (2, Field::U32(span.offset)),
        ];
        programs.push(table(fbb, &fields));
    }
    let programs = tables(fbb, &programs);
    let microcode = table(fbb, &[(0, programs), (1, words)]);
    let ocm = [
        (0, Field::U32(module.ocm.end - module.ocm.start)),
        (1, Field::U32(module.ocm.start)),
    ];
    let ocm = table(fbb, &ocm);
    let mut pointers = Vec::new();
    for (index, name) in pointer_names(module).iter().enumerate() {
        let name = text(fbb, name);
        pointers.push(table(fbb, &[(0, name), (1, Field::U32(index as u32))]));
    }
    let pointers = tables(fbb, &pointers);
    let fields = [
        (0, Field::Ref(microcode.value())),
        (1, Field::Ref(ocm.value())),
        (2, pointers),
    ];
    table(fbb, &fields)
}

/// Memory for data that cores share. A kernel for many cores must declare it.
/// The runtime gives the base of the sync registers that cores share, not an address.
pub const CORE_SHARED_MEMORY: &str = "_sys_global_sm_base";
pub const PARAMS: &str = "params";
pub const NEU_TENSOR: &str = "npu_0_dot_neu";

pub fn offset_name(argument: &Argument) -> String {
    format!("{}_offset", argument.name)
}

/// The table of the C2C programs.
fn link_table(fbb: &mut FlatBufferBuilder, module: &Module, link: &LinkCode) -> Table {
    let mut regions = Vec::new();
    for region in &module.shared {
        if region.name == CORE_SHARED_MEMORY {
            let name = text(fbb, &region.name);
            let fields = [
                (0, name),
                (1, Field::U64(region.bytes)),
                (2, Field::U8(region.kind)),
            ];
            regions.push(table(fbb, &fields));
        }
    }
    let regions = tables(fbb, &regions);
    let mut info = Vec::new();
    for unused in 0..2 {
        info.push((unused, tables(fbb, &[])));
    }
    info.push((3, regions));
    let info = table(fbb, &info);

    let words = Field::Ref(fbb.create_vector(&link.words).value());
    let mut programs = Vec::new();
    for &(channel, offset, bytes) in &link.programs {
        let fields = [
            (0, Field::U32(u32::from(channel))),
            (1, Field::U32(bytes)),
            (2, Field::U32(offset)),
        ];
        programs.push(table(fbb, &fields));
    }
    let programs = tables(fbb, &programs);
    let microcode = table(fbb, &[(0, programs), (1, words)]);
    let name = text(fbb, CORE_SHARED_MEMORY);
    let pair = Field::U32(u32::from(link.sync_base / 2));
    let pointer = table(fbb, &[(0, name), (1, pair)]);
    let pointers = tables(fbb, &[pointer]);
    let code = table(fbb, &[(0, Field::Ref(microcode.value())), (1, pointers)]);
    let code = tables(fbb, &[code]);
    table(fbb, &[(0, Field::Ref(info.value())), (1, code)])
}

fn is_fixed(module: &Module, name: &str) -> bool {
    module.fixed.iter().any(|f| f.name == name)
}

/// Number of buffers that the runtime gives to the kernel: the data of each argument, and its
/// offset if the module does not have it.
pub fn count_buffers(module: &Module) -> usize {
    let mut buffers = 0;
    for argument in module.inputs.iter().chain(&module.outputs) {
        buffers += 1 + usize::from(!is_fixed(module, &offset_name(argument)));
    }
    buffers
}

fn neu(module: &Module, cores: &[CoreCode], link: Option<&LinkCode>) -> Vec<u8> {
    const OFFSET_BYTES: u64 = 4;
    const TARGET_MAIX2027: u8 = 4;
    let fbb = &mut FlatBufferBuilder::new();
    let mut core_tables = Vec::new();
    for code in cores {
        core_tables.push(core_table(fbb, module, code));
    }
    let core_tables = tables(fbb, &core_tables);

    let mut constants = Vec::new();
    let mut params = Vec::new();
    if !module.constants.is_empty() {
        let contents = Field::Ref(fbb.create_vector(&module.constants).value());
        let name = text(fbb, PARAMS);
        constants.push(table(fbb, &[(0, contents), (1, name)]));
        params.push(tensor(fbb, PARAMS, module.constants.len() as u64));
    }
    for FixedData { name, bytes } in &module.fixed {
        let contents = Field::Ref(fbb.create_vector(bytes).value());
        let label = text(fbb, name);
        constants.push(table(fbb, &[(0, contents), (1, label)]));
        params.push(tensor(fbb, name, bytes.len() as u64));
    }
    let constants = tables(fbb, &constants);
    let params = tables(fbb, &params);
    let mut inputs = Vec::new();
    for argument in &module.inputs {
        inputs.push(tensor(fbb, &argument.name, argument.bytes()));
        let offset = offset_name(argument);
        if !is_fixed(module, &offset) {
            inputs.push(tensor(fbb, &offset, OFFSET_BYTES));
        }
    }
    let mut outputs = Vec::new();
    for argument in &module.outputs {
        let offset = offset_name(argument);
        if !is_fixed(module, &offset) {
            inputs.push(tensor(fbb, &offset, OFFSET_BYTES));
        }
        outputs.push(tensor(fbb, &argument.name, argument.bytes()));
    }
    let inputs = tables(fbb, &inputs);
    let outputs = tables(fbb, &outputs);
    let swaps = tables(fbb, &[]);
    let mut shared = Vec::new();
    for region in &module.shared {
        let name = text(fbb, &region.name);
        let fields = [
            (0, name),
            (2, Field::U64(region.bytes)),
            (3, Field::U8(region.kind)),
        ];
        shared.push(table(fbb, &fields));
    }
    let shared = tables(fbb, &shared);
    let memory = table(
        fbb,
        &[
            (0, inputs),
            (1, outputs),
            (2, swaps),
            (3, params),
            (4, shared),
        ],
    );

    let link = link.map(|link| link_table(fbb, module, link));
    let version = table(fbb, &[(0, Field::U8(1)), (1, Field::U8(1))]);
    let target = table(fbb, &[(0, Field::U8(TARGET_MAIX2027))]);
    let name = text(fbb, &module.name);
    let mut fields = vec![
        (0, Field::Ref(version.value())),
        (1, Field::Ref(target.value())),
        (3, Field::U8(1)),
        (4, name),
        (5, Field::Ref(memory.value())),
        (6, constants),
        (7, core_tables),
    ];
    fields.extend(link.map(|link| (8, Field::Ref(link.value()))));
    let root = table(fbb, &fields);
    fbb.finish_minimal(root);
    fbb.finished_data().to_vec()
}

/// Protobuf message in construction.
#[derive(Default)]
struct Message(Vec<u8>);

impl Message {
    fn varint(&mut self, mut value: u64) {
        while value >= 0x80 {
            self.0.push(value as u8 | 0x80);
            value >>= 7;
        }
        self.0.push(value as u8);
    }

    fn number(mut self, field: u64, value: u64) -> Self {
        self.varint(field << 3);
        self.varint(value);
        self
    }

    fn bytes(mut self, field: u64, value: &[u8]) -> Self {
        self.varint((field << 3) | 2);
        self.varint(value.len() as u64);
        self.0.extend_from_slice(value);
        self
    }

    fn text(self, field: u64, value: &str) -> Self {
        self.bytes(field, value.as_bytes())
    }

    fn message(self, field: u64, value: Message) -> Self {
        self.bytes(field, &value.0)
    }
}

/// ONNX `AttributeProto`.
fn text_attribute(name: &str, value: &str) -> Message {
    const TYPE_STRING: u64 = 3;
    Message::default()
        .text(1, name)
        .text(4, value)
        .number(20, TYPE_STRING)
}

/// ONNX `ValueInfoProto`.
fn value_info(argument: &Argument) -> Message {
    let mut shape = Message::default();
    for &size in &argument.shape {
        shape = shape.message(1, Message::default().number(1, u64::from(size)));
    }
    let tensor = Message::default()
        .number(1, argument.element.onnx())
        .message(2, shape);
    Message::default()
        .text(1, &argument.name)
        .message(2, Message::default().message(1, tensor))
}

fn node(module: &Module) -> Message {
    const TYPE_INT: u64 = 2;
    let mut node = Message::default();
    for input in &module.inputs {
        node = node.text(1, &input.name);
    }
    node = node.text(1, NEU_TENSOR);
    let mut outputs_info = Vec::new();
    for output in &module.outputs {
        node = node.text(2, &output.name);
        outputs_info.push(format!(
            "\"{}\": [\"{}\", {:?}]",
            output.name,
            output.element.name(),
            output.shape
        ));
    }
    let outputs_info = format!("{{{}}}", outputs_info.join(", "));
    node.text(3, "npu_0")
        .text(4, "neu mode")
        .message(5, text_attribute("neu_name", "npu_0"))
        .message(5, text_attribute("npu_graph_info", "null"))
        .message(5, text_attribute("outputs_info", &outputs_info))
        .message(
            5,
            Message::default()
                .text(1, "version")
                .number(3, 0)
                .number(20, TYPE_INT),
        )
}

/// Write the model file for a kernel.
pub fn axmodel(module: &Module, cores: &[CoreCode], link: Option<&LinkCode>) -> Vec<u8> {
    const IR_VERSION: u64 = 10;
    const OPSET: u64 = 18;
    const TENSOR_UINT8: u64 = 2;
    /// Format version of the container: a small protobuf message in base64.
    const EXTRA_DATA: &str = "EgEwIgAoCQ==";
    let neu = neu(module, cores, link);
    let tensor = Message::default()
        .number(1, neu.len() as u64)
        .number(2, TENSOR_UINT8)
        .text(8, NEU_TENSOR)
        .bytes(9, &neu);
    let mut graph = Message::default()
        .message(1, node(module))
        .text(2, "ax-model")
        .message(5, tensor);
    for input in &module.inputs {
        graph = graph.message(11, value_info(input));
    }
    for output in &module.outputs {
        graph = graph.message(12, value_info(output));
    }
    for argument in module.inputs.iter().chain(&module.outputs) {
        graph = graph.message(13, value_info(argument));
    }
    let extra = Message::default().text(1, "extra_data").text(2, EXTRA_DATA);
    Message::default()
        .number(1, IR_VERSION)
        .text(2, "open-npu")
        .message(7, graph)
        .message(8, Message::default().text(1, "").number(2, OPSET))
        .message(14, extra)
        .0
}
