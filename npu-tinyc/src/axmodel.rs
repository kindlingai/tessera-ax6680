//! Reader of the `.axmodel` container.
//!
//! Container layout:
//! 1. ONNX `ModelProto` protobuf:
//!    - field 7 (`GraphProto`) -> field 5 (`TensorProto` named `"npu_0_dot_neu"`) -> field 9 (`raw_data`).
//! 2. `raw_data` is a FlatBuffer whose root table field 7 is a vector of `NPUCoreInfo` tables.
//! 3. Field 0 of each core table refers to its microcode table:
//!    - field 0: the dispatcher programs, with their byte offsets (field 2).
//!    - field 1: `u64` words: LZ77 chunks, then the uncompressed dispatcher programs. Each
//!      program ends with `EXIT`.
//! 4. A dispatcher program loads its chunks through the instruction DMA. The DMA registers
//!    give the source offset, the OCM address, both lengths and both CRCs of a chunk.

use crate::isa::{Decoded, Inst};
use crate::lz;

/// Located `npu_0_dot_neu` FlatBuffer byte range inside an `.axmodel` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DotNeuSpan {
    pub offset: usize,
    pub len: usize,
}

/// Located microcode stream inside one `NPUCoreInfo` entry of the FlatBuffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreStreamSpan {
    pub core_index: usize,
    /// Offset of the microcode stream bytes relative to the `.axmodel` file start.
    pub file_offset: usize,
    /// Total stream byte length (`vec_u32 * 8`).
    pub stream_len: usize,
    /// Offsets of the dispatcher programs in the stream, in the order of the FlatBuffer table.
    pub programs: Vec<usize>,
}

pub(crate) fn read_varint(buf: &[u8], mut i: usize, end: usize) -> Result<(u64, usize), String> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while i < end {
        let b = buf[i];
        i += 1;
        val |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok((val, i));
        }
        shift += 7;
        if shift >= 64 {
            return Err("protobuf varint overflow".into());
        }
    }
    Err("truncated protobuf varint".into())
}

pub(crate) fn skip_pb_field(
    buf: &[u8],
    wt: u64,
    mut i: usize,
    end: usize,
) -> Result<usize, String> {
    match wt {
        0 => Ok(read_varint(buf, i, end)?.1),
        1 => {
            i += 8;
            if i > end {
                return Err("truncated protobuf fixed64".into());
            }
            Ok(i)
        }
        2 => {
            let (ln, next) = read_varint(buf, i, end)?;
            let next = next
                .checked_add(ln as usize)
                .ok_or("protobuf length overflow")?;
            if next > end {
                return Err("truncated protobuf bytes".into());
            }
            Ok(next)
        }
        5 => {
            i += 4;
            if i > end {
                return Err("truncated protobuf fixed32".into());
            }
            Ok(i)
        }
        _ => Err(format!("unsupported protobuf wire type: {wt}")),
    }
}

/// Find the `raw_data` FlatBuffer span of the `"npu_0_dot_neu"` initializer tensor.
pub fn find_dot_neu_span(axmodel: &[u8]) -> Result<DotNeuSpan, String> {
    let mut i = 0usize;
    let mut graph_range = None;
    while i < axmodel.len() {
        let (tag, next) = read_varint(axmodel, i, axmodel.len())?;
        let fn_num = tag >> 3;
        let wt = tag & 7;
        if fn_num == 7 && wt == 2 {
            let (ln, start) = read_varint(axmodel, next, axmodel.len())?;
            let end = start + ln as usize;
            if end > axmodel.len() {
                return Err("truncated GraphProto".into());
            }
            graph_range = Some((start, end));
            break;
        }
        i = skip_pb_field(axmodel, wt, next, axmodel.len())?;
    }
    let (mut g, g_end) = graph_range.ok_or("missing GraphProto (field 7) in .axmodel")?;
    while g < g_end {
        let (tag, next) = read_varint(axmodel, g, g_end)?;
        let fn_num = tag >> 3;
        let wt = tag & 7;
        if fn_num == 5 && wt == 2 {
            let (ln, t_start) = read_varint(axmodel, next, g_end)?;
            let t_end = t_start + ln as usize;
            if t_end > g_end {
                return Err("truncated TensorProto initializer".into());
            }
            let mut is_dot_neu = false;
            let mut raw_span = None;
            let mut t = t_start;
            while t < t_end {
                let (ttag, tnext) = read_varint(axmodel, t, t_end)?;
                let tfn = ttag >> 3;
                let twt = ttag & 7;
                if (tfn == 8 || tfn == 9) && twt == 2 {
                    let (tln, d_start) = read_varint(axmodel, tnext, t_end)?;
                    let d_end = d_start + tln as usize;
                    if d_end > t_end {
                        return Err("truncated TensorProto bytes".into());
                    }
                    if tfn == 8 && &axmodel[d_start..d_end] == b"npu_0_dot_neu" {
                        is_dot_neu = true;
                    } else if tfn == 9 {
                        raw_span = Some(DotNeuSpan {
                            offset: d_start,
                            len: d_end - d_start,
                        });
                    }
                    t = d_end;
                } else {
                    t = skip_pb_field(axmodel, twt, tnext, t_end)?;
                }
            }
            if is_dot_neu {
                return raw_span.ok_or_else(|| "npu_0_dot_neu missing raw_data (field 9)".into());
            }
            g = t_end;
        } else {
            g = skip_pb_field(axmodel, wt, next, g_end)?;
        }
    }
    Err("missing npu_0_dot_neu initializer in .axmodel".into())
}

fn fb_u16(fb: &[u8], off: usize) -> Result<u16, String> {
    let bytes = fb.get(off..off + 2).ok_or("FlatBuffer u16 out of bounds")?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

pub(crate) fn fb_u32(fb: &[u8], off: usize) -> Result<u32, String> {
    let bytes = fb.get(off..off + 4).ok_or("FlatBuffer u32 out of bounds")?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn fb_i32(fb: &[u8], off: usize) -> Result<i32, String> {
    let bytes = fb.get(off..off + 4).ok_or("FlatBuffer i32 out of bounds")?;
    Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Position of a table field, or `None` if the table does not store it.
pub(crate) fn fb_field(fb: &[u8], table: usize, index: usize) -> Result<Option<usize>, String> {
    let vtable = table as i64 - i64::from(fb_i32(fb, table)?);
    let vtable = usize::try_from(vtable).map_err(|_| "FlatBuffer vtable out of bounds")?;
    let slot = 4 + 2 * index;
    if slot >= fb_u16(fb, vtable)? as usize {
        return Ok(None);
    }
    let offset = fb_u16(fb, vtable + slot)? as usize;
    Ok((offset != 0).then_some(table + offset))
}

/// Position that a required offset field refers to.
pub(crate) fn fb_follow(fb: &[u8], table: usize, index: usize) -> Result<usize, String> {
    let field = fb_field(fb, table, index)?
        .ok_or_else(|| format!("FlatBuffer table at {table:#x} has no field {index}"))?;
    Ok(field + fb_u32(fb, field)? as usize)
}

/// Positions of the tables in a vector.
pub(crate) fn fb_tables(fb: &[u8], vector: usize) -> Result<Vec<usize>, String> {
    let mut tables = Vec::new();
    for i in 0..fb_u32(fb, vector)? as usize {
        let at = vector + 4 + 4 * i;
        tables.push(at + fb_u32(fb, at)? as usize);
    }
    Ok(tables)
}

/// Locate all `NPUCoreInfo` microcode streams inside an `.axmodel`.
pub fn find_core_streams(axmodel: &[u8]) -> Result<Vec<CoreStreamSpan>, String> {
    const ROOT_CORES: usize = 7;
    const CORE_MICROCODE: usize = 0;
    const MICROCODE_PROGRAMS: usize = 0;
    const MICROCODE_WORDS: usize = 1;
    const PROGRAM_OFFSET: usize = 2;
    let span = find_dot_neu_span(axmodel)?;
    let fb = &axmodel[span.offset..span.offset + span.len];
    let root = fb_u32(fb, 0)? as usize;
    let mut cores = Vec::new();
    for (core_index, core) in fb_tables(fb, fb_follow(fb, root, ROOT_CORES)?)?
        .iter()
        .enumerate()
    {
        let microcode = fb_follow(fb, *core, CORE_MICROCODE)?;
        let words = fb_follow(fb, microcode, MICROCODE_WORDS)?;
        let stream_len = fb_u32(fb, words)? as usize * 8;
        let start = words + 4;
        if start + stream_len > fb.len() {
            return Err(format!("core {core_index} microcode is out of bounds"));
        }
        let mut programs = Vec::new();
        for program in fb_tables(fb, fb_follow(fb, microcode, MICROCODE_PROGRAMS)?)? {
            let offset = match fb_field(fb, program, PROGRAM_OFFSET)? {
                Some(field) => fb_u32(fb, field)? as usize,
                None => 0,
            };
            programs.push(offset);
        }
        if programs.is_empty() {
            return Err(format!("core {core_index} has no dispatcher program"));
        }
        cores.push(CoreStreamSpan {
            core_index,
            file_offset: span.offset + start,
            stream_len,
            programs,
        });
    }
    Ok(cores)
}

/// Root field of the C2C programs. A kernel for one chip does not have it.
pub(crate) const LINK_FIELD: usize = 8;

/// A kernel has programs that send data to other chips.
pub fn has_link_programs(axmodel: &[u8]) -> Result<bool, String> {
    let span = find_dot_neu_span(axmodel)?;
    let fb = &axmodel[span.offset..span.offset + span.len];
    let root = fb_u32(fb, 0)? as usize;
    Ok(fb_field(fb, root, LINK_FIELD)?.is_some())
}

/// Number of input and output buffers that the runtime gives to a kernel. Each argument has one
/// for its data and one for its offset.
pub fn count_buffers(axmodel: &[u8]) -> Result<usize, String> {
    const ROOT_MEMORY: usize = 5;
    const MEMORY_INPUTS: usize = 0;
    const MEMORY_OUTPUTS: usize = 1;
    let span = find_dot_neu_span(axmodel)?;
    let fb = &axmodel[span.offset..span.offset + span.len];
    let root = fb_u32(fb, 0)? as usize;
    let memory = fb_follow(fb, root, ROOT_MEMORY)?;
    let mut buffers = 0;
    for field in [MEMORY_INPUTS, MEMORY_OUTPUTS] {
        buffers += fb_tables(fb, fb_follow(fb, memory, field)?)?.len();
    }
    Ok(buffers)
}

/// Instruction DMA registers of the dispatcher (`eu == 0`).
pub(crate) mod idma {
    pub const START: u8 = 0x0;
    pub const LZ_ENABLE: u8 = 0x1;
    pub const SRC: u8 = 0x6;
    pub const DST: u8 = 0x8;
    pub const COMPRESSED_LEN_M1: u8 = 0x9;
    pub const RAW_LEN_M1: u8 = 0xa;
    pub const COMPRESSED_CRC: u8 = 0xb;
    pub const RAW_CRC: u8 = 0xc;
}

/// One microcode chunk that a dispatcher program copies to OCM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// Index of the instruction that starts the copy.
    pub start_inst: usize,
    /// Offset of the compressed bytes relative to the core stream.
    pub src: usize,
    pub compressed_len: usize,
    /// OCM byte address.
    pub dst: usize,
    pub raw: Vec<u8>,
    /// The compressed bytes have no matches, but `lz::compress` finds some.
    pub stored: bool,
    /// Both stored CRCs agree with the data.
    pub crc_ok: bool,
    /// Instruction indexes of the length and CRC writes.
    len_inst: usize,
    compressed_crc_inst: usize,
    raw_crc_inst: usize,
}

/// One dispatcher program. A core runs one program on each of its virtual NPUs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    /// Offset of the first instruction relative to the `.axmodel` file start.
    pub file_offset: usize,
    pub insts: Vec<Decoded>,
    pub chunks: Vec<Chunk>,
}

/// CRC-32/MPEG-2, as the instruction DMA registers store it.
pub fn crc32_mpeg2(data: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &b in data {
        crc ^= u32::from(b) << 24;
        for _ in 0..8 {
            let carry = crc >> 31;
            crc = (crc << 1) ^ (carry * 0x04c1_1db7);
        }
    }
    crc
}

/// CRC of a compressed chunk. It covers the zero bytes up to the next 8-byte boundary.
pub(crate) fn compressed_crc(data: &[u8]) -> u32 {
    let mut padded = data.to_vec();
    padded.resize(data.len().next_multiple_of(8), 0);
    crc32_mpeg2(&padded)
}

pub(crate) fn load_chunks(stream: &[u8], insts: &[Decoded]) -> Result<Vec<Chunk>, String> {
    let mut regs = [None::<(usize, u32)>; 256];
    let mut chunks = Vec::new();
    let mut history = Vec::new();
    for (at, inst) in insts.iter().enumerate() {
        let Decoded::Ldi { eu: 0, addr, value } = *inst else {
            continue;
        };
        regs[addr as usize] = Some((at, value));
        if addr != idma::START {
            continue;
        }
        let reg = |addr: u8| {
            regs[addr as usize].ok_or_else(|| {
                format!("instruction {at} starts a chunk copy but register {addr:#x} is not set")
            })
        };
        if reg(idma::LZ_ENABLE)?.1 != 1 {
            return Err(format!(
                "instruction {at} copies a chunk that is not compressed"
            ));
        }
        let src = reg(idma::SRC)?.1 as usize;
        let (len_inst, len_m1) = reg(idma::COMPRESSED_LEN_M1)?;
        let compressed_len = len_m1 as usize + 1;
        let compressed = stream
            .get(src..src + compressed_len)
            .ok_or_else(|| format!("chunk at {src:#x} is out of the core stream"))?;
        let raw = lz::decompress(compressed, &history)?;
        let raw_len = reg(idma::RAW_LEN_M1)?.1 as usize + 1;
        if raw.len() != raw_len {
            return Err(format!(
                "chunk at {src:#x} has {} bytes, but its register gives {raw_len}",
                raw.len()
            ));
        }
        let (compressed_crc_inst, stored_compressed) = reg(idma::COMPRESSED_CRC)?;
        let (raw_crc_inst, stored_raw) = reg(idma::RAW_CRC)?;
        let stored = compressed == lz::store(&raw) && compressed != lz::compress(&raw, &history);
        extend_history(&mut history, &raw);
        chunks.push(Chunk {
            start_inst: at,
            src,
            compressed_len,
            dst: reg(idma::DST)?.1 as usize,
            stored,
            crc_ok: compressed_crc(compressed) == stored_compressed
                && crc32_mpeg2(&raw) == stored_raw,
            raw,
            len_inst,
            compressed_crc_inst,
            raw_crc_inst,
        });
    }
    Ok(chunks)
}

pub(crate) fn extend_history(history: &mut Vec<u8>, raw: &[u8]) {
    history.extend_from_slice(raw);
    let excess = history.len().saturating_sub(lz::WINDOW);
    history.drain(..excess);
}

/// Decode the dispatcher programs of one core and the chunks that they load. They have the order
/// of `CoreImage::programs`.
pub fn core_programs(axmodel: &[u8], core: &CoreStreamSpan) -> Result<Vec<Program>, String> {
    let stream = &axmodel[core.file_offset..core.file_offset + core.stream_len];
    let mut programs = Vec::new();
    for &start in &core.programs {
        let code = stream.get(start..).ok_or("a program is out of bounds")?;
        let mut insts = Vec::new();
        for word in code.chunks_exact(8) {
            insts.push(Inst(u64::from_le_bytes(word.try_into().expect("8 bytes"))).decode()?);
            if insts.last() == Some(&Decoded::Exit) {
                break;
            }
        }
        if insts.last() != Some(&Decoded::Exit) {
            return Err(format!(
                "core {} has a program without EXIT",
                core.core_index
            ));
        }
        programs.push(Program {
            file_offset: core.file_offset + start,
            chunks: load_chunks(stream, &insts)?,
            insts,
        });
    }
    Ok(programs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_matches_the_published_check_value() {
        assert_eq!(crc32_mpeg2(b"123456789"), 0x0376_e6e7);
    }
}
