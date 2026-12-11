//! Column values read by range: the bytes a read needs are fetched from the
//! column's file slice when it is made, instead of the whole column when it
//! is opened.
//!
//! For files on a remote store ([`common::file_slice::FileHandle::reads_by_range`]),
//! where opening a column read all of it: ranking a page of hits from a few
//! values of a timestamp column fetched the whole column of every segment.
//! The codecs are the eager ones; each read fetches the packed bytes of the
//! rows it covers (from a row that starts on a byte, a multiple of 8) and
//! decodes them with the same unpacker. A failed fetch panics: column reads
//! cannot return an error.

use std::io;
use std::ops::{Range, RangeInclusive};
use std::sync::Arc;

use common::file_slice::FileSlice;
use common::{BinarySerializable, HasLen, OwnedBytes};
use tantivy_bitpacker::BitUnpacker;

use super::blockwise_linear::{BLOCK_SIZE, Block, compute_num_blocks};
use super::linear::LinearParams;
use super::{CodecType, ColumnStats};
use crate::column_values::monotonic_map_column;
use crate::column_values::monotonic_mapping::{
    StrictlyMonotonicMappingInverter, StrictlyMonotonicMappingToInternal,
};
use crate::{ColumnValues, MonotonicallyMappableToU64, RowId};

/// Rows decoded at once by scans (`get_row_ids_for_value_range`, `iter`).
const SCAN_ROWS: u32 = 4096;

/// Enough for any codec header (four VInts, a line, a bit width).
const HEADER_PREFIX: usize = 128;

fn read(data: &FileSlice, range: Range<usize>) -> OwnedBytes {
    data.read_bytes_slice(range)
        .unwrap_or_else(|e| panic!("reading column values by range: {e}"))
}

/// The raw packed values of rows `start..start + out.len()` of `data`.
fn unpack(data: &FileSlice, unpacker: BitUnpacker, start: u32, out: &mut [u64]) {
    let num_bits = unpacker.bit_width() as u64;
    if num_bits == 0 || out.is_empty() {
        out.fill(0);
        return;
    }
    let base = start & !7;
    let from = (u64::from(base) * num_bits / 8) as usize;
    let end_row = u64::from(start) + out.len() as u64;
    // The unpacker reads whole words past the last value where it can.
    let to = ((end_row * num_bits).div_ceil(8) as usize + 16).min(data.len());
    let bytes = read(data, from..to);
    if out.len() == 1 {
        out[0] = unpacker.get(start - base, &bytes);
    } else {
        unpacker.get_range(start - base, &bytes, out);
    }
}

enum Codec {
    Bitpacked(BitUnpacker),
    Linear(LinearParams),
    Blockwise(Arc<[Block]>),
}

/// A column's values, read by range.
pub(crate) struct LazyColumnValues {
    data: FileSlice,
    stats: ColumnStats,
    codec: Codec,
}

impl LazyColumnValues {
    /// Rows `start..start + out.len()`, decoded.
    fn decode(&self, start: u32, out: &mut [u64]) {
        match &self.codec {
            Codec::Bitpacked(unpacker) => {
                unpack(&self.data, *unpacker, start, out);
                let (min, gcd) = (self.stats.min_value, self.stats.gcd.get());
                if !(gcd == 1 && min == 0) {
                    for v in out.iter_mut() {
                        *v = min + gcd * *v;
                    }
                }
            }
            Codec::Linear(params) => {
                unpack(&self.data, params.bit_unpacker, start, out);
                for (i, v) in out.iter_mut().enumerate() {
                    *v = params.line.eval(start + i as u32).wrapping_add(*v);
                }
            }
            Codec::Blockwise(blocks) => {
                let (min, gcd) = (self.stats.min_value, self.stats.gcd.get());
                let mut done = 0usize;
                while done < out.len() {
                    let row = start + done as u32;
                    let block = &blocks[(row / BLOCK_SIZE) as usize];
                    let within = row % BLOCK_SIZE;
                    let n = ((BLOCK_SIZE - within) as usize).min(out.len() - done);
                    let block_len =
                        block.bit_unpacker.bit_width() as usize * BLOCK_SIZE as usize / 8;
                    let block_end = (block.data_start_offset + block_len).min(self.data.len());
                    let block_data = self.data.slice(block.data_start_offset..block_end);
                    let part = &mut out[done..done + n];
                    unpack(&block_data, block.bit_unpacker, within, part);
                    for (i, v) in part.iter_mut().enumerate() {
                        let interpolated = block.line.eval(within + i as u32);
                        *v = min + gcd.wrapping_mul(interpolated.wrapping_add(*v));
                    }
                    done += n;
                }
            }
        }
    }

    /// Opens the values in `slice` (as the eager loader reads them from its
    /// bytes): the codec byte and header are read now, the packed values
    /// when asked for.
    pub(crate) fn open(slice: FileSlice) -> io::Result<Self> {
        let prefix = slice.read_bytes_slice(0..HEADER_PREFIX.min(slice.len()))?;
        let mut header: &[u8] = prefix.as_slice();
        let codec_type = header
            .first()
            .copied()
            .and_then(CodecType::try_from_code)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "Failed to read codec type")
            })?;
        header = &header[1..];
        let stats = ColumnStats::deserialize(&mut header)?;
        let (codec, data) = match codec_type {
            CodecType::Bitpacked => {
                let unpacker = BitUnpacker::new(super::bitpacked::num_bits(&stats));
                let at = prefix.len() - header.len();
                (Codec::Bitpacked(unpacker), slice.slice_from(at))
            }
            CodecType::Linear => {
                let params = LinearParams::deserialize(&mut header)?;
                let at = prefix.len() - header.len();
                (Codec::Linear(params), slice.slice_from(at))
            }
            CodecType::BlockwiseLinear => {
                let at = prefix.len() - header.len();
                let len = slice.len();
                let footer_len =
                    u32::deserialize(&mut slice.read_bytes_slice(len - 4..len)?.as_slice())?
                        as usize;
                let footer_start = len - 4 - footer_len;
                let footer = slice.read_bytes_slice(footer_start..len - 4)?;
                let mut footer: &[u8] = footer.as_slice();
                let mut blocks = Vec::with_capacity(compute_num_blocks(stats.num_rows) as usize);
                let mut start_offset = 0;
                for _ in 0..compute_num_blocks(stats.num_rows) {
                    let mut block = Block::deserialize(&mut footer)?;
                    block.data_start_offset = start_offset;
                    start_offset +=
                        block.bit_unpacker.bit_width() as usize * BLOCK_SIZE as usize / 8;
                    blocks.push(block);
                }
                (
                    Codec::Blockwise(blocks.into()),
                    slice.slice(at..footer_start),
                )
            }
        };
        Ok(LazyColumnValues { data, stats, codec })
    }
}

impl ColumnValues for LazyColumnValues {
    fn get_val(&self, idx: u32) -> u64 {
        let mut out = [0u64];
        self.decode(idx, &mut out);
        out[0]
    }

    fn get_range(&self, start: u64, output: &mut [u64]) {
        self.decode(start as u32, output);
    }

    fn get_row_ids_for_value_range(
        &self,
        value_range: RangeInclusive<u64>,
        row_id_range: Range<RowId>,
        row_id_hits: &mut Vec<RowId>,
    ) {
        let end = row_id_range.end.min(self.num_vals());
        let mut buf = vec![0u64; SCAN_ROWS as usize];
        let mut row = row_id_range.start;
        while row < end {
            let n = (end - row).min(SCAN_ROWS);
            let vals = &mut buf[..n as usize];
            self.decode(row, vals);
            for (i, v) in vals.iter().enumerate() {
                if value_range.contains(v) {
                    row_id_hits.push(row + i as u32);
                }
            }
            row += n;
        }
    }

    fn min_value(&self) -> u64 {
        self.stats.min_value
    }

    fn max_value(&self) -> u64 {
        self.stats.max_value
    }

    fn num_vals(&self) -> u32 {
        self.stats.num_rows
    }

    fn iter<'a>(&'a self) -> Box<dyn Iterator<Item = u64> + 'a> {
        let num_vals = self.num_vals();
        Box::new(
            (0..num_vals)
                .step_by(SCAN_ROWS as usize)
                .flat_map(move |start| {
                    let mut vals = vec![0u64; (num_vals - start).min(SCAN_ROWS) as usize];
                    self.decode(start, &mut vals);
                    vals.into_iter()
                }),
        )
    }
}

/// Column values of type `T` read by range from `slice`.
pub fn load_u64_based_column_values_by_range<T: MonotonicallyMappableToU64>(
    slice: FileSlice,
) -> io::Result<Arc<dyn ColumnValues<T>>> {
    Ok(monotonic_map_column(
        LazyColumnValues::open(slice)?,
        StrictlyMonotonicMappingInverter::from(StrictlyMonotonicMappingToInternal::<T>::new()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column_values::u64_based::serialize_u64_based_column_values;

    fn datasets() -> Vec<Vec<u64>> {
        let mut sets = vec![
            vec![7],
            (0..10_000).collect(),
            (0..10_000).rev().map(|x| x * 1000 + 13).collect(),
            (0..9_999).map(|x| (x * 7919) % 1_000_003).collect(),
            (0..5_000)
                .map(|x| if x % 2 == 0 { u64::MAX / 3 + x } else { x })
                .collect(),
            vec![42; 3000],
            (0..2_000)
                .map(|x| 1_758_585_600_000 + x / 3 * 1000)
                .collect(),
        ];
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        sets.push(
            (0..7_777)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state >> (state % 50)
                })
                .collect(),
        );
        sets
    }

    /// Every codec, read by range, gives what the eager reader gives: single
    /// values, ranges, scans and value-range searches.
    #[test]
    fn read_by_range_matches_the_eager_reader() {
        for vals in datasets() {
            for codec in super::super::ALL_U64_CODEC_TYPES {
                let mut buf = Vec::new();
                if serialize_u64_based_column_values::<u64>(&&vals[..], &[codec], &mut buf).is_err()
                {
                    continue; // not applicable to this data
                }
                let eager =
                    super::super::load_u64_based_column_values::<u64>(OwnedBytes::new(buf.clone()))
                        .unwrap();
                let lazy =
                    load_u64_based_column_values_by_range::<u64>(FileSlice::from(buf)).unwrap();
                let n = vals.len() as u32;
                assert_eq!(
                    (lazy.min_value(), lazy.max_value(), lazy.num_vals()),
                    (eager.min_value(), eager.max_value(), n)
                );
                for i in 0..n {
                    assert_eq!(lazy.get_val(i), vals[i as usize], "{codec:?} row {i}");
                }
                for (start, len) in [
                    (0, n),
                    (3.min(n), n.saturating_sub(3).min(700)),
                    (n / 2, n - n / 2),
                    (n.saturating_sub(1), 1.min(n)),
                ] {
                    let mut a = vec![0; len as usize];
                    let mut b = vec![0; len as usize];
                    lazy.get_range(start as u64, &mut a);
                    eager.get_range(start as u64, &mut b);
                    assert_eq!(a, b, "{codec:?} range {start}+{len}");
                }
                assert_eq!(lazy.iter().collect::<Vec<_>>(), vals, "{codec:?} iter");
                let mut sorted = vals.clone();
                sorted.sort();
                let (lo, hi) = (sorted[sorted.len() / 4], sorted[sorted.len() * 3 / 4]);
                for rows in [0..n, n / 3..n, 1.min(n)..n / 2] {
                    let (mut a, mut b) = (Vec::new(), Vec::new());
                    lazy.get_row_ids_for_value_range(lo..=hi, rows.clone(), &mut a);
                    eager.get_row_ids_for_value_range(lo..=hi, rows.clone(), &mut b);
                    assert_eq!(a, b, "{codec:?} rows {rows:?}");
                }
            }
        }
    }
}
