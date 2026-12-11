//! Decoded blocks kept between lookups.
//!
//! A lookup reads its key's block, decompresses it and decodes every key and
//! value up to its own. With a budget set ([`set_block_cache_bytes`]), the
//! decoded block is kept (keys in full, values) and later lookups in it
//! binary-search its keys instead. A block is kept on its third use: one read
//! once or twice is cheaper decoded only up to its key. One budget for every
//! dictionary of the process; the least recently used blocks go first. Off
//! (0) by default.

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// A block's keys, each in full, and its values, in order.
pub(crate) struct DecodedBlock<V> {
    keys: Vec<u8>,
    /// End of each key in `keys`.
    ends: Vec<u32>,
    values: Vec<V>,
}

impl<V> DecodedBlock<V> {
    pub(crate) fn new() -> Self {
        DecodedBlock {
            keys: Vec::new(),
            ends: Vec::new(),
            values: Vec::new(),
        }
    }

    pub(crate) fn push(&mut self, key: &[u8], value: V) {
        self.keys.extend_from_slice(key);
        self.ends.push(self.keys.len() as u32);
        self.values.push(value);
    }

    pub(crate) fn finish(mut self) -> Self {
        self.keys.shrink_to_fit();
        self.ends.shrink_to_fit();
        self.values.shrink_to_fit();
        self
    }

    pub(crate) fn key(&self, i: usize) -> &[u8] {
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.keys[start..self.ends[i] as usize]
    }

    /// The position of `key` in the block, or where it would be.
    pub(crate) fn find(&self, key: &[u8]) -> Result<usize, usize> {
        let (mut lo, mut hi) = (0, self.values.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.key(mid).cmp(key) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Ok(mid),
            }
        }
        Err(lo)
    }

    pub(crate) fn value(&self, i: usize) -> &V {
        &self.values[i]
    }

    pub(crate) fn len(&self) -> usize {
        self.values.len()
    }

    fn bytes(&self) -> usize {
        // Heap values (`Vec<u32>`) are counted by their handle only.
        64 + self.keys.capacity()
            + 4 * self.ends.capacity()
            + std::mem::size_of::<V>() * self.values.capacity()
    }
}

static BUDGET: AtomicUsize = AtomicUsize::new(0);
static USED: AtomicUsize = AtomicUsize::new(0);
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Sets the memory decoded blocks may use, across every dictionary (0 keeps
/// none and drops what is kept).
pub fn set_block_cache_bytes(bytes: usize) {
    BUDGET.store(bytes, Ordering::Relaxed);
    if bytes == 0 {
        for shard in shards() {
            let mut shard = shard.lock().unwrap();
            USED.fetch_sub(shard.bytes, Ordering::Relaxed);
            shard.bytes = 0;
            shard.map.clear();
            shard.used.clear();
        }
    }
}

/// Memory decoded blocks use now.
pub fn block_cache_used_bytes() -> usize {
    USED.load(Ordering::Relaxed)
}

pub(crate) fn enabled() -> bool {
    BUDGET.load(Ordering::Relaxed) > 0
}

/// An identity for a dictionary opened, distinguishing its blocks from other
/// dictionaries' (a dropped dictionary's age out).
pub(crate) fn next_dictionary_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

const SHARDS: usize = 16;

type Entry = (Arc<dyn Any + Send + Sync>, usize, u64);

#[derive(Default)]
struct Shard {
    map: HashMap<(u64, usize), Entry>,
    bytes: usize,
    tick: u64,
    /// Blocks looked up and not kept, with their uses ([`used_before`]).
    used: HashMap<(u64, usize), u8>,
}

/// Blocks a shard remembers uses of; past it, it forgets them all.
const USED_PER_SHARD: usize = 1 << 16;

/// Uses before a block is kept. A query reads its terms' blocks about twice
/// (statistics, then postings), so a block is kept once a later query reads
/// it: the reads of one query do not pay for decoding whole blocks.
const USES_BEFORE_KEPT: u8 = 2;

/// Whether the block starting at byte `block` of `dictionary` was looked up
/// [`USES_BEFORE_KEPT`] times before (and not kept); counts this use
/// otherwise.
pub(crate) fn used_before(dictionary: u64, block: usize) -> bool {
    let mut shard = shard_of(dictionary, block).lock().unwrap();
    if shard.used.get(&(dictionary, block)) == Some(&USES_BEFORE_KEPT) {
        shard.used.remove(&(dictionary, block));
        return true;
    }
    if shard.used.len() >= USED_PER_SHARD {
        shard.used.clear();
    }
    *shard.used.entry((dictionary, block)).or_insert(0) += 1;
    false
}

fn shards() -> &'static [Mutex<Shard>; SHARDS] {
    static SHARDS_: OnceLock<[Mutex<Shard>; SHARDS]> = OnceLock::new();
    SHARDS_.get_or_init(|| std::array::from_fn(|_| Mutex::new(Shard::default())))
}

fn shard_of(dictionary: u64, block: usize) -> &'static Mutex<Shard> {
    let h = dictionary
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(block as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    &shards()[(h >> 60) as usize % SHARDS]
}

/// The decoded block starting at byte `block` of `dictionary`, if kept.
pub(crate) fn get<V: Send + Sync + 'static>(
    dictionary: u64,
    block: usize,
) -> Option<Arc<DecodedBlock<V>>> {
    let mut shard = shard_of(dictionary, block).lock().unwrap();
    shard.tick += 1;
    let tick = shard.tick;
    let (block, _, used) = shard.map.get_mut(&(dictionary, block))?;
    *used = tick;
    block.clone().downcast::<DecodedBlock<V>>().ok()
}

/// Keeps a decoded block, making room by dropping the least recently used
/// half of its shard when the shard is over its share of the budget.
pub(crate) fn insert<V: Send + Sync + 'static>(
    dictionary: u64,
    block: usize,
    decoded: Arc<DecodedBlock<V>>,
) {
    let budget = BUDGET.load(Ordering::Relaxed);
    let bytes = decoded.bytes();
    let share = budget / SHARDS;
    if bytes > share {
        return;
    }
    let mut shard = shard_of(dictionary, block).lock().unwrap();
    if shard.bytes + bytes > share {
        let mut uses: Vec<u64> = shard.map.values().map(|(_, _, used)| *used).collect();
        let median = if uses.is_empty() {
            0
        } else {
            let mid = uses.len() / 2;
            *uses.select_nth_unstable(mid).1
        };
        let mut freed = 0;
        shard.map.retain(|_, (_, size, used)| {
            let keep = *used > median;
            if !keep {
                freed += *size;
            }
            keep
        });
        shard.bytes -= freed;
        USED.fetch_sub(freed, Ordering::Relaxed);
    }
    shard.tick += 1;
    let tick = shard.tick;
    if let Some((_, old, _)) = shard
        .map
        .insert((dictionary, block), (decoded, bytes, tick))
    {
        shard.bytes -= old;
        USED.fetch_sub(old, Ordering::Relaxed);
    }
    shard.bytes += bytes;
    USED.fetch_add(bytes, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use common::OwnedBytes;

    use super::*;
    use crate::{Dictionary, MonotonicU64SSTable, TermOrdHit};

    /// Every lookup answers the same with blocks decoded from the cache as
    /// read from the file, keys present and absent (between two keys, before
    /// the first, after the last), with room for every block and with room
    /// for a few only (blocks dropped and decoded again).
    #[test]
    fn cached_lookups_answer_as_uncached() {
        let keys: Vec<String> = (0..20_000u64).map(|i| format!("k{:07}", i * 3)).collect();
        let mut builder = Dictionary::<MonotonicU64SSTable>::builder(Vec::new()).unwrap();
        for (i, k) in keys.iter().enumerate() {
            builder.insert(k.as_bytes(), &(i as u64 * 7)).unwrap();
        }
        let dict =
            Dictionary::<MonotonicU64SSTable>::from_bytes(OwnedBytes::new(builder.finish().unwrap()))
                .unwrap();
        assert!(dict.sstable_index.get_block(10).is_some(), "many blocks");
        let probes: Vec<String> = (0..60_010u64).step_by(7).map(|i| format!("k{i:07}")).chain(
            ["", "a", "k", "z", "k9999999"].map(String::from),
        )
        .collect();
        type Answer = (Option<u64>, Option<u64>, TermOrdHit);
        let answers = |dict: &Dictionary<MonotonicU64SSTable>| -> (Vec<Answer>, Vec<(bool, Vec<u8>, Option<u64>)>) {
            let by_key = probes
                .iter()
                .map(|p| (dict.get(p).unwrap(), dict.term_ord(p).unwrap(), dict.term_ord_or_next(p).unwrap()))
                .collect();
            let by_ord = (0..keys.len() as u64 + 3)
                .step_by(5)
                .map(|o| {
                    let mut bytes = b"stale".to_vec();
                    let found = dict.ord_to_term(o, &mut bytes).unwrap();
                    (found, if found { bytes } else { Vec::new() }, dict.term_info_from_ord(o).unwrap())
                })
                .collect();
            (by_key, by_ord)
        };
        set_block_cache_bytes(0);
        let uncached = answers(&dict);
        // A block is kept on its third use, not before.
        set_block_cache_bytes(64 << 20);
        assert_eq!(dict.get("k0000300").unwrap(), Some(700));
        assert_eq!(dict.get("k0000303").unwrap(), Some(707));
        assert_eq!(block_cache_used_bytes(), 0, "kept before its third use");
        assert_eq!(dict.get("k0000306").unwrap(), Some(714));
        assert!(block_cache_used_bytes() > 0, "not kept on its third use");
        set_block_cache_bytes(0);
        assert!(uncached.0.iter().filter(|a| a.0.is_some()).count() > 1000);
        for budget in [64 << 20, 64 << 10] {
            set_block_cache_bytes(budget);
            assert_eq!(answers(&dict), uncached, "budget {budget}");
            assert!(block_cache_used_bytes() > 0);
            assert_eq!(answers(&dict), uncached, "budget {budget}, from the cache");
        }
        set_block_cache_bytes(0);
        assert_eq!(block_cache_used_bytes(), 0);
    }
}

