//! Vendored lightweight LZ77 predictor for joint filter ranking.
//!
//! Predicts deflate-compressed sizes without producing valid deflate output.
//! Vendors the minimum matchfinder code from zenflate (HC matchfinder + frequency
//! counting + Huffman code length estimation) to decouple joint from the zenflate crate.
//!
//! The predictor's purpose is **relative ranking** of PNG filter choices, not
//! exact size prediction. Huffman code lengths (capped at 15 bits per deflate spec)
//! closely model actual deflate output for this use case.

extern crate alloc;
use alloc::boxed::Box;

// ── Vendored fast_bytes (safe paths only) ──────────────────────────────────

#[inline(always)]
fn load_u32_le(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(data[off..off + 4].try_into().unwrap())
}

#[inline(always)]
fn load_u64_le(data: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(data[off..off + 8].try_into().unwrap())
}

#[inline(always)]
fn get_byte(data: &[u8], idx: usize) -> u8 {
    data[idx]
}

// ── Vendored matchfinder constants ─────────────────────────────────────────

const MATCHFINDER_WINDOW_ORDER: u32 = 15;
const MATCHFINDER_WINDOW_SIZE: u32 = 1 << MATCHFINDER_WINDOW_ORDER;
const MATCHFINDER_INITVAL: i16 = i16::MIN;

// ── Vendored matchfinder common functions ──────────────────────────────────

#[inline(always)]
fn lz_hash(seq: u32, num_bits: u32) -> u32 {
    seq.wrapping_mul(0x1E35A7BD) >> (32 - num_bits)
}

#[inline(always)]
fn lz_extend(strptr: &[u8], matchptr: &[u8], start_len: u32, max_len: u32) -> u32 {
    let mut len = start_len;
    let max = max_len as usize;

    while (len as usize) + 8 <= max {
        let off = len as usize;
        let sw = load_u64_le(strptr, off);
        let mw = load_u64_le(matchptr, off);
        let xor = sw ^ mw;
        if xor != 0 {
            len += xor.trailing_zeros() >> 3;
            return len.min(max_len);
        }
        len += 8;
    }

    while (len as usize) < max && get_byte(strptr, len as usize) == get_byte(matchptr, len as usize)
    {
        len += 1;
    }
    len
}

#[inline]
#[allow(dead_code)]
fn matchfinder_init(data: &mut [i16]) {
    data.fill(MATCHFINDER_INITVAL);
}

#[inline]
fn matchfinder_rebase(data: &mut [i16]) {
    for entry in data.iter_mut() {
        *entry = entry.saturating_add(i16::MIN);
    }
}

// ── Vendored HC matchfinder ────────────────────────────────────────────────

const HC_MATCHFINDER_HASH3_ORDER: u32 = 15;
const HC_MATCHFINDER_HASH4_ORDER: u32 = 16;
const HC_HASH3_SIZE: usize = 1 << HC_MATCHFINDER_HASH3_ORDER;
const HC_HASH4_SIZE: usize = 1 << HC_MATCHFINDER_HASH4_ORDER;
const WINDOW_MASK: usize = MATCHFINDER_WINDOW_SIZE as usize - 1;

#[derive(Clone)]
struct HcMatchfinder {
    hash3_tab: [i16; HC_HASH3_SIZE],
    hash4_tab: [i16; HC_HASH4_SIZE],
    next_tab: [i16; MATCHFINDER_WINDOW_SIZE as usize],
}

impl HcMatchfinder {
    fn new() -> Self {
        Self {
            hash3_tab: [MATCHFINDER_INITVAL; HC_HASH3_SIZE],
            hash4_tab: [MATCHFINDER_INITVAL; HC_HASH4_SIZE],
            next_tab: [MATCHFINDER_INITVAL; MATCHFINDER_WINDOW_SIZE as usize],
        }
    }

    fn slide_window(&mut self) {
        matchfinder_rebase(&mut self.hash3_tab);
        matchfinder_rebase(&mut self.hash4_tab);
        matchfinder_rebase(&mut self.next_tab);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn longest_match(
        &mut self,
        input: &[u8],
        in_base_offset: &mut usize,
        in_next: usize,
        best_len: u32,
        max_len: u32,
        nice_len: u32,
        max_search_depth: u32,
        next_hashes: &mut [u32; 2],
    ) -> (u32, u32) {
        let mut best_len = best_len;
        let mut best_offset = 0u32;
        let mut depth_remaining = max_search_depth;

        let mut cur_pos = (in_next - *in_base_offset) as u32;

        if cur_pos >= MATCHFINDER_WINDOW_SIZE {
            self.slide_window();
            *in_base_offset += MATCHFINDER_WINDOW_SIZE as usize;
            cur_pos -= MATCHFINDER_WINDOW_SIZE;
        }

        let in_base = *in_base_offset;
        let cutoff = cur_pos as i32 - MATCHFINDER_WINDOW_SIZE as i32;

        let hash3 = next_hashes[0] as usize;
        let hash4 = next_hashes[1] as usize;

        let cur_node3 = self.hash3_tab[hash3] as i32;
        let mut cur_node4 = self.hash4_tab[hash4] as i32;

        self.hash3_tab[hash3] = cur_pos as i16;
        self.hash4_tab[hash4] = cur_pos as i16;
        self.next_tab[cur_pos as usize] = cur_node4 as i16;

        if in_next + 5 <= input.len() {
            let next_seq = load_u32_le(input, in_next + 1);
            next_hashes[0] = lz_hash(next_seq & 0xFFFFFF, HC_MATCHFINDER_HASH3_ORDER);
            next_hashes[1] = lz_hash(next_seq, HC_MATCHFINDER_HASH4_ORDER);
        }

        if max_len < 5 {
            return (best_len, best_offset);
        }

        // good_match threshold — hardcoded for our greedy use case
        let good_match = 16u32;

        if best_len < 4 {
            if cur_node3 <= cutoff {
                return (best_len, best_offset);
            }

            let seq4 = load_u32_le(input, in_next);

            if best_len < 3 {
                let match_pos = (in_base as isize + cur_node3 as isize) as usize;
                let match_seq = load_u32_le(input, match_pos);
                if (match_seq & 0xFFFFFF) == (seq4 & 0xFFFFFF) {
                    best_len = 3;
                    best_offset = (in_next - match_pos) as u32;
                }
            }

            if cur_node4 <= cutoff {
                return (best_len, best_offset);
            }

            loop {
                let match_pos = (in_base as isize + cur_node4 as isize) as usize;
                let match_seq = load_u32_le(input, match_pos);

                if match_seq == seq4 {
                    best_len = lz_extend(&input[in_next..], &input[match_pos..], 4, max_len);
                    best_offset = (in_next - match_pos) as u32;
                    if best_len >= nice_len {
                        return (best_len, best_offset);
                    }
                    if best_len >= good_match {
                        depth_remaining = (depth_remaining >> 2).max(1);
                    }
                    cur_node4 = self.next_tab[cur_node4 as usize & WINDOW_MASK] as i32;
                    if cur_node4 <= cutoff || {
                        depth_remaining -= 1;
                        depth_remaining == 0
                    } {
                        return (best_len, best_offset);
                    }
                    break;
                }

                cur_node4 = self.next_tab[cur_node4 as usize & WINDOW_MASK] as i32;
                if cur_node4 <= cutoff || {
                    depth_remaining -= 1;
                    depth_remaining == 0
                } {
                    return (best_len, best_offset);
                }
            }
        } else if cur_node4 <= cutoff || best_len >= nice_len {
            return (best_len, best_offset);
        }

        loop {
            let match_pos = (in_base as isize + cur_node4 as isize) as usize;

            let tail_off = (best_len - 3) as usize;
            let m_tail = load_u32_le(input, match_pos + tail_off);
            let s_tail = load_u32_le(input, in_next + tail_off);

            if m_tail == s_tail {
                let m_head = load_u32_le(input, match_pos);
                let s_head = load_u32_le(input, in_next);
                if m_head == s_head {
                    let len = lz_extend(&input[in_next..], &input[match_pos..], 4, max_len);
                    if len > best_len {
                        best_len = len;
                        best_offset = (in_next - match_pos) as u32;
                        if best_len >= nice_len {
                            return (best_len, best_offset);
                        }
                        if best_len >= good_match {
                            depth_remaining = (depth_remaining >> 2).max(1);
                        }
                    }
                }
            }

            cur_node4 = self.next_tab[cur_node4 as usize & WINDOW_MASK] as i32;
            if cur_node4 <= cutoff || {
                depth_remaining -= 1;
                depth_remaining == 0
            } {
                return (best_len, best_offset);
            }
        }
    }

    /// Trial version of `longest_match` that records modified table entries into
    /// undo logs instead of requiring a 256 KB matchfinder clone.
    /// Caller guarantees `cur_pos < MATCHFINDER_WINDOW_SIZE` (no `slide_window`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn longest_match_trial(
        &mut self,
        input: &[u8],
        in_base: usize,
        in_next: usize,
        max_len: u32,
        nice_len: u32,
        max_search_depth: u32,
        next_hashes: &mut [u32; 2],
        undo_h3: &mut alloc::vec::Vec<(u16, i16)>,
        undo_h4: &mut alloc::vec::Vec<(u16, i16)>,
        undo_next: &mut alloc::vec::Vec<(u16, i16)>,
    ) -> (u32, u32) {
        let mut best_len = 0u32;
        let mut best_offset = 0u32;
        let mut depth_remaining = max_search_depth;

        let cur_pos = (in_next - in_base) as u32;
        debug_assert!(cur_pos < MATCHFINDER_WINDOW_SIZE);
        let cutoff = cur_pos as i32 - MATCHFINDER_WINDOW_SIZE as i32;

        let hash3 = next_hashes[0] as usize;
        let hash4 = next_hashes[1] as usize;

        let cur_node3 = self.hash3_tab[hash3] as i32;
        let mut cur_node4 = self.hash4_tab[hash4] as i32;

        undo_h3.push((hash3 as u16, cur_node3 as i16));
        undo_h4.push((hash4 as u16, cur_node4 as i16));
        undo_next.push((cur_pos as u16, self.next_tab[cur_pos as usize]));

        self.hash3_tab[hash3] = cur_pos as i16;
        self.hash4_tab[hash4] = cur_pos as i16;
        self.next_tab[cur_pos as usize] = cur_node4 as i16;

        if in_next + 5 <= input.len() {
            let next_seq = load_u32_le(input, in_next + 1);
            next_hashes[0] = lz_hash(next_seq & 0xFFFFFF, HC_MATCHFINDER_HASH3_ORDER);
            next_hashes[1] = lz_hash(next_seq, HC_MATCHFINDER_HASH4_ORDER);
        }

        if max_len < 5 {
            return (best_len, best_offset);
        }

        let good_match = 16u32;

        if cur_node3 <= cutoff {
            return (best_len, best_offset);
        }

        let seq4 = load_u32_le(input, in_next);

        let match_pos = (in_base as isize + cur_node3 as isize) as usize;
        let match_seq = load_u32_le(input, match_pos);
        if (match_seq & 0xFFFFFF) == (seq4 & 0xFFFFFF) {
            best_len = 3;
            best_offset = (in_next - match_pos) as u32;
        }

        if cur_node4 <= cutoff {
            return (best_len, best_offset);
        }

        loop {
            let match_pos = (in_base as isize + cur_node4 as isize) as usize;
            let match_seq = load_u32_le(input, match_pos);

            if match_seq == seq4 {
                best_len = lz_extend(&input[in_next..], &input[match_pos..], 4, max_len);
                best_offset = (in_next - match_pos) as u32;
                if best_len >= nice_len {
                    return (best_len, best_offset);
                }
                if best_len >= good_match {
                    depth_remaining = (depth_remaining >> 2).max(1);
                }
                cur_node4 = self.next_tab[cur_node4 as usize & WINDOW_MASK] as i32;
                if cur_node4 <= cutoff || {
                    depth_remaining -= 1;
                    depth_remaining == 0
                } {
                    return (best_len, best_offset);
                }
                break;
            }

            cur_node4 = self.next_tab[cur_node4 as usize & WINDOW_MASK] as i32;
            if cur_node4 <= cutoff || {
                depth_remaining -= 1;
                depth_remaining == 0
            } {
                return (best_len, best_offset);
            }
        }

        loop {
            let match_pos = (in_base as isize + cur_node4 as isize) as usize;

            let tail_off = (best_len - 3) as usize;
            let m_tail = load_u32_le(input, match_pos + tail_off);
            let s_tail = load_u32_le(input, in_next + tail_off);

            if m_tail == s_tail {
                let m_head = load_u32_le(input, match_pos);
                let s_head = load_u32_le(input, in_next);
                if m_head == s_head {
                    let len = lz_extend(&input[in_next..], &input[match_pos..], 4, max_len);
                    if len > best_len {
                        best_len = len;
                        best_offset = (in_next - match_pos) as u32;
                        if best_len >= nice_len {
                            return (best_len, best_offset);
                        }
                        if best_len >= good_match {
                            depth_remaining = (depth_remaining >> 2).max(1);
                        }
                    }
                }
            }

            cur_node4 = self.next_tab[cur_node4 as usize & WINDOW_MASK] as i32;
            if cur_node4 <= cutoff || {
                depth_remaining -= 1;
                depth_remaining == 0
            } {
                return (best_len, best_offset);
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn skip_bytes_trial(
        &mut self,
        input: &[u8],
        in_base: usize,
        in_next: usize,
        in_end: usize,
        count: u32,
        next_hashes: &mut [u32; 2],
        undo_h3: &mut alloc::vec::Vec<(u16, i16)>,
        undo_h4: &mut alloc::vec::Vec<(u16, i16)>,
        undo_next: &mut alloc::vec::Vec<(u16, i16)>,
    ) {
        if count as usize + 5 > in_end - in_next {
            return;
        }

        let mut cur_pos = (in_next - in_base) as u32;
        let mut hash3 = next_hashes[0] as usize;
        let mut hash4 = next_hashes[1] as usize;
        let mut pos = in_next;
        let mut remaining = count;

        loop {
            debug_assert!(cur_pos < MATCHFINDER_WINDOW_SIZE);

            undo_h3.push((hash3 as u16, self.hash3_tab[hash3]));
            undo_next.push((cur_pos as u16, self.next_tab[cur_pos as usize]));
            undo_h4.push((hash4 as u16, self.hash4_tab[hash4]));

            self.hash3_tab[hash3] = cur_pos as i16;
            self.next_tab[cur_pos as usize] = self.hash4_tab[hash4];
            self.hash4_tab[hash4] = cur_pos as i16;

            pos += 1;
            cur_pos += 1;
            remaining -= 1;

            let next_seq = load_u32_le(input, pos);
            hash3 = lz_hash(next_seq & 0xFFFFFF, HC_MATCHFINDER_HASH3_ORDER) as usize;
            hash4 = lz_hash(next_seq, HC_MATCHFINDER_HASH4_ORDER) as usize;

            if remaining == 0 {
                break;
            }
        }

        next_hashes[0] = hash3 as u32;
        next_hashes[1] = hash4 as u32;
    }

    #[inline(always)]
    fn skip_bytes(
        &mut self,
        input: &[u8],
        in_base_offset: &mut usize,
        in_next: usize,
        in_end: usize,
        count: u32,
        next_hashes: &mut [u32; 2],
    ) {
        if count as usize + 5 > in_end - in_next {
            return;
        }

        let mut cur_pos = (in_next - *in_base_offset) as u32;
        let mut hash3 = next_hashes[0] as usize;
        let mut hash4 = next_hashes[1] as usize;
        let mut pos = in_next;
        let mut remaining = count;

        loop {
            if cur_pos >= MATCHFINDER_WINDOW_SIZE {
                self.slide_window();
                *in_base_offset += MATCHFINDER_WINDOW_SIZE as usize;
                cur_pos -= MATCHFINDER_WINDOW_SIZE;
            }

            self.hash3_tab[hash3] = cur_pos as i16;
            self.next_tab[cur_pos as usize] = self.hash4_tab[hash4];
            self.hash4_tab[hash4] = cur_pos as i16;

            pos += 1;
            cur_pos += 1;
            remaining -= 1;

            let next_seq = load_u32_le(input, pos);
            hash3 = lz_hash(next_seq & 0xFFFFFF, HC_MATCHFINDER_HASH3_ORDER) as usize;
            hash4 = lz_hash(next_seq, HC_MATCHFINDER_HASH4_ORDER) as usize;

            if remaining == 0 {
                break;
            }
        }

        next_hashes[0] = hash3 as u32;
        next_hashes[1] = hash4 as u32;
    }
}

// ── Vendored deflate constants for frequency counting ──────────────────────

const DEFLATE_MIN_MATCH_LEN: u32 = 3;
const DEFLATE_MAX_MATCH_LEN: u32 = 258;
const DEFLATE_NUM_LITLEN_SYMS: usize = 288;
const DEFLATE_NUM_OFFSET_SYMS: usize = 32;
const DEFLATE_FIRST_LEN_SYM: u32 = 257;
#[allow(dead_code)]
const DEFLATE_END_OF_BLOCK: u32 = 256;

const DEFLATE_LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

const DEFLATE_LENGTH_EXTRA_BITS: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DEFLATE_OFFSET_BASE: [u32; 32] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577, 0, 0,
];

const DEFLATE_OFFSET_EXTRA_BITS: [u8; 32] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13, 0, 0,
];

/// Length slot for each match length (3..=258).
const LENGTH_SLOT: [u8; DEFLATE_MAX_MATCH_LEN as usize + 1] = {
    let mut table = [0u8; DEFLATE_MAX_MATCH_LEN as usize + 1];
    let mut slot = 0u8;
    while slot < 29 {
        let base = DEFLATE_LENGTH_BASE[slot as usize] as usize;
        let extra = DEFLATE_LENGTH_EXTRA_BITS[slot as usize];
        let count = 1usize << extra;
        let mut j = 0usize;
        while j < count && base + j <= DEFLATE_MAX_MATCH_LEN as usize {
            table[base + j] = slot;
            j += 1;
        }
        slot += 1;
    }
    table
};

/// Offset slot lookup for small offsets (offset-1 in [0..255]).
const OFFSET_SLOT_SMALL: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut slot = 0u8;
    while slot < 30 {
        let base = DEFLATE_OFFSET_BASE[slot as usize] as usize;
        let extra = DEFLATE_OFFSET_EXTRA_BITS[slot as usize];
        let count = 1usize << extra;
        let mut j = 0usize;
        while j < count {
            let offset_m1 = base + j - 1;
            if offset_m1 < 256 {
                table[offset_m1] = slot;
            }
            j += 1;
        }
        slot += 1;
    }
    table
};

#[inline(always)]
fn get_offset_slot(offset: u32) -> u32 {
    debug_assert!((1..=32768).contains(&offset));
    let n = (256u32.wrapping_sub(offset)) >> 29;
    OFFSET_SLOT_SMALL[((offset - 1) >> n) as usize] as u32 + (n << 1)
}

// ── Frequency table ────────────────────────────────────────────────────────

#[derive(Clone)]
struct DeflateFreqs {
    litlen: [u32; DEFLATE_NUM_LITLEN_SYMS],
    offset: [u32; DEFLATE_NUM_OFFSET_SYMS],
}

impl DeflateFreqs {
    fn new() -> Self {
        Self {
            litlen: [0; DEFLATE_NUM_LITLEN_SYMS],
            offset: [0; DEFLATE_NUM_OFFSET_SYMS],
        }
    }

    #[allow(dead_code)]
    fn reset(&mut self) {
        self.litlen.fill(0);
        self.offset.fill(0);
    }
}

// ── Huffman code length estimation ──────────────────────────────────────────

/// Estimate total Huffman-coded bits for a frequency table without heap
/// allocations or per-symbol length scatter.
///
/// Uses the exact same two-queue Huffman tree construction (capped at `max_bits`)
/// over sorted nonzero frequencies. Because symbols with equal frequency contribute
/// identically regardless of tie order, summing `freq * min(depth, max_bits)`
/// directly during DFS is bit-exact with computing per-symbol code lengths.
fn huffman_weighted_bits<const N: usize>(freqs: &[u32; N], max_bits: u8) -> u64 {
    let mut leaf_freqs = [0u32; DEFLATE_NUM_LITLEN_SYMS];
    let mut num_symbols = 0usize;
    for &f in freqs.iter() {
        if f > 0 {
            leaf_freqs[num_symbols] = f;
            num_symbols += 1;
        }
    }

    if num_symbols == 0 {
        return 0;
    }
    if num_symbols == 1 {
        return leaf_freqs[0] as u64;
    }

    leaf_freqs[..num_symbols].sort_unstable();

    // Internal nodes only (indices `num_symbols..num_nodes`), storing their two children.
    // Child index `< num_symbols` is a leaf; `>= num_symbols` is internal node `idx - num_symbols`.
    let mut int_children = [(0u16, 0u16); DEFLATE_NUM_LITLEN_SYMS];
    let mut int_q = [(0u32, 0u16); DEFLATE_NUM_LITLEN_SYMS];

    let mut leaf_head = 0usize;
    let mut int_head = 0usize;
    let mut int_tail = 0usize;

    macro_rules! pick_min {
        () => {{
            let has_leaf = leaf_head < num_symbols;
            let has_int = int_head < int_tail;
            if has_leaf && (!has_int || leaf_freqs[leaf_head] <= int_q[int_head].0) {
                let f = leaf_freqs[leaf_head];
                let id = leaf_head as u16;
                leaf_head += 1;
                (f, id)
            } else {
                let v = int_q[int_head];
                int_head += 1;
                v
            }
        }};
    }

    while (num_symbols - leaf_head) + (int_tail - int_head) > 1 {
        let (f1, idx1) = pick_min!();
        let (f2, idx2) = pick_min!();
        int_children[int_tail] = (idx1, idx2);
        let new_idx = (num_symbols + int_tail) as u16;
        int_q[int_tail] = (f1 + f2, new_idx);
        int_tail += 1;
    }

    let root = if leaf_head < num_symbols {
        leaf_head as u16
    } else {
        int_q[int_head].1
    };

    // Iterative DFS to sum `leaf_freq * min(depth, max_bits)` directly.
    let mut stack = [(0u16, 0u8); DEFLATE_NUM_LITLEN_SYMS * 2];
    let mut sp = 1usize;
    stack[0] = (root, 0);
    let mut total_bits = 0u64;
    while sp > 0 {
        sp -= 1;
        let (idx, depth) = stack[sp];
        let u = idx as usize;
        if u < num_symbols {
            total_bits += leaf_freqs[u] as u64 * depth.min(max_bits) as u64;
        } else {
            let (left, right) = int_children[u - num_symbols];
            stack[sp] = (left, depth + 1);
            stack[sp + 1] = (right, depth + 1);
            sp += 2;
        }
    }

    total_bits
}

/// Estimate compressed size in bits using Huffman code lengths.
///
/// Computes actual Huffman code lengths (capped at 15 bits for deflate) from
/// symbol frequencies, then sums freq * code_length for the total bit cost.
fn estimate_compressed_bits(freqs: &DeflateFreqs) -> u64 {
    let bits = huffman_weighted_bits(&freqs.litlen, 15) + huffman_weighted_bits(&freqs.offset, 15);

    // Add extra bits for length and offset symbols
    let mut extra_bits = 0u64;
    for (slot, &freq) in freqs.litlen[DEFLATE_FIRST_LEN_SYM as usize..]
        .iter()
        .enumerate()
    {
        if freq > 0 && slot < 29 {
            extra_bits += freq as u64 * DEFLATE_LENGTH_EXTRA_BITS[slot] as u64;
        }
    }
    for (slot, &freq) in freqs.offset.iter().enumerate() {
        if freq > 0 && slot < 30 {
            extra_bits += freq as u64 * DEFLATE_OFFSET_EXTRA_BITS[slot] as u64;
        }
    }

    // Block overhead estimate (header + EOB)
    bits + extra_bits + 80
}

// ── Predictor ──────────────────────────────────────────────────────────────

/// Snapshot of predictor state for zero-copy swap / restore.
pub(crate) struct PredictorSnapshot {
    mf: Box<HcMatchfinder>,
    freqs: DeflateFreqs,
    in_base_offset: usize,
    next_hashes: [u32; 2],
    total_bytes_fed: usize,
    estimated_bits: u64,
    data_trimmed: usize,
}

/// Lightweight LZ77 predictor for estimating deflate-compressed sizes.
///
/// Uses a greedy HC matchfinder (equivalent to zenflate effort ~10) to find
/// LZ77 matches, counts symbol frequencies, and estimates compressed size
/// via Huffman code lengths. The estimates are only used for **relative ranking**
/// of PNG filter choices, not exact size prediction.
pub(crate) struct Predictor {
    mf: Box<HcMatchfinder>,
    freqs: DeflateFreqs,
    in_base_offset: usize,
    next_hashes: [u32; 2],
    total_bytes_fed: usize,
    estimated_bits: u64,
    /// Accumulated filtered data (the matchfinder's input buffer).
    /// Periodically compacted to keep only the last MATCHFINDER_WINDOW_SIZE
    /// bytes reachable by backward references.
    data: alloc::vec::Vec<u8>,
    /// Cumulative bytes trimmed from the front of `data`.
    /// `data[i]` corresponds to logical position `i + data_trimmed`.
    data_trimmed: usize,
    /// Reusable undo logs for zero-clone `feed_row_trial`.
    undo_h3: alloc::vec::Vec<(u16, i16)>,
    undo_h4: alloc::vec::Vec<(u16, i16)>,
    undo_next: alloc::vec::Vec<(u16, i16)>,
}

/// Greedy matchfinder parameters (equivalent to zenflate effort 10).
const NICE_LEN: u32 = 30;
const MAX_SEARCH_DEPTH: u32 = 16;

impl Predictor {
    pub fn new() -> Self {
        Self {
            mf: Box::new(HcMatchfinder::new()),
            freqs: DeflateFreqs::new(),
            in_base_offset: 0,
            next_hashes: [0; 2],
            total_bytes_fed: 0,
            estimated_bits: 0,
            data: alloc::vec::Vec::with_capacity(4096),
            data_trimmed: 0,
            undo_h3: alloc::vec::Vec::with_capacity(1024),
            undo_h4: alloc::vec::Vec::with_capacity(1024),
            undo_next: alloc::vec::Vec::with_capacity(1024),
        }
    }

    /// Evaluate a trial filtered row and leave the predictor bit-identical to
    /// before the call, avoiding 256 KB matchfinder clones on ~98.5% of rows.
    pub fn feed_row_trial_bits(&mut self, filtered_row: &[u8]) -> u64 {
        let start_pos = self.data.len();
        let end_pos = start_pos + filtered_row.len();
        // Fast undo-log path whenever the trial row will not cross a 32 KB
        // window slide boundary.
        if end_pos - self.in_base_offset < MATCHFINDER_WINDOW_SIZE as usize {
            let saved_hashes = self.next_hashes;
            let saved_freqs = self.freqs.clone();

            self.undo_h3.clear();
            self.undo_h4.clear();
            self.undo_next.clear();
            self.data.extend_from_slice(filtered_row);

            if start_pos == 0 && end_pos >= 4 {
                let seq = load_u32_le(&self.data, 0);
                self.next_hashes[0] = lz_hash(seq & 0xFFFFFF, HC_MATCHFINDER_HASH3_ORDER);
                self.next_hashes[1] = lz_hash(seq, HC_MATCHFINDER_HASH4_ORDER);
            } else if start_pos > 0 && start_pos + 4 <= end_pos {
                let seq = load_u32_le(&self.data, start_pos);
                self.next_hashes[0] = lz_hash(seq & 0xFFFFFF, HC_MATCHFINDER_HASH3_ORDER);
                self.next_hashes[1] = lz_hash(seq, HC_MATCHFINDER_HASH4_ORDER);
            }

            let in_base = self.in_base_offset;
            let mut pos = start_pos;
            let safe_end = end_pos.saturating_sub(5);
            while pos < safe_end {
                let remaining = (end_pos - pos) as u32;
                let max_len = (remaining - 1).min(DEFLATE_MAX_MATCH_LEN);
                let (match_len, match_offset) = self.mf.longest_match_trial(
                    &self.data,
                    in_base,
                    pos,
                    max_len,
                    NICE_LEN,
                    MAX_SEARCH_DEPTH,
                    &mut self.next_hashes,
                    &mut self.undo_h3,
                    &mut self.undo_h4,
                    &mut self.undo_next,
                );
                if match_len >= DEFLATE_MIN_MATCH_LEN {
                    let len_slot = LENGTH_SLOT[match_len as usize] as usize;
                    self.freqs.litlen[DEFLATE_FIRST_LEN_SYM as usize + len_slot] += 1;
                    let off_slot = get_offset_slot(match_offset) as usize;
                    self.freqs.offset[off_slot] += 1;

                    let skip = match_len - 1;
                    if skip > 0 {
                        self.mf.skip_bytes_trial(
                            &self.data,
                            in_base,
                            pos + 1,
                            end_pos,
                            skip,
                            &mut self.next_hashes,
                            &mut self.undo_h3,
                            &mut self.undo_h4,
                            &mut self.undo_next,
                        );
                    }
                    pos += match_len as usize;
                } else {
                    self.freqs.litlen[self.data[pos] as usize] += 1;
                    pos += 1;
                }
            }
            while pos < end_pos {
                self.freqs.litlen[self.data[pos] as usize] += 1;
                pos += 1;
            }

            let bits = estimate_compressed_bits(&self.freqs);

            // Replay undo logs in reverse order to restore exact matchfinder state.
            for &(slot, val) in self.undo_h3.iter().rev() {
                self.mf.hash3_tab[slot as usize] = val;
            }
            for &(slot, val) in self.undo_h4.iter().rev() {
                self.mf.hash4_tab[slot as usize] = val;
            }
            for &(slot, val) in self.undo_next.iter().rev() {
                self.mf.next_tab[slot as usize] = val;
            }
            self.data.truncate(start_pos);
            self.next_hashes = saved_hashes;
            self.freqs = saved_freqs;

            return bits;
        }

        // Rare window-slide boundary (~1 in 64 rows): fall back to full snapshot/restore.
        let snap = self.snapshot();
        let bits = self.feed_row_bits(filtered_row);
        self.restore_owned(snap);
        bits
    }

    #[cfg(test)]
    pub fn feed_row_trial(&mut self, filtered_row: &[u8]) -> usize {
        self.feed_row_trial_bits(filtered_row).div_ceil(8) as usize
    }

    /// Feed a filtered row (filter byte + filtered data).
    /// Returns estimated cumulative compressed size in bits.
    pub fn feed_row_bits(&mut self, filtered_row: &[u8]) -> u64 {
        let start_pos = self.data.len();
        self.data.extend_from_slice(filtered_row);
        let end_pos = self.data.len();

        // Initialize hashes if this is the first data
        if start_pos == 0 && end_pos >= 4 {
            let seq = load_u32_le(&self.data, 0);
            self.next_hashes[0] = lz_hash(seq & 0xFFFFFF, HC_MATCHFINDER_HASH3_ORDER);
            self.next_hashes[1] = lz_hash(seq, HC_MATCHFINDER_HASH4_ORDER);
        } else if start_pos > 0 && start_pos + 4 <= end_pos {
            // Re-hash at the boundary of new data
            let seq = load_u32_le(&self.data, start_pos);
            self.next_hashes[0] = lz_hash(seq & 0xFFFFFF, HC_MATCHFINDER_HASH3_ORDER);
            self.next_hashes[1] = lz_hash(seq, HC_MATCHFINDER_HASH4_ORDER);
        }

        // Run greedy LZ77 matching on the new data
        let mut pos = start_pos;
        // Need room for: load_u32_le tail check (4 bytes past best_len-3)
        // and load_u64_le in lz_extend (8 bytes). At minimum we need 5 bytes
        // remaining to enter longest_match (it returns early if max_len < 5).
        // We use safe_end = end_pos - 5 to ensure at least 5 bytes available,
        // and cap max_len to remaining - 1 so the 4-byte tail check at
        // (in_next + best_len - 3) doesn't read past end_pos.
        let safe_end = end_pos.saturating_sub(5);

        while pos < safe_end {
            let remaining = (end_pos - pos) as u32;
            // Cap at remaining-1: longest_match does load_u32_le at
            // in_next + best_len - 3, reading 4 bytes → needs best_len+1 bytes
            let max_len = (remaining - 1).min(DEFLATE_MAX_MATCH_LEN);

            let (match_len, match_offset) = self.mf.longest_match(
                &self.data,
                &mut self.in_base_offset,
                pos,
                0,
                max_len,
                NICE_LEN,
                MAX_SEARCH_DEPTH,
                &mut self.next_hashes,
            );

            if match_len >= DEFLATE_MIN_MATCH_LEN {
                // Record match: length symbol + offset symbol
                let len_slot = LENGTH_SLOT[match_len as usize] as usize;
                self.freqs.litlen[DEFLATE_FIRST_LEN_SYM as usize + len_slot] += 1;
                let off_slot = get_offset_slot(match_offset) as usize;
                self.freqs.offset[off_slot] += 1;

                // Skip matched bytes (update hash tables)
                let skip = match_len - 1;
                if skip > 0 {
                    self.mf.skip_bytes(
                        &self.data,
                        &mut self.in_base_offset,
                        pos + 1,
                        end_pos,
                        skip,
                        &mut self.next_hashes,
                    );
                }
                pos += match_len as usize;
            } else {
                // Record literal
                self.freqs.litlen[self.data[pos] as usize] += 1;
                pos += 1;
            }
        }

        // Remaining bytes at end (not enough lookahead for matching) → literals
        while pos < end_pos {
            self.freqs.litlen[self.data[pos] as usize] += 1;
            pos += 1;
        }

        // End-of-block symbol (counted once per estimation, but for relative
        // ranking it doesn't matter since it's constant across filters)
        self.total_bytes_fed += filtered_row.len();
        self.estimated_bits = estimate_compressed_bits(&self.freqs);

        // Return estimated cumulative size in bits
        self.estimated_bits
    }

    /// Feed a filtered row (filter byte + filtered data).
    /// Returns estimated cumulative compressed size in bytes.
    #[cfg(test)]
    pub fn feed_row(&mut self, filtered_row: &[u8]) -> usize {
        self.feed_row_bits(filtered_row).div_ceil(8) as usize
    }

    /// Compact the data buffer by discarding bytes unreachable by backward
    /// references. Call between rows (not mid-filter-evaluation) to bound
    /// memory growth. Without compaction, the data buffer grows to
    /// `width * height` bytes; with it, stays under ~2 * MATCHFINDER_WINDOW_SIZE.
    pub fn compact(&mut self) {
        let window = MATCHFINDER_WINDOW_SIZE as usize;
        // Keep 1.5x window to avoid compacting too frequently
        if self.data.len() <= window + window / 2 {
            return;
        }
        // The oldest reachable backward reference is at most WINDOW_SIZE bytes
        // before the current write position. Keep WINDOW_SIZE bytes.
        let trim = self.data.len() - window;
        self.data.drain(..trim);
        self.in_base_offset = self.in_base_offset.saturating_sub(trim);
        self.data_trimmed += trim;
    }

    /// Take a snapshot for later fork/restore.
    pub fn snapshot(&self) -> PredictorSnapshot {
        PredictorSnapshot {
            mf: self.mf.clone(),
            freqs: self.freqs.clone(),
            in_base_offset: self.in_base_offset,
            next_hashes: self.next_hashes,
            total_bytes_fed: self.total_bytes_fed,
            estimated_bits: self.estimated_bits,
            data_trimmed: self.data_trimmed,
        }
    }

    /// Overwrite an existing snapshot's backing storage with the current state
    /// (zero heap allocation; reuses the 256 KB `Box<HcMatchfinder>`).
    pub fn snapshot_into(&self, dst: &mut PredictorSnapshot) {
        dst.mf.clone_from(&self.mf);
        dst.freqs = self.freqs.clone();
        dst.in_base_offset = self.in_base_offset;
        dst.next_hashes = self.next_hashes;
        dst.total_bytes_fed = self.total_bytes_fed;
        dst.estimated_bits = self.estimated_bits;
        dst.data_trimmed = self.data_trimmed;
    }

    /// Swap the predictor's live state with `snap` in O(1) (swaps `Box`
    /// pointers — zero 256 KB memcpy and zero allocation).
    ///
    /// Note: `self.data` is shared across branches. When swapping between two
    /// branches that diverged over the last scanline, call
    /// [`Self::restore_tail_bytes`] with that branch's filtered scanline bytes
    /// so subsequent LZ77 match lookups read the swapped branch's actual bytes.
    pub fn swap_snapshot(&mut self, snap: &mut PredictorSnapshot) {
        core::mem::swap(&mut self.mf, &mut snap.mf);
        core::mem::swap(&mut self.freqs, &mut snap.freqs);
        core::mem::swap(&mut self.in_base_offset, &mut snap.in_base_offset);
        core::mem::swap(&mut self.next_hashes, &mut snap.next_hashes);
        core::mem::swap(&mut self.total_bytes_fed, &mut snap.total_bytes_fed);
        core::mem::swap(&mut self.estimated_bits, &mut snap.estimated_bits);
        core::mem::swap(&mut self.data_trimmed, &mut snap.data_trimmed);
        self.data.truncate(self.total_bytes_fed - self.data_trimmed);
    }

    /// Restore the tail scanline bytes of `self.data` after [`Self::swap_snapshot`]
    /// switched to a branch that fed `bytes` over the same byte range.
    pub fn restore_tail_bytes(&mut self, bytes: &[u8]) {
        let len = self.data.len();
        debug_assert!(len >= bytes.len());
        self.data[len - bytes.len()..].copy_from_slice(bytes);
    }

    /// Restore from a snapshot (clones the matchfinder state).
    #[cfg(test)]
    pub fn restore(&mut self, snap: &PredictorSnapshot) {
        self.mf.clone_from(&snap.mf);
        self.freqs = snap.freqs.clone();
        self.in_base_offset = snap.in_base_offset;
        self.next_hashes = snap.next_hashes;
        self.total_bytes_fed = snap.total_bytes_fed;
        self.estimated_bits = snap.estimated_bits;
        self.data_trimmed = snap.data_trimmed;
        // Truncate data buffer to match the snapshot's state
        self.data.truncate(snap.total_bytes_fed - snap.data_trimmed);
    }

    /// Restore from an owned snapshot (moves the `Box`, zero memcpy).
    pub fn restore_owned(&mut self, snap: PredictorSnapshot) {
        self.mf = snap.mf;
        self.freqs = snap.freqs;
        self.in_base_offset = snap.in_base_offset;
        self.next_hashes = snap.next_hashes;
        self.total_bytes_fed = snap.total_bytes_fed;
        self.estimated_bits = snap.estimated_bits;
        self.data_trimmed = snap.data_trimmed;
        self.data.truncate(snap.total_bytes_fed - snap.data_trimmed);
    }

    /// Get the current estimated compressed size in bytes.
    #[allow(dead_code)]
    pub fn estimated_size(&self) -> usize {
        self.estimated_bits.div_ceil(8) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn predictor_basic() {
        let mut pred = Predictor::new();

        // Feed a simple filtered row (filter=0 None, then raw bytes)
        let row1 = vec![0u8; 100]; // all zeros — very compressible
        let size1 = pred.feed_row(&row1);
        assert!(size1 > 0, "estimated size should be positive");
        assert!(size1 < 100, "all-zeros should compress well");

        // Feed a random-ish row — should be less compressible
        let row2: alloc::vec::Vec<u8> = (0..100u8).collect();
        let size2 = pred.feed_row(&row2);
        assert!(size2 > size1, "random data should increase cumulative size");
    }

    #[test]
    fn predictor_snapshot_restore() {
        let mut pred = Predictor::new();
        let row = vec![42u8; 200];
        pred.feed_row(&row);

        let snap = pred.snapshot();
        let size_before = pred.estimated_size();

        // Feed more data
        let row2: alloc::vec::Vec<u8> = (0..200u8).collect();
        pred.feed_row(&row2);
        assert_ne!(pred.estimated_size(), size_before);

        // Restore
        pred.restore(&snap);
        assert_eq!(pred.estimated_size(), size_before);
    }

    #[test]
    fn predictor_ranking_zeros_vs_random() {
        // Zeros should estimate smaller than sequential data
        let mut pred_a = Predictor::new();
        let mut pred_b = Predictor::new();

        let zeros = vec![0u8; 500];
        let sequential: alloc::vec::Vec<u8> = (0..500u16).map(|i| (i % 256) as u8).collect();

        let size_zeros = pred_a.feed_row(&zeros);
        let size_seq = pred_b.feed_row(&sequential);

        assert!(
            size_zeros < size_seq,
            "zeros ({size_zeros}) should estimate smaller than sequential ({size_seq})"
        );
    }

    #[test]
    fn entropy_estimation_basic() {
        let mut freqs = DeflateFreqs::new();
        // Uniform distribution over 4 symbols: each should cost 2 bits
        freqs.litlen[0] = 100;
        freqs.litlen[1] = 100;
        freqs.litlen[2] = 100;
        freqs.litlen[3] = 100;
        let bits = estimate_compressed_bits(&freqs);
        // 400 symbols × 2 bits = 800 bits + 80 overhead = 880
        // Allow some tolerance for fixed-point approximation
        assert!(
            bits > 700 && bits < 1100,
            "expected ~880 bits for uniform-4, got {bits}"
        );
    }

    #[test]
    fn offset_slot_table_consistency() {
        // Verify offset slot for small offsets
        assert_eq!(get_offset_slot(1), 0);
        assert_eq!(get_offset_slot(2), 1);
        assert_eq!(get_offset_slot(3), 2);
        assert_eq!(get_offset_slot(4), 3);
        // Larger offsets
        assert_eq!(get_offset_slot(5), 4);
        assert_eq!(get_offset_slot(7), 5);
    }

    #[test]
    fn length_slot_table_consistency() {
        assert_eq!(LENGTH_SLOT[3], 0); // min match
        assert_eq!(LENGTH_SLOT[4], 1);
        assert_eq!(LENGTH_SLOT[258], 28); // max match
    }

    #[test]
    fn feed_row_trial_matches_snapshot_across_window_slides() {
        // 80 rows × 513 bytes = 41,040 bytes > 32,768 (MATCHFINDER_WINDOW_SIZE),
        // exercising both the undo-log path, the window-slide fallback path, and
        // periodic compaction.
        let mut pred_trial = Predictor::new();
        let mut pred_ref = Predictor::new();

        let make_row = |seed: u32, variant: u8| -> alloc::vec::Vec<u8> {
            let mut row = alloc::vec::Vec::with_capacity(513);
            row.push(variant % 5);
            let mut state = seed
                .wrapping_mul(1664525)
                .wrapping_add(1013904223)
                .wrapping_add(variant as u32 * 97);
            for col in 0..512usize {
                if (col / 16 + variant as usize).is_multiple_of(3) {
                    // Long repeating runs to trigger skip_bytes_trial
                    row.push(((seed as usize + col / 4) % 7) as u8);
                } else {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    row.push((state >> 24) as u8 & 0x1F);
                }
            }
            row
        };

        let mut saw_window_slide = false;
        for row_idx in 0..80u32 {
            for variant in 0..5u8 {
                let trial_row = make_row(row_idx, variant);
                let end_pos = pred_trial.data.len() + trial_row.len();
                if end_pos - pred_trial.in_base_offset >= MATCHFINDER_WINDOW_SIZE as usize {
                    saw_window_slide = true;
                }

                let size_trial = pred_trial.feed_row_trial(&trial_row);

                let snap = pred_ref.snapshot();
                let size_ref = pred_ref.feed_row(&trial_row);
                pred_ref.restore_owned(snap);

                assert_eq!(
                    size_trial, size_ref,
                    "trial size mismatch at row {row_idx} variant {variant}"
                );
                assert_eq!(pred_trial.in_base_offset, pred_ref.in_base_offset);
                assert_eq!(pred_trial.next_hashes, pred_ref.next_hashes);
                assert_eq!(pred_trial.data.len(), pred_ref.data.len());
            }

            // Commit the winning row on both predictors and verify state parity.
            let real_row = make_row(row_idx, (row_idx % 5) as u8);
            let committed_trial = pred_trial.feed_row(&real_row);
            let committed_ref = pred_ref.feed_row(&real_row);
            assert_eq!(
                committed_trial, committed_ref,
                "committed size mismatch at row {row_idx}"
            );
            assert_eq!(pred_trial.freqs.litlen, pred_ref.freqs.litlen);
            assert_eq!(pred_trial.freqs.offset, pred_ref.freqs.offset);
            assert_eq!(pred_trial.mf.hash3_tab, pred_ref.mf.hash3_tab);
            assert_eq!(pred_trial.mf.hash4_tab, pred_ref.mf.hash4_tab);
            assert_eq!(pred_trial.mf.next_tab, pred_ref.mf.next_tab);

            pred_trial.compact();
            pred_ref.compact();
        }
        assert!(
            saw_window_slide,
            "test must cross MATCHFINDER_WINDOW_SIZE to cover slide fallback"
        );
    }

    #[test]
    fn swap_snapshot_with_restore_tail_matches_independent_branches() {
        let mut pred = Predictor::new();

        // Prime with initial rows
        for y in 0..8u8 {
            let row: alloc::vec::Vec<u8> = (0..129)
                .map(|x| ((x + y as usize * 7) % 37) as u8)
                .collect();
            pred.feed_row_bits(&row);
        }

        let clone_pred = |src: &Predictor| -> Predictor {
            let mut p = Predictor::new();
            p.data = src.data.clone();
            p.restore(&src.snapshot());
            p
        };

        let mut snap = pred.snapshot();
        for trial in 0..40u8 {
            // Diverge over two distinct scanlines of equal length
            let row_init: alloc::vec::Vec<u8> = (0..129)
                .map(|x| {
                    if x == 0 {
                        1
                    } else {
                        ((x * 3 + trial as usize) % 29) as u8
                    }
                })
                .collect();
            let row_opt: alloc::vec::Vec<u8> = (0..129)
                .map(|x| {
                    if x == 0 {
                        0
                    } else {
                        ((x / 4 + trial as usize) % 11) as u8
                    }
                })
                .collect();
            let row_next: alloc::vec::Vec<u8> = row_init.clone();

            // Independent cloned reference branches
            let mut r_init = clone_pred(&pred);
            let mut r_opt = clone_pred(&pred);
            r_init.feed_row_bits(&row_init);
            r_opt.feed_row_bits(&row_opt);
            let want_on_opt = r_opt.feed_row_trial_bits(&row_next);
            let want_on_init = r_init.feed_row_trial_bits(&row_next);

            // Live swap_snapshot + restore_tail_bytes flow (exact joint.rs pattern)
            pred.snapshot_into(&mut snap);
            pred.feed_row_bits(&row_init);
            pred.swap_snapshot(&mut snap);
            pred.feed_row_bits(&row_opt);

            let got_on_opt = pred.feed_row_trial_bits(&row_next);
            pred.swap_snapshot(&mut snap);
            pred.restore_tail_bytes(&row_init);
            let got_on_init = pred.feed_row_trial_bits(&row_next);

            assert_eq!(
                got_on_opt, want_on_opt,
                "opt branch mismatch on trial {trial}"
            );
            assert_eq!(
                got_on_init, want_on_init,
                "init branch mismatch on trial {trial}"
            );

            // Commit winning branch cleanly
            if trial % 2 == 0 {
                pred.swap_snapshot(&mut snap);
                pred.restore_tail_bytes(&row_opt);
            }
            pred.feed_row_bits(&row_next);
        }
    }
}
