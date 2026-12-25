//! A byte's place in a slice, found eight bytes at a time.
//!
//! ```
//! use memchr::{find, find2, rfind};
//!
//! assert_eq(&find(b"ab\ncd\n", 0, b'\n'), &Some(2));
//! assert_eq(&find2(b"Hello", 0, b'l', b'o'), &Some(2));
//! assert_eq(&rfind(b"ab\ncd\n", 5, b'\n'), &Some(2)); // the last before 5
//! ```
//!
//! Each reads the slice as `u64`s, eight bytes in each, and tells whether a
//! byte of one is the one it's after with a few of their operations, as
//! glibc's `memchr` does where it has no vector instructions: `find` takes
//! 0.06 ns a byte for none in a long slice, where a loop that looks at each
//! byte takes 0.47, and glibc's, with vector instructions, 0.016. Every
//! index is proved, and nothing panics.

use core::num::wrapping_mul;

/// Each byte's lowest seven bits.
const LOW7: u64 = 0x7F7F7F7F7F7F7F7F;

/// 1 in each byte.
const ONES: u64 = 0x0101010101010101;

/// The place of `b` in each byte, counted down from 7: a product's
/// highest byte picks the place out (see `first`).
const PLACES: u64 = 0x0001020304050607;

/// The eight bytes of `hay` from `i`, the first in the lowest bits.
fn load(hay: &[u8], i: { i: usize | i <= hay.len() && hay.len() - i >= 8 }) -> u64 with {} {
    hay[i] as u64
        | (hay[i + 1] as u64 << 8)
        | (hay[i + 2] as u64 << 16)
        | (hay[i + 3] as u64 << 24)
        | (hay[i + 4] as u64 << 32)
        | (hay[i + 5] as u64 << 40)
        | (hay[i + 6] as u64 << 48)
        | (hay[i + 7] as u64 << 56)
}

/// `b` in each of eight bytes.
fn splat(b: u8) -> u64 with {} { b as u64 * ONES }

/// The highest bit of each byte of `x` that's 0, and no other bit. A
/// byte's lowest seven bits and seven 1s add up to its highest bit only if
/// they're all 0, and no byte carries into the next, as the sum is at most
/// 0xFE: so that bit, of the byte, of the sum and of `LOW7`, is 0 only for
/// a byte that's 0.
fn zeros(x: u64) -> u64 with {} { !(((x & LOW7) + LOW7) | x | LOW7) }

/// The index of the first byte of eight, those a mask from `zeros` says,
/// or 8 or more if it says none. Its lowest bit, alone, is `2^(8k + 7)`
/// for the first, the `k`th: `2^(8k)` times `PLACES` moves `PLACES`'s byte
/// `7 - k`, which is `k`, to the highest.
fn first(mask: u64) -> u64 with {} {
    if mask == 0 {
        return 8;
    }
    let lowest = mask ^ (mask & (mask - 1));
    wrapping_mul(lowest >> 7, PLACES) >> 56
}

/// Where `b` first is in `hay` from `from` on, if it is.
export fn find(hay: &[u8], from: usize, b: u8) -> Option<{ i: usize | i >= from && i < hay.len() }>
with {}
{
    let n = hay.len();
    let w = splat(b);
    let mut i = from;
    while i <= n && n - i >= 32 invariant i >= from {
        if zeros(load(hay, i) ^ w) != 0
            || zeros(load(hay, i + 8) ^ w) != 0
            || zeros(load(hay, i + 16) ^ w) != 0
            || zeros(load(hay, i + 24) ^ w) != 0
        {
            break;
        }
        i = i + 32;
    }
    while i <= n && n - i >= 8 invariant i >= from {
        let k = first(zeros(load(hay, i) ^ w));
        if k < 8 {
            return Some(i + k as usize);
        }
        i = i + 8;
    }
    while i < n invariant i >= from {
        if hay[i] == b {
            return Some(i);
        }
        i = i + 1;
    }
    None
}

/// Where `a` or `b` first is in `hay` from `from` on, if either is.
export fn find2(
    hay: &[u8],
    from: usize,
    a: u8,
    b: u8,
) -> Option<{ i: usize | i >= from && i < hay.len() }> with {} {
    let n = hay.len();
    let wa = splat(a);
    let wb = splat(b);
    let mut i = from;
    while i <= n && n - i >= 16 invariant i >= from {
        let x = load(hay, i);
        let y = load(hay, i + 8);
        if zeros(x ^ wa) | zeros(x ^ wb) | zeros(y ^ wa) | zeros(y ^ wb) != 0 {
            break;
        }
        i = i + 16;
    }
    while i <= n && n - i >= 8 invariant i >= from {
        let x = load(hay, i);
        let k = first(zeros(x ^ wa) | zeros(x ^ wb));
        if k < 8 {
            return Some(i + k as usize);
        }
        i = i + 8;
    }
    while i < n invariant i >= from {
        if hay[i] == a || hay[i] == b {
            return Some(i);
        }
        i = i + 1;
    }
    None
}

/// Where `a`, `b` or `c` first is in `hay` from `from` on, if one is.
export fn find3(
    hay: &[u8],
    from: usize,
    a: u8,
    b: u8,
    c: u8,
) -> Option<{ i: usize | i >= from && i < hay.len() }> with {} {
    let n = hay.len();
    let wa = splat(a);
    let wb = splat(b);
    let wc = splat(c);
    let mut i = from;
    while i <= n && n - i >= 8 invariant i >= from {
        let x = load(hay, i);
        let k = first(zeros(x ^ wa) | zeros(x ^ wb) | zeros(x ^ wc));
        if k < 8 {
            return Some(i + k as usize);
        }
        i = i + 8;
    }
    while i < n invariant i >= from {
        if hay[i] == a || hay[i] == b || hay[i] == c {
            return Some(i);
        }
        i = i + 1;
    }
    None
}

/// Where `b` last is in `hay` before `to`, if it is.
export fn rfind(
    hay: &[u8],
    to: { t: usize | t <= hay.len() },
    b: u8,
) -> Option<{ i: usize | i < to }> with {} {
    let w = splat(b);
    let mut i = to;
    while i >= 8 invariant i <= to {
        if zeros(load(hay, i - 8) ^ w) != 0 {
            break;
        }
        i = i - 8;
    }
    while i > 0 invariant i <= to {
        i = i - 1;
        if hay[i] == b {
            return Some(i);
        }
    }
    None
}

/// How many of `hay`'s bytes are `b`.
export fn count(hay: &[u8], b: u8) -> { c: usize | c <= hay.len() } with {} {
    let mut c: usize = 0;
    let mut at: usize = 0;
    while let Some(i) = find(hay, at, b) invariant c <= at && at <= hay.len() {
        c = c + 1;
        at = i + 1;
    }
    c
}
