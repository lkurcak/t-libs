//! Uses `memchr` as a dependent would. Each is compared with a loop that
//! looks at every byte, on slices of every length up to 100 and from every
//! place, so that each path, eight at a time and one at a time, is taken.

use alloc::list::List;
use core::num::{wrapping_add, wrapping_mul};

/// Where the first byte `f` says is in `hay` from `from` on: one at a time.
fn slow(hay: &[u8], from: usize, f: fn(u8) -> bool) -> Option<usize> {
    let mut i = from;
    while i < hay.len() {
        if f(hay[i]) {
            return Some(i);
        }
        i = i + 1;
    }
    None
}

/// Where `b` last is before `to`: one at a time.
fn slow_last(hay: &[u8], to: { t: usize | t <= hay.len() }, b: u8) -> Option<usize> {
    let mut i = to;
    while i > 0 invariant i <= to {
        i = i - 1;
        if hay[i] == b {
            return Some(i);
        }
    }
    None
}

fn is_a(b: u8) -> bool { b == b'a' }

fn is_ab(b: u8) -> bool { b == b'a' || b == b'b' }

fn is_abc(b: u8) -> bool { b == b'a' || b == b'b' || b == b'c' }

/// `n` bytes, few of them `a`, `b` or `c`, from `seed`: the rest from all
/// 256, 0 and 0x80 too, which the arithmetic must not mistake.
fn bytes(n: usize, seed: u64, sparse: u64) -> List<u8> {
    let mut out = List::new();
    let mut s = seed;
    let mut i: usize = 0;
    while i < n {
        s = wrapping_add(wrapping_mul(s, 6364136223846793005), 1442695040888963407);
        let r = s >> 33;
        let b: u8 = if r % sparse == 0 {
            b'a' + (r / sparse % 3) as u8
        } else {
            ((r >> 8) & 0xFF) as u8
        };
        out.push(b);
        i = i + 1;
    }
    out
}

fn same(hay: &[u8]) {
    let mut from: usize = 0;
    while from <= hay.len() + 1 {
        assert_eq(&memchr::find(hay, from, b'a'), &slow(hay, from, is_a));
        assert_eq(&memchr::find2(hay, from, b'a', b'b'), &slow(hay, from, is_ab));
        assert_eq(&memchr::find3(hay, from, b'a', b'b', b'c'), &slow(hay, from, is_abc));
        if from <= hay.len() {
            assert_eq(&memchr::rfind(hay, from, b'a'), &slow_last(hay, from, b'a'));
        }
        from = from + 1;
    }
    let mut n: usize = 0;
    for b in hay.iter() {
        if *b == b'a' {
            n = n + 1;
        }
    }
    assert_eq(&memchr::count(hay, b'a'), &n);
}

#[test]
fn as_one_at_a_time() {
    let mut n: usize = 0;
    while n <= 100 {
        let mut seed: u64 = 0;
        while seed < 4 {
            same(bytes(n, seed, 2).as_slice());
            same(bytes(n, seed, 9).as_slice());
            same(bytes(n, seed, 61).as_slice());
            seed = seed + 1;
        }
        n = n + 1;
    }
}

/// Bytes next to the one looked for, whose bits differ from it by one, and
/// 0x80 beside 0x00: the carries of the arithmetic.
#[test]
fn neighbors() {
    let hay = [0x80u8, 0x00, 0x7F, 0xFF, 0x01, 0x81, 0x80, 0x00, 0x60, 0x61, 0xE1, 0x21, 0x41];
    assert_eq(&memchr::find(hay.as_slice(), 0, 0x00), &Some(1));
    assert_eq(&memchr::find(hay.as_slice(), 2, 0x00), &Some(7));
    assert_eq(&memchr::find(hay.as_slice(), 0, 0x61), &Some(9));
    assert_eq(&memchr::find(hay.as_slice(), 0, 0xFF), &Some(3));
    assert_eq(&memchr::find(hay.as_slice(), 0, 0x41), &Some(12));
    assert_eq(&memchr::find(hay.as_slice(), 0, 0x40), &None);
    assert_eq(&memchr::rfind(hay.as_slice(), 13, 0x80), &Some(6));
    assert_eq(&memchr::rfind(hay.as_slice(), 6, 0x80), &Some(0));
    assert_eq(&memchr::find2(hay.as_slice(), 0, 0x41, 0xE1), &Some(10));
    assert_eq(&memchr::find3(hay.as_slice(), 0, 0x41, 0x21, 0x60), &Some(8));
}
