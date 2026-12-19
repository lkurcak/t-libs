//! Reads cases, a line each, `PATTERN HAYSTACK FLAGS AT`, the first two in
//! hexadecimal, and writes where each pattern first matches from `AT` on,
//! `START END`, or `none`, or `error`: what `differential.py` compares with
//! Rust's regex and Python's `re`. A `Cache`'s DFAs find each, and the VM
//! must find the same; `is_match` must say what `find` does, and no part
//! of the haystack that ends before `candidate` may match.

use alloc::list::List;
use alloc::string::String;
use regex::{Cache, Options, Regex};

fn main(os: std::Os) -> Result<(), std::io::Error> {
    let mut input = os.stdin;
    let mut out = os.stdout;
    let mut text = String::new();
    input.read_to_string(&mut text)?;
    let mut cache = Cache::new();
    for line in text.as_str().lines() {
        let mut fields = line.split(' ');
        let pattern = unhex(fields.next().unwrap_or(""));
        let hay = unhex(fields.next().unwrap_or(""));
        let flags = fields.next().unwrap_or("");
        let at: usize = fields.next().unwrap_or("0").parse().unwrap_or(0);
        let Some(p) = core::str::from_utf8(pattern.as_slice()) else {
            out.line("error")?;
            continue;
        };
        let options = Options { ignore_case: flags == "i" };
        match Regex::with_options(p, options) {
            Err(_) => out.line("error")?,
            Ok(re) => {
                let hay = hay.as_slice();
                if at > hay.len() {
                    out.line("bad case")?;
                    continue;
                }
                let found = cache.find_at(&re, hay, at);
                if re.find_at(hay, at) != found {
                    out.line("the VM disagrees")?;
                    continue;
                }
                if at == 0 && cache.is_match(&re, hay) != found.is_some() {
                    out.line("is_match disagrees")?;
                    continue;
                }
                if !before_candidate(&re, &mut cache, hay, at) {
                    out.line("a match before the candidate")?;
                    continue;
                }
                match found {
                    Some(m) => out.line(&f"{m.start} {m.end}")?,
                    None => out.line("none")?,
                }
            },
        }
    }
    Ok(())
}

/// Whether no part of `hay` from `at` on that ends before where
/// `re.candidate` says, searched as a haystack of its own, has a match, nor
/// any part from `at` on if it says `None`: each part of a short haystack,
/// and of a long one those that start at `at`, or end at the last place.
fn before_candidate(
    re: &Regex,
    cache: &mut Cache,
    hay: &[u8],
    at: { a: usize | a <= hay.len() },
) -> bool {
    let (end, last) = match re.candidate(hay, at) {
        Some(c) if c == at => return true,
        Some(c) => (c - 1, c - 1),
        None => (hay.len(), hay.len()),
    };
    let mut a = at;
    while a <= end {
        let mut b = a;
        while b <= end {
            let every = hay.len() <= 16;
            if (every || a == at || b == last) && cache.is_match(re, hay.slice(a..b)) {
                return false;
            }
            b = b + 1;
        }
        a = a + 1;
    }
    true
}

/// The bytes `s` spells in hexadecimal.
fn unhex(s: &str) -> List<u8> {
    let b = s.as_bytes();
    let mut out = List::new();
    let mut i: usize = 0;
    while i + 1 < b.len() {
        out.push(nibble(b[i]) * 16 + nibble(b[i + 1]));
        i = i + 2;
    }
    out
}

fn nibble(c: u8) -> u8 {
    if c >= b'a' { c - b'a' + 10 } else { c - b'0' }
}
