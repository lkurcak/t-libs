//! Uses the regexes as a dependent would: only what they export. `t test
//! tests/lib.t` runs each test.

use alloc::list::List;
use alloc::string::String;
use core::fmt::Write;
use core::num::{wrapping_add, wrapping_mul};
use regex::{Cache, Kind, Match, Options, Regex};

/// Where `pattern` first matches `hay`, as `(start, end)`, or `None`: as
/// the VM finds, and a cache's lazy DFA must too.
fn find(pattern: &str, hay: &str) -> Option<(usize, usize)> {
    let re = Regex::new(pattern).unwrap();
    let found = re.find(hay.as_bytes());
    let mut cache = Cache::new();
    assert_eq(&cache.find_at(&re, hay.as_bytes(), 0), &found);
    assert_eq(&cache.is_match(&re, hay.as_bytes()), &found.is_some());
    assert_eq(&re.is_match(hay.as_bytes()), &found.is_some());
    match found {
        Some(m) => Some((m.start, m.end)),
        None => None,
    }
}

/// What's wrong with `pattern`, and where.
fn error(pattern: &str) -> (Kind, usize) {
    match Regex::new(pattern) {
        Ok(_) => panic("it compiled"),
        Err(e) => (e.kind(), e.at()),
    }
}

/// Chars, one after another, and none.
#[test]
fn literals() {
    assert_eq(&find("abc", "xxabcxx"), &Some((2, 5)));
    assert_eq(&find("abc", "ab"), &None);
    assert_eq(&find("", "abc"), &Some((0, 0)));
    assert_eq(&find("", ""), &Some((0, 0)));
    assert_eq(&find("a", ""), &None);
    // The leftmost, though another is longer.
    assert_eq(&find("ab|abcd", "xabcd"), &Some((1, 3)));
}

/// `.`, `*`, `+`, `?`: as many as can be, or as few.
#[test]
fn repeats() {
    assert_eq(&find("a*", "aaab"), &Some((0, 3)));
    assert_eq(&find("a*", "baaa"), &Some((0, 0)));
    assert_eq(&find("a+", "baaa"), &Some((1, 4)));
    assert_eq(&find("ba?", "baa"), &Some((0, 2)));
    assert_eq(&find("a*?", "aaa"), &Some((0, 0)));
    assert_eq(&find("a+?", "aaa"), &Some((0, 1)));
    assert_eq(&find("a??b", "ab"), &Some((0, 2)));
    assert_eq(&find("<.*>", "<a> <b>"), &Some((0, 7)));
    assert_eq(&find("<.*?>", "<a> <b>"), &Some((0, 3)));
    // A loop whose body can be empty still ends.
    assert_eq(&find("(a*)*", "aab"), &Some((0, 2)));
    assert_eq(&find("(a*)+b", "aab"), &Some((0, 3)));
    assert_eq(&find("(|a)*", "aa"), &Some((0, 0)));
    assert_eq(&find("(a|)*", "aa"), &Some((0, 2)));
}

/// Counts: `{m}`, `{m,}`, `{m,n}`, and as few as can be.
#[test]
fn counts() {
    assert_eq(&find("a{3}", "aaaa"), &Some((0, 3)));
    assert_eq(&find("a{2,}", "aaaa"), &Some((0, 4)));
    assert_eq(&find("a{2,3}", "aaaa"), &Some((0, 3)));
    assert_eq(&find("a{2,3}?", "aaaa"), &Some((0, 2)));
    assert_eq(&find("a{0}b", "ab"), &Some((1, 2)));
    assert_eq(&find("a{3}", "aa"), &None);
    assert_eq(&find("(ab){2}", "abababab"), &Some((0, 4)));
    assert_eq(&find("x{1000}", "x"), &None);
}

/// Alternatives, groups and the order they're preferred in.
#[test]
fn alternatives() {
    assert_eq(&find("cat|dog", "hotdog"), &Some((3, 6)));
    assert_eq(&find("a(b|c)d", "acd"), &Some((0, 3)));
    assert_eq(&find("(?:ab)+", "ababa"), &Some((0, 4)));
    assert_eq(&find("a|ab", "ab"), &Some((0, 1)));
    assert_eq(&find("ab|a", "ab"), &Some((0, 2)));
    assert_eq(&find("(a|ab)(c|bcd)", "abcd"), &Some((0, 4)));
    assert_eq(&find("a|", "b"), &Some((0, 0)));
    assert_eq(&find("|a", "a"), &Some((0, 0)));
}

/// Classes, ranges, negation and POSIX's.
#[test]
fn classes() {
    assert_eq(&find("[abc]+", "xxbcaz"), &Some((2, 5)));
    assert_eq(&find("[a-c]+", "xxbcaz"), &Some((2, 5)));
    assert_eq(&find("[^a-c]+", "abxyzc"), &Some((2, 5)));
    assert_eq(&find("[]a]+", "x]a]"), &Some((1, 4)));
    assert_eq(&find("[^]]+", "]ab]"), &Some((1, 3)));
    assert_eq(&find("[a-]+", "x-a-"), &Some((1, 4)));
    assert_eq(&find("[-a]+", "x-a-"), &Some((1, 4)));
    assert_eq(&find("[\\]\\[]+", "x[]"), &Some((1, 3)));
    assert_eq(&find("[\\d.]+", "v1.25;"), &Some((1, 5)));
    assert_eq(&find("[[:alpha:]]+", "12ab3"), &Some((2, 4)));
    assert_eq(&find("[[:^alpha:]]+", "ab12c"), &Some((2, 4)));
    assert_eq(&find("[[:digit:][:upper:]]+", "abA1Bc"), &Some((2, 5)));
    assert_eq(&find("[[:punct:]]", "ab,c"), &Some((2, 3)));
    assert_eq(&find("[[:xdigit:]]+", "xyzBEEFg"), &Some((3, 7)));
}

/// `\d`, `\s`, `\w` and the classes they're not.
#[test]
fn escapes() {
    assert_eq(&find("\\d+", "ab123c"), &Some((2, 5)));
    assert_eq(&find("\\D+", "12ab3"), &Some((2, 4)));
    assert_eq(&find("\\s+", "a \t\nb"), &Some((1, 4)));
    assert_eq(&find("\\S+", "  ab "), &Some((2, 4)));
    assert_eq(&find("\\w+", "  a_1 "), &Some((2, 5)));
    assert_eq(&find("\\W+", "ab, c"), &Some((2, 4)));
    assert_eq(&find("a\\.b", "axb a.b"), &Some((4, 7)));
    assert_eq(&find("\\(\\)", "f()"), &Some((1, 3)));
    assert_eq(&find("\\x41\\u0042\\x{43}", "ABC"), &Some((0, 3)));
    assert_eq(&find("\\t", "a\tb"), &Some((1, 2)));
    assert_eq(&find("a\\-b\\/c", "a-b/c"), &Some((0, 5)));
}

/// `^`, `$`, `\b` and `\B`.
#[test]
fn places() {
    assert_eq(&find("^a", "aa"), &Some((0, 1)));
    assert_eq(&find("^a", "ba"), &None);
    assert_eq(&find("a$", "aa"), &Some((1, 2)));
    assert_eq(&find("a$", "ab"), &None);
    assert_eq(&find("^$", ""), &Some((0, 0)));
    assert_eq(&find("^$", "a"), &None);
    assert_eq(&find("\\bfoo\\b", "foobar foo"), &Some((7, 10)));
    assert_eq(&find("\\Boo\\B", "foo fooo"), &Some((5, 7)));
    assert_eq(&find("\\b", ""), &None);
    assert_eq(&find("\\B", ""), &Some((0, 0)));
    assert_eq(&find("x*\\b", "ab"), &Some((0, 0)));
}

/// `(?i)` and `Options`: ASCII's letters in either case.
#[test]
fn ignore_case() {
    assert_eq(&find("(?i)hello", "Say HeLLo"), &Some((4, 9)));
    assert_eq(&find("(?i)[a-c]+", "xAbCd"), &Some((1, 4)));
    assert_eq(&find("(?i)[^a]+", "aAbB"), &Some((2, 4)));
    assert_eq(&find("a(?i)b", "aB"), &Some((0, 2)));
    assert_eq(&find("a(?i)b", "AB"), &None);
    assert_eq(&find("(?i:a)b", "Ab"), &Some((0, 2)));
    assert_eq(&find("(?i:a)b", "AB"), &None);
    assert_eq(&find("(?i)a(?-i)b", "Ab"), &Some((0, 2)));
    assert_eq(&find("(?i)a(?-i)b", "AB"), &None);
    // Letters other than ASCII's have one case.
    assert_eq(&find("(?i)é", "É"), &None);
    let re = Regex::with_options("rust", Options { ignore_case: true }).unwrap();
    assert(re.is_match(b"RUST"));
}

/// A char of the pattern, `.` and a class match a char's UTF-8, of
/// every length, and no byte that isn't in one.
#[test]
fn utf8() {
    assert_eq(&find("é", "café"), &Some((3, 5)));
    assert_eq(&find(".", "€"), &Some((0, 3)));
    assert_eq(&find("^.$", "😀"), &Some((0, 4)));
    assert_eq(&find("^.$", "ab"), &None);
    assert_eq(&find("[à-ÿ]+", "voilà ça"), &Some((4, 6)));
    assert_eq(&find("[^a]", "aé"), &Some((1, 3)));
    assert_eq(&find("[\\x{1F600}-\\x{1F64F}]", "hi 😀"), &Some((3, 7)));
    assert_eq(&find("\\W", "aé"), &Some((1, 3)));
    let re = Regex::new("a.b").unwrap();
    // A byte that starts no char, one that's cut short, and one of a
    // surrogate's UTF-8, which isn't a char.
    assert(re.find(b"a\xFFb").is_none());
    assert(re.find(b"a\xC3b").is_none());
    assert(re.find(b"a\xED\xA0\x80b").is_none());
    assert(re.is_match(b"a\xC3\xA9b"));
    // A class of every char takes none of those either.
    let any = Regex::new("^[\\x00-\\x{10FFFF}]+$").unwrap();
    assert(any.is_match("aé€😀".as_bytes()));
    assert(!any.is_match(b"\xF4\x90\x80\x80"));
    assert(!any.is_match(b"\xC0\x80"));
    // A literal still finds its bytes among those that aren't UTF-8.
    let lit = Regex::new("b").unwrap();
    assert_eq(&lit.find(b"\xFF\xFEb").unwrap().start, &2);
}

/// `find_at` starts later, but sees what's before for `\b`; a cache
/// gives what a new one does, regex after regex.
#[test]
fn find_at_and_caches() {
    let re = Regex::new("\\bab").unwrap();
    let hay = b"ab xab ab";
    assert_eq(&re.find_at(hay, 1), &Some(Match { start: 7, end: 9 }));
    assert_eq(&re.find_at(hay, 9), &None);
    let re2 = Regex::new("x(a|b)*").unwrap();
    let mut cache = Cache::new();
    assert_eq(&cache.find_at(&re, hay, 0), &Some(Match { start: 0, end: 2 }));
    assert_eq(&cache.find_at(&re2, hay, 0), &Some(Match { start: 3, end: 6 }));
    assert_eq(&cache.find_at(&re, hay, 3), &Some(Match { start: 7, end: 9 }));
    assert(cache.is_match(&re2, b"zzx"));
    assert(!cache.is_match(&re2, b"zzz"));
    // Two regexes whose programs are as long, one after the other.
    let ab = Regex::new("a+b").unwrap();
    let ba = Regex::new("b+a").unwrap();
    let mut cache = Cache::new();
    let mut i: u32 = 0;
    while i < 2 {
        assert_eq(&cache.find_at(&ab, b"bbaab", 0), &Some(Match { start: 2, end: 5 }));
        assert_eq(&cache.find_at(&ba, b"bbaab", 0), &Some(Match { start: 0, end: 3 }));
        assert(!cache.is_match(&ab, b"bbaa"));
        assert(cache.is_match(&ba, b"bbaa"));
        i = i + 1;
    }
}

/// A cache too small for the states a search makes empties them and goes
/// on, or gives up and has the VM search: either way it finds what the VM
/// does, from every place, in a new cache and in one kept.
#[test]
fn small_caches() {
    let patterns = [
        "[ab]*a[ab]{3}",
        "a[ab]{4}b",
        "\\ba[ab]{2}\\b",
        "(?:a|ab)(?:c|bcd)?[ab]{2}$",
        "[ab]{3}\\B",
    ];
    let sizes = [0, 512, 2048, 8192];
    let mut x: u64 = 7;
    for p in patterns.iter() {
        let re = Regex::new(*p).unwrap();
        for size in sizes.iter() {
            let mut kept = Cache::with_capacity(*size);
            let mut round: u32 = 0;
            while round < 4 {
                let mut hay: List<u8> = List::new();
                let mut i: u32 = 0;
                while i < 300 {
                    x = wrapping_add(wrapping_mul(x, 6364136223846793005), 1442695040888963407);
                    let k = (x >> 61) as usize % 8;
                    hay.push(if k < 3 {
                        b'a'
                    } else if k < 6 {
                        b'b'
                    } else if k == 6 {
                        b' '
                    } else {
                        b'c'
                    });
                    i = i + 1;
                }
                let hay = hay.as_slice();
                let mut at: usize = 0;
                while at <= hay.len() {
                    let found = re.find_at(hay, at);
                    assert_eq(&Cache::with_capacity(*size).find_at(&re, hay, at), &found);
                    assert_eq(&kept.find_at(&re, hay, at), &found);
                    // Whether it matches is the forward search's alone.
                    let rest = hay.slice(at..hay.len());
                    let matches = re.is_match(rest);
                    assert_eq(&Cache::with_capacity(*size).is_match(&re, rest), &matches);
                    assert_eq(&kept.is_match(&re, rest), &matches);
                    at = at + 1;
                }
                round = round + 1;
            }
        }
    }
    // A cache emptied in one search, then used for another from the start:
    // of every size from one that's emptied at once to one that never is.
    let re = Regex::new("[ab]*a[ab]{3}").unwrap();
    let mut long: List<u8> = List::new();
    let mut i: u32 = 0;
    while i < 2000 {
        x = wrapping_add(wrapping_mul(x, 6364136223846793005), 1442695040888963407);
        long.push(if x >> 63 == 0 { b'a' } else { b'b' });
        i = i + 1;
    }
    let long = long.as_slice();
    let short = ["bbb", "abbb", "ab", "bab", "aaaa", "b"];
    let mut size: usize = 256;
    while size <= 16384 {
        let mut kept = Cache::with_capacity(size);
        assert_eq(&kept.find_at(&re, long, 0), &re.find(long));
        for s in short.iter() {
            let hay = s.as_bytes();
            assert_eq(&kept.is_match(&re, hay), &re.is_match(hay));
            assert_eq(&kept.find_at(&re, hay, 0), &re.find(hay));
        }
        size = size + 256;
    }
}

/// What the README and the package's docs say.
#[test]
fn readme() {
    let re = Regex::new("fn [a-z_]+\\(").unwrap();
    assert_eq(&re.find(b"pub fn main() {}"), &Some(Match { start: 4, end: 12 }));
    assert(!re.is_match(b"let x = 1;"));
    let mut cache = Cache::new();
    assert_eq(&cache.find_at(&re, b"fn a() fn b()", 5), &Some(Match { start: 7, end: 12 }));
}

/// Every match, one after another, as a grep colors them.
#[test]
fn every_match() {
    let re = Regex::new("[0-9]+").unwrap();
    let hay = b"a1 b22 c333";
    let mut at: usize = 0;
    let mut found: List<usize> = List::new();
    while let Some(m) = re.find_at(hay, at) invariant at <= hay.len() {
        found.push(m.start);
        found.push(m.end);
        at = m.end;
    }
    assert_eq(found.as_slice(), [1, 2, 4, 6, 8, 11].as_slice());
}

/// A pattern with literals, which are looked for before the VM is run:
/// in long haystacks, past what's looked at eight bytes at a time, and
/// where the bytes of a class's chars are of more than one set.
#[test]
fn literals_first() {
    let long = "0123456789 0123456789 0123456789 0123456789 PM_RESUME";
    assert_eq(&find("PM_RESUME", long), &Some((44, 53)));
    assert_eq(&find("PM_RESUMED", long), &None);
    assert_eq(&find("(?i)pm_resume", long), &Some((44, 53)));
    assert_eq(
        &find("(?i)pm_Resume", "0123456789 0123456789 0123456789 pm_rEsUmE"),
        &Some((33, 42)),
    );
    // A run inside, which every match holds: the match starts before it.
    assert_eq(&find("[A-Z]+_RESUME", long), &Some((44, 53)));
    assert_eq(
        &find("[A-Z]+_RESUME", "x_RESUME 0123456789 0123456789 0123456789 AB_RESUME"),
        &Some((42, 51)),
    );
    assert_eq(&find("[A-Z]+_RESUME", "x_RESUME 0123456789 0123456789 0123456789 ab_RESUME"), &None);
    // A run that starts every match, with more after it.
    assert_eq(
        &find("fn [a-z_]+\\(", "fn 0123456789 0123456789 0123456789 fn main()"),
        &Some((36, 44)),
    );
    // Alternatives, the leftmost, then the one the pattern prefers.
    assert_eq(
        &find("Refine|Checker|Walk", "0123456789 0123456789 0123456789 Walk Checker"),
        &Some((33, 37)),
    );
    assert_eq(&find("Ref|Refine", "0123456789 0123456789 0123456789 Refine"), &Some((33, 36)));
    assert_eq(&find("Refine|Ref", "0123456789 0123456789 0123456789 Refine"), &Some((33, 39)));
    assert_eq(&find("bcd|abc", "0123456789 0123456789 0123456789 abcd"), &Some((33, 36)));
    // A place before or after a literal still has to hold.
    assert_eq(&find("\\bfoo", "0123456789 0123456789 0123456789 xfoo foo"), &Some((38, 41)));
    assert_eq(&find("^abc", "0123456789 0123456789 0123456789 abc"), &None);
    assert_eq(&find("a\\bb", "0123456789 0123456789 0123456789 ab a b"), &None);
    // `[é-ō]` is `\xC3` then `\xA9` to `\xBF`, or `\xC4` then any
    // continuation byte, or `\xC5` then `\x80` to `\x8D`: `Í`, `\xC3\x8D`,
    // has a byte of each place's bytes, and isn't one of its chars.
    assert_eq(&find("[é-ō]", "0123456789 0123456789 0123456789 Í"), &None);
    assert_eq(&find("[é-ō]", "0123456789 0123456789 0123456789 Í ő ō"), &Some((39, 41)));
    assert_eq(&find("[éō]x", "0123456789 0123456789 0123456789 Íx ōx"), &Some((37, 40)));
    let re = Regex::new("PM_RESUME").unwrap();
    assert_eq(&re.find_at(long.as_bytes(), 45), &None);
    assert(!re.is_match(b"PM_RESUM"));
}

/// Where a match can be is found by its literals, or the bytes it starts
/// with: no match ends before it.
#[test]
fn candidates() {
    let hay = b"one\ntwo PM_RESUME\nthree";
    let re = Regex::new("PM_RESUME").unwrap();
    assert_eq(&re.candidate(hay, 0), &Some(8));
    assert_eq(&re.candidate(hay, 9), &None);
    let re = Regex::new("[A-Z]+_RESUME").unwrap();
    assert_eq(&re.candidate(hay, 0), &Some(10));
    let re = Regex::new("[0-9]+").unwrap();
    assert_eq(&re.candidate(b"ab 12", 0), &Some(3));
    assert_eq(&re.candidate(b"ab cd", 0), &None);
    // One that can be empty matches anywhere.
    let re = Regex::new("x*").unwrap();
    assert_eq(&re.candidate(b"ab", 1), &Some(1));
}

/// Patterns that are wrong, and where.
#[test]
fn errors() {
    assert_eq(&error("(ab"), &(Kind::UnclosedGroup, 0));
    assert_eq(&error("a(b(c)"), &(Kind::UnclosedGroup, 1));
    assert_eq(&error("ab)"), &(Kind::UnopenedGroup, 2));
    assert_eq(&error("[ab"), &(Kind::UnclosedClass, 0));
    assert_eq(&error("[a-"), &(Kind::UnclosedClass, 0));
    assert_eq(&error("[z-a]"), &(Kind::BadRange, 1));
    assert_eq(&error("[a-\\d]"), &(Kind::BadRange, 3));
    assert_eq(&error("[[:alpah:]]"), &(Kind::BadClass, 1));
    assert_eq(&error("[a[b]]"), &(Kind::BadClass, 2));
    assert_eq(&error("*a"), &(Kind::NothingToRepeat, 0));
    assert_eq(&error("a|*"), &(Kind::NothingToRepeat, 2));
    assert_eq(&error("a**"), &(Kind::NothingToRepeat, 2));
    assert_eq(&error("a{2}{3}"), &(Kind::NothingToRepeat, 4));
    assert_eq(&error("a{"), &(Kind::BadCount, 1));
    assert_eq(&error("a{x}"), &(Kind::BadCount, 1));
    assert_eq(&error("a{3,2}"), &(Kind::BadCount, 1));
    assert_eq(&error("a{1001}"), &(Kind::CountTooBig, 1));
    assert_eq(&error("a\\"), &(Kind::BadEscape, 1));
    assert_eq(&error("\\q"), &(Kind::BadEscape, 0));
    assert_eq(&error("\\x{110000}"), &(Kind::BadEscape, 0));
    assert_eq(&error("\\x{D800}"), &(Kind::BadEscape, 0));
    assert_eq(&error("[\\b]"), &(Kind::BadEscape, 1));
    assert_eq(&error("(?x)a"), &(Kind::BadFlag, 2));
    assert_eq(&error("(a{1000}){1000}"), &(Kind::TooBig, 0));
    assert_eq(&error("é)"), &(Kind::UnopenedGroup, 2));
    let mut deep = String::new();
    let mut i: u32 = 0;
    while i < 300 {
        deep.push('(');
        i = i + 1;
    }
    assert_eq(&error(deep.as_str()), &(Kind::TooDeep, 250));
}

/// An error says what's wrong, and where.
#[test]
fn error_messages() {
    let Err(e) = Regex::new("a{3,2}") else { panic("it compiled") };
    let mut s = String::new();
    let _ = s.put(&e);
    assert_eq(s.as_str(), "a count that isn't `{m}`, `{m,}` or `{m,n}` with `m` <= `n` at byte 1");
}
