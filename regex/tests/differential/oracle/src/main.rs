// Reads `PATTERN HAYSTACK FLAGS AT` lines, the first two in hex, writes where Rust's regex
// first matches, as the T driver does.
use std::io::{BufRead, Write};

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
}

fn main() {
    let stdin = std::io::stdin();
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let mut f = line.split(' ');
        let p = String::from_utf8(unhex(f.next().unwrap_or(""))).unwrap();
        let hay = unhex(f.next().unwrap_or(""));
        let _flags = f.next();
        let at: usize = f.next().unwrap_or("0").parse().unwrap();
        match regex::bytes::RegexBuilder::new(&p).size_limit(1 << 30).build() {
            Err(_) => writeln!(out, "error").unwrap(),
            Ok(re) => match re.find_at(&hay, at) {
                Some(m) => writeln!(out, "{} {}", m.start(), m.end()).unwrap(),
                None => writeln!(out, "none").unwrap(),
            },
        }
    }
}
