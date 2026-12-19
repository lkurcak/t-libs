#!/usr/bin/env python3
"""Compares where regexes first match with Rust's `regex` and Python's `re`,
on random patterns and haystacks.

Each pattern is made as a tree and written three ways: in this library's
syntax, for Rust's `regex::bytes` and for Python's `re`. Rust's is the one
that must agree: its syntax is what this library's follows, and its NFA is
built as this one is. For it, each class is written out as the chars it
holds, so that letters other than ASCII's have one case, as here. Python's
backtracking takes a loop whose body matched nothing as the loop's end,
which an automaton doesn't, and its `\\B` doesn't match an empty string: what
differs from it is counted, and the first few shown, but fails nothing.

    cargo build --release --manifest-path oracle/Cargo.toml
    differential.py [CASES] [SEED]

with `t` on PATH.
"""

import os
import random
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE = os.path.join(HERE, "oracle", "target", "release", "oracle")
# Chars of haystacks and literals: few, so that patterns match often, with
# some of each length of UTF-8, and some that are special. `ō`'s UTF-8 and
# `é`'s differ in both bytes, and `Í` is the first of one and the second of
# the other: a class of `é` and `ō` isn't a byte of one set, then one of
# another, as `[éÉ]` is.
CHARS = list("abcAB_1 .-") + ["é", "É", "ō", "Í", "€", "😀"]
# Bytes that aren't UTF-8, put in some haystacks for Rust alone.
BAD = [b"\xff", b"\x80", b"\xc3", b"\xed\xa0\x80"]
META = set("\\.[](){}|*+?^$")
MAX = 0x10FFFF


def lit(c):
    return "\\" + c if c in META or c == "-" else c


def in_class(c):
    return "\\" + c if c in "\\[]^-" else c


def fold(cs):
    """ASCII's letters in either case, as this library folds."""
    out = set(cs)
    for c in cs:
        if 0x41 <= c <= 0x5A or 0x61 <= c <= 0x7A:
            out.add(c ^ 0x20)
    return out


def rust_class(spans):
    """A Rust class of the code points in `spans`, sorted ranges."""
    if not spans:
        return "[^\\x{0}-\\x{10FFFF}]"
    body = "".join(
        f"\\x{{{lo:X}}}" + (f"-\\x{{{hi:X}}}" if hi > lo else "") for lo, hi in spans
    )
    return "[" + body + "]"


def spans_of(cs):
    spans = []
    for c in sorted(cs):
        if spans and spans[-1][1] + 1 == c:
            spans[-1][1] = c
        else:
            spans.append([c, c])
    return spans


def negate(spans):
    out, nxt = [], 0
    for lo, hi in spans:
        if lo > nxt:
            out.append([nxt, lo - 1])
        nxt = hi + 1
    if nxt <= MAX:
        out.append([nxt, MAX])
    return out


def class_of(items, neg, ci):
    """`items` are (lo, hi) code points: Rust's class for them."""
    cs = set()
    for lo, hi in items:
        cs.update(range(lo, hi + 1))
    if ci:
        cs = fold(cs)
    spans = spans_of(cs)
    return rust_class(negate(spans) if neg else spans)


def gen(r, depth, ci):
    """A pattern: (ours, Rust's, Python's)."""
    k = r.random()
    if depth > 3 or k < 0.3:
        x = r.random()
        if x < 0.55:
            c = r.choice(CHARS)
            if ci and c.isascii() and c.isalpha():
                rust = "[" + c.lower() + c.upper() + "]"
            else:
                rust = lit(c)
            return (lit(c), rust, lit(c))
        if x < 0.65:
            return (".", ".", ".")
        if x < 0.75:
            e = r.choice("dwsDWS")
            sets = {"d": "0-9", "w": "0-9A-Za-z_", "s": "\\t-\\r "}
            rust = "[" + ("^" if e.isupper() else "") + sets[e.lower()] + "]"
            return ("\\" + e, rust, "\\" + e)
        if x < 0.85:
            items, text = [], ""
            for _ in range(r.randint(1, 3)):
                c = r.choice(CHARS)
                if r.random() < 0.3:
                    d = r.choice(CHARS)
                    lo, hi = min(c, d), max(c, d)
                    items.append((ord(lo), ord(hi)))
                    text += in_class(lo) + "-" + in_class(hi)
                else:
                    items.append((ord(c), ord(c)))
                    text += in_class(c)
            neg = r.random() < 0.3
            ours = "[" + ("^" if neg else "") + text + "]"
            return (ours, class_of(items, neg, ci), ours)
        if x < 0.90:
            return ("[[:alpha:]]", "[A-Za-z]", "[A-Za-z]")
        e = r.choice(["^", "$", "\\b", "\\B"])
        rust = {"\\b": "(?-u:\\b)", "\\B": "(?-u:\\B)"}.get(e, e)
        return (e, rust, "\\Z" if e == "$" else e)
    if k < 0.55:
        parts = [gen(r, depth + 1, ci) for _ in range(r.randint(2, 3))]
        return tuple("".join(p[i] for p in parts) for i in range(3))
    if k < 0.7:
        parts = [gen(r, depth + 1, ci) for _ in range(r.randint(2, 3))]
        if r.random() < 0.15:
            parts.append(("", "", ""))
        r.shuffle(parts)
        return tuple("(?:" + "|".join(p[i] for p in parts) + ")" for i in range(3))
    if k < 0.8:
        on = r.random() < 0.5
        a, b, c = gen(r, depth + 1, on)
        flag = "i" if on else "-i"
        return ("(?" + flag + ":" + a + ")", "(?:" + b + ")", "(?" + flag + ":" + c + ")")
    q = r.choice(["*", "+", "?", "{2}", "{1,}", "{0,2}", "{1,3}"])
    if r.random() < 0.3:
        q += "?"
    return tuple("(?:" + p + ")" + q for p in gen(r, depth + 1, ci))


def python(pattern, hay, ci):
    try:
        f = re.ASCII | (re.IGNORECASE if ci else 0)
        m = re.compile(pattern, f).search(hay)
    except re.error:
        return "error"
    if m is None:
        return "none"
    return f"{len(hay[: m.start()].encode())} {len(hay[: m.end()].encode())}"


def run(cmd, cases, which):
    lines = "".join(
        f"{c[which].encode().hex()} {c[3].hex()} {c[4]} {c[6]}\n" for c in cases
    )
    out = subprocess.run(cmd, input=lines.encode(), capture_output=True, check=True)
    return out.stdout.decode().splitlines()


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    r = random.Random(seed)
    cases = []
    for _ in range(n):
        ci = r.random() < 0.2
        ours, rust, py = gen(r, 0, ci)
        # Some long, for what's looked for eight bytes at a time.
        longest = 80 if r.random() < 0.25 else 12
        hay = "".join(r.choice(CHARS) for _ in range(r.randint(0, longest)))
        raw = hay.encode()
        # Python's backtracking can take years on a long one.
        utf8 = len(hay) <= 12
        if r.random() < 0.2:
            at = r.randint(0, len(raw))
            raw = raw[:at] + r.choice(BAD) + raw[at:]
            utf8 = False
        # From the start, mostly: Python's is compared only there.
        at = r.randint(0, len(raw)) if r.random() < 0.3 else 0
        if at:
            utf8 = False
        cases.append((ours, rust, py, raw, "i" if ci else "-", hay if utf8 else None, at))
    got = run(["t", os.path.join(HERE, "main.t")], cases, 0)
    # Rust's is case-sensitive, its classes written out.
    rust = run([ORACLE], [(c[1], 0, 0, c[3], "-", None, c[6]) for c in cases], 0)
    bad = differ = 0
    for c, g, want in zip(cases, got, rust):
        if g != want:
            bad += 1
            if bad <= 20:
                print(f"{c[0]!r} on {c[3]!r} ({c[4]}) from {c[6]}: got {g}, Rust {want} for {c[1]!r}")
        if c[5] is not None:
            p = python(c[2], c[5], c[4] == "i")
            if g != p:
                differ += 1
                if differ <= 5:
                    print(f"  Python: {c[0]!r} on {c[5]!r} ({c[4]}): got {g}, Python {p}")
    print(f"{len(cases)} cases: {bad} differ from Rust, {differ} from Python")
    sys.exit(1 if bad else 0)


main()
