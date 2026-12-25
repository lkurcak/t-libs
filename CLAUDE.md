# t-libs

Libraries written in T (the repo was t-hashmap until 2026-11-07). Each package is
a directory with a `lib.t` (dependents name it by `subdirectory`, t
0.66.0+): the hash map in `hashmap/`, the grid in `grid/`, the graph in
`graph/` (its heap and queue are alloc's since t 0.139.0, when `heap/`
moved there), random numbers in `rand/` (core only), a terminal's keys and
other screen in `term/` (std), matrices of floats in `matrix/` and neural
networks in `nn/` (which depends on `matrix` and `rand` by path; t-mnist,
`~/repos/tooling/t-mnist`, trains them on MNIST, and t-maze's agent learns
by A2C on them, with `nn::optim::Adam` and `loss::policy_gradient`). An NVIDIA GPU, through CUDA's driver API, is in `cuda/` (`links = ["cuda"]`), which launches kernels written in T (`#[kernel]`) or PTX by hand,
and `nn`'s layers on it are in `nn_gpu/` (kernels of T's giving `nn`'s bits, which its tests
compare to the bit; t-mnist's `gpu/` trains on it). Regular expressions on bytes are in `regex/`, for
t-grep, T's grep (`~/repos/tooling/t-grep`, lkurcak/t-grep, whose README times it beside ripgrep),
and a byte's place in a slice, eight bytes at a time, in `memchr/`, which `regex` and t-grep use:
a change to `regex` runs
`regex/tests/differential/differential.py` before it merges, which builds Rust's
`regex` (`cargo build --release --manifest-path regex/tests/differential/oracle/Cargo.toml`)
and must find nothing that differs from it; one that changes how fast it searches is timed
with t-grep's `bench/run.py`, whose README says the numbers. Their tests need `libcuda` and a GPU (an RTX
5070 here), so `tests/run.sh` runs a package's tests only where the C libraries its `links`, or
its path dependencies', name are, and CI, which has none, only checks them. A change to how `nn`
adds anything changes `nn_gpu`'s kernels in the same change, and t-mnist's `ALGORITHM.md`, Rust
mirror and `tests/expected.txt` when it bumps its pin. `rand` and `term` came out of t-maze and
t-nonograms (`~/repos/games/`), which both use them; their
`tests/terminal.py` are what test `term::read` and `Screen` on a
pseudo-terminal. There's no workspace concept yet: `tests/run.sh` loops over
`*/lib.t`. The hash map is a library written in T, the language at `~/repos/tooling/t-lang`
(GitHub: lkurcak/t-lang). Like tcalc (`~/repos/tooling/tcalc`), its real
purpose is to find out what using T is like, here for a library: writing
an interface, separate checking, a user-implemented `Hash` trait, the
orphan rule, API evolution. tcalc depends on it, by git rev, for its
variables.

- `hashmap/lib.t` is the package's root (`Map`), `hashmap/hash.t` the
  `hash` module (`Hash`, `Hasher`, `Probe`).
- A code block in a doc comment is an example, which `t test hashmap/lib.t` runs, or only checks
  if its `main` takes the `Os`, as `cuda`'s does, which CI has no GPU for (t-lang's
  `docs/144-examples.md`). What isn't to be run is ```` ```text ````.
- `tests/run.sh` runs what CI runs, for every package; each package's
  `tests/lib.t` is a dependent package of `#[test]`s (`t test
  hashmap/tests/lib.t`).
- CI pins a `t` release (`t-version` + `t-sha256` in .github/workflows/t.yml, which calls forge's shared t-ci.yml); bump both
  after a t-lang release, from `gh release view vX.Y.Z -R lkurcak/t-lang
  --json assets`.
- `FRICTION.md` is the friction log: label entries gap / by design /
  unsure / works, with the code that hit them. It's evidence for t-lang
  steps, planned in t-lang, not here.
- `git` over ssh doesn't work in Claude's shell: push and fetch through
  `origin` with `-c url."https://github.com/".insteadOf=git@github.com:
  -c credential.helper='!gh auth git-credential'`.
