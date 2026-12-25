# t-libs

Libraries for [T](https://github.com/lkurcak/t-lang). Each is a package in
a directory of its own, which a dependent names as its `subdirectory`.
There's a hash map in `hashmap/`, a grid in `grid/`, a directed graph in
`graph/`, random numbers in `rand/`, a
terminal's keys and other screen in `term/`, matrices of floats in
`matrix/`, neural networks in `nn/`, an NVIDIA GPU, through CUDA, in
`cuda/`, `nn`'s networks on one in `nn_gpu/`, regular expressions on
bytes in `regex/`, and a byte's place in a slice, found eight bytes at a
time, in `memchr/`. It's also an experiment: what writing a library's
interface in T is like. What got in the way is in
[FRICTION.md](FRICTION.md).

```toml
# t.toml
[dependencies]
hashmap = { git = "https://github.com/lkurcak/t-libs", rev = "<full commit hash>", subdirectory = "hashmap" }
```

```text
use alloc::string::String;
use hashmap::Map;

let mut ages: Map<String, u8> = Map::new();
ages.insert(String::from("ada"), 36);   // with alloc
ages.get("ada")                         // Some(&36)
ages.remove("ada")                      // Some(36)
```

## What's in it

- `Map<K, V>`: `new`, `len`, `is_empty`, `get`, `get_mut`,
  `contains_key`, `insert`, `remove`, `remove_entry`, `iter`, `iter_mut`,
  `free_with`. A map is `Discard` when its keys and values are; a map of
  values that aren't is used up with `free_with`.
- `Hash` and `Hasher`: what keys are hashed by, FNV-1a over their bytes.
  The integers, `bool`, `char` and `String` have it; a type of your own
  needs an `impl Hash`, consistent with its `Eq`.
- `Probe`: what a map can be asked about. `&K` is a probe for keys of type
  `K`, and `&str` for `String` keys, so `ages.get("ada")` makes no
  `String`.

It's separate chaining over a power of two of buckets, which double when
there are as many keys as buckets. The hash isn't keyed, so keys chosen
by an adversary can share a bucket and make lookups slow.

Nothing in it is `unsafe`, and nothing panics: running out of memory is
`alloc`'s, as for any allocation.

## The grid

```toml
grid = { git = "https://github.com/lkurcak/t-libs", rev = "<full commit hash>", subdirectory = "grid" }
```

```text
use grid::Grid;

let mut g = Grid::new(3, 2, 0u8).unwrap();   // 3 wide, 2 high; None if too big
if g.width() == 3 && g.height() == 2 {
    g.set(2, 1, 7);                          // column 2 of row 1
    g.get(2, 1)                              // &7
}
g.at(5, 5)                                   // None: outside
```

- `Grid<T>`: `new` (for `T: Copy`), `from_fn` (any `T`, from `|x, y|
  ..`), `width`, `height`, `get`, `at`, `replace`, `set`, `cells` (row by
  row), `iter`, `x_of`, `y_of`, `copy`.
  It's `Discard`, `Send` and `Sync` when `T` is.

The cells are one list, row by row, and its invariant, `cells.len() ==
width * height`, is a refinement the checker proves every method keeps
(t 0.67.0+: products of two unknowns). So `get` and `set` take
coordinates the caller has proved inside the grid, `x < g.width()` and
`y < g.height()`, and never panic; `at` is the one that checks. Nothing in
it is `unsafe`, and nothing panics.

## The heap

The binary heap that was here, `heap::Heap<T>`, is alloc's since t
0.139.0, as `alloc::heap::Heap<P, V>`: `push(p, v)` and `pop()` giving
`(p, v)`, least priority first, comparing priorities alone, so a value
needn't be `Ord`. The graph uses it.

## The graph

```toml
graph = { git = "https://github.com/lkurcak/t-libs", rev = "<full commit hash>", subdirectory = "graph" }
```

```text
use graph::Graph;

let mut g = Graph::new();
let a = g.add_node("a");                    // nodes are 0, 1, ..
let b = g.add_node("b");
g.add_edge(a, b, 5);                        // a to b, costing 5
g.cheapest_path(a, b, |w| *w)               // Some((5, [0, 1]))
```

- `Graph<N, E>`: a directed graph with a value of type `N` on each node
  and of type `E` on each edge. `new`, `node_count`, `add_node`,
  `add_edge`, `node`, `node_mut`, `edges`, `free_with`.
- Searches: `breadth_first` (the nodes a node reaches, nearest first),
  `shortest_path` (fewest edges), `topo_order` (`None` if there's a
  cycle), and Dijkstra's `distances` and `cheapest_path`, with the cost
  of an edge from a closure.

A node is a number less than `node_count()`, and `add_node` says so of
the number it gives and that there's one more node after, so a graph is
built with no checks. Nodes aren't removed, so a node's number stays
good: each edge's target, and each node a search gives, paths' too, says
in its type that it's less than `node_count()`, so a dependent uses them
with no checks either. Its searches keep their queue in alloc's `Deque`
and Dijkstra's frontier in alloc's `Heap`. Nothing in it is `unsafe`, and
nothing panics.

## Random numbers

```toml
rand = { git = "https://github.com/lkurcak/t-libs", rev = "<full commit hash>", subdirectory = "rand" }
```

```text
use rand::Rng;

let mut rng = Rng::new(os.entropy.u64()?);  // or a seed of your own
rng.below(6)                                // 0 to 5, each as likely
rng.chance(25)                              // true a quarter of the time
rng.shuffle(l.as_mut_slice())               // l in a random order
```

- `Rng`: `new` (from a seed), `u64`, `below` (`n > 0` in, `r < n` out),
  `chance` (a percentage, at most 100), `shuffle` (Fisher-Yates, of a
  slice).

SplitMix64: quick, and good enough for games and tests, but not for
secrets. The same seed gives the same numbers, which is what makes a
game's level repeatable. `below` draws again the few numbers that would
make taking a remainder favour small results, so each is as likely. It
needs only core (no `alloc`, no `std`): the seed is the caller's, as from
`os.entropy`. An `Rng` isn't `Copy`, since a copy would give the same
numbers again. Nothing in it panics.

## The terminal

```toml
term = { git = "https://github.com/lkurcak/t-libs", rev = "<full commit hash>", subdirectory = "term" }
```

```text
use term::{Key, Screen};

let mut raw = os.stdin.raw()?;              // keys as they're pressed
let mut screen = Screen::enter(&mut os.stdout)?;
loop {
    screen.clear()?;
    screen.out().line("q quits")?;
    match term::read(&mut raw, os.clock)? {
        Key::Char('q') | Key::Ctrl('c') | Key::Escape => break,
        Key::Up => ..,
        _ => {},
    }
}
```

- `read`: the next key from `std::io::Raw`.
- `Key`: `Char(char)`, `Ctrl(char)` (`Ctrl('c')` is Ctrl-C), the arrows,
  `Home`, `End`, `PageUp`, `PageDown`, `Insert`, `Delete`, `Enter`,
  `Tab`, `Backspace`, `Escape`, and `Other` for keys it doesn't know (F1,
  Alt with a letter). An arrow with Shift, Alt or Ctrl held is the arrow.
- `Decoder`: keys from bytes, a byte at a time, which `read` uses:
  `feed` a byte, and `pause` when nothing more comes (escape alone is the
  escape key). Characters are UTF-8, and a sequence that isn't a key,
  such as the mouse's, is read whole, as `Other`.
- `Screen`: the terminal's other screen, with the cursor hidden; dropping
  it goes back to what was on the terminal before. `enter`, `out`,
  `clear`.

Needs `std`, for the terminal. Nothing in it panics.

## Developing

`tests/run.sh` checks every package as CI does: `t test
--deny-warnings`, which runs the examples in its doc comments, `t fmt
--check`, and `t test` of its `tests/lib.t`, a dependent by path whose
`#[test]`s use the package as any dependent would. CI installs a pinned `t`
release.

## Matrices and neural networks

```toml
matrix = { git = "https://github.com/lkurcak/t-libs", rev = "<full commit hash>", subdirectory = "matrix" }
nn = { git = "https://github.com/lkurcak/t-libs", rev = "<full commit hash>", subdirectory = "nn" }
```

```text
use nn::dense::{Linear, Relu};
use nn::loss::softmax_cross_entropy;
use nn::{Layer, Seq};

let mut rng = Rng::new(1);
let l1 = Linear::new(784, 128, &mut rng);
let l2 = Linear::new(128, 10, &mut rng);
let mut net = Seq::new(l1, Seq::new(Relu::new(128), l2));   // refused if the widths don't fit
let z = net.forward(x);                                     // x: Matrix<f32>, a row an example
let (loss, dz) = softmax_cross_entropy(&z, labels);
net.learn(dz);                                              // each weight's gradient
net.step(0.1);                                              // and a step down it
```

- `Matrix<F>`, `F` a float's type: `rows` by `cols`, row by row; `mul`
  (`a b`), `mul_tn` (`aᵀ b`), `mul_nt` (`a bᵀ`) and their `_add`s, whose
  shapes are in their types; `transpose`, `reshape`, `row`, `add_row`,
  `sum_rows`, `argmax`. Every element of a product is a sum in order, `k`
  from 0 up, so it's the same to the bit everywhere; the loops run `i`,
  `k`, `j`, four `k`s at a time, so a C compiler does several `j`s at once
  without changing a sum.
- `nn`: the `Layer` trait, with measures `inputs()` and `outputs()` in the
  contracts of `forward`, `backward` and `learn`; `Seq` and `Residual`,
  models as types (T has no trait objects); `dense::Linear` and `Relu`;
  `conv::Conv2d` (im2col, images laid out as PyTorch's), `MaxPool2d`,
  `MeanPool`, and `Shape`, whose invariants prove an image's indices;
  `loss::softmax_cross_entropy`; weights drawn as PyTorch's are, or as
  Kaiming He's (`Conv2d::he`), from `rand`. A convolution's gradients are
  each image's, every sum from 0, then the images' added in order, so a
  GPU can work out every image's at once and give the same bits
  (`nn_gpu`).
- A model's weights as one list: `parameters()`, a measure, says how many;
  `save` appends them, `load` puts them back, `take_gradients` appends
  their gradients and makes them 0 again, each layer's in the order of the
  model's type. `optim::Adam` steps a model by them (`adam.step(&mut
  net)`, in place of `net.step(rate)`), with PyTorch's defaults.
- For reinforcement learning: `loss::policy_gradient`, an actor's loss
  from the actions taken and their advantages, with an entropy bonus,
  where a logit of minus infinity is an action that can't be taken; and
  `loss::squared_error`, a critic's.

[t-mnist](https://github.com/lkurcak/t-mnist) trains them on MNIST, beside
the same algorithm in Rust (the same bits) and PyTorch, and
[t-maze](https://github.com/lkurcak/t-maze)'s agent learns to walk mazes by
A2C. `nn/tests/lib.t` checks every layer's backward pass, and each loss's
gradient, against central differences, in `f64`.

## The GPU

```toml
cuda = { git = "https://github.com/lkurcak/t-libs", rev = "<full commit hash>", subdirectory = "cuda" }
```

```text
use cuda::{Arg, Buffer, Context, Device, Module};

/// `c = a + b`, a thread for each element.
#[kernel]
fn add(_: usize, c: &mut f32, a: &f32, b: &f32) with {} { *c = *a + *b; }

let ctx = Context::new(Device::get(0)?)?;             // current on this thread
let module = Module::load(&ctx, core::gpu::ptx())?;   // this package's kernels
let add = module.function(c"add")?;
let a = Buffer::from_slice(&ctx, xs)?;                // copies of xs, on the GPU
let b = Buffer::from_slice(&ctx, ys)?;
let mut c: Buffer<f32> = Buffer::zeros(&ctx, n)?;
add.run(n, &[c.write(), a.read(), b.read()])?;        // a thread for each of n
c.copy_to(zs)?;                                       // after the kernel ends
```

CUDA's driver API, `libcuda`, which NVIDIA's driver installs: no toolkit.
A kernel is PTX, NVIDIA's assembly language, which the driver compiles for
the GPU it finds: a `#[kernel]` of T's, which `t build` compiles to PTX
(t 0.122.0 and later, t-lang's docs/114-kernels.md, with a clang that has
the NVPTX target), or PTX written by hand.

- `Device`: `count`, `get`, `name`, `capability`.
- `Context`, on a device, current on the thread that made it, which none
  of these leaves; `synchronize` waits for what was launched.
- `Module`, loaded from PTX, and `Function`, a kernel of it, which knows
  how many parameters it takes and how big each is: `run(n, args)` runs a
  kernel of T's for each index below `n`, and `launch(grid, block, args)`
  any kernel, in the blocks and threads it's given.
- `Buffer<T>`, `len` values in the GPU's memory, of any `Plain` type
  (t-lang's docs/113-plain.md): `zeros`, `from_slice`, `copy_from`,
  `copy_to`, `copy` (another, on the GPU). Each comes from the device's
  pool in the order of what's launched (`cuMemAllocAsync`), and goes back
  to it without waiting for the GPU, as `cuMemFree` would; as a kernel's argument, `write()` and `read()` for a kernel
  of T's, which takes a buffer as its address and length, and `address()`
  for PTX by hand. `write()` borrows it mutably, so a launch can't also
  pass it to be read.
- `Arg::of(&x)`, any `Plain` value, a kernel's argument.
- `Error`: a status of CUDA's, which `name` names, or a launch's
  arguments that aren't what its kernel takes.

Nothing in it is `unsafe` to use. A kernel reads and writes only the GPU's
memory, which reaches a program only through `copy_to`, into values of a
type every pattern of whose bytes is one; and a launch checks its
arguments against the kernel's parameters, how many and how big, so CUDA
reads nothing of the host's but them. What a kernel does with what it's
given is the kernel's business: a wrong index reads or writes another
buffer, never the host.

Its tests need an NVIDIA GPU and its driver, so CI, which has neither,
only checks it, and `tests/run.sh` runs them only where `libcuda` is.
`cuda/tests/lib.t` adds vectors, refuses launches with the wrong
arguments, and multiplies matrices, with PTX written to add in
`matrix::mul`'s order, and with a kernel of T's, both the same to the bit;
and T's math functions, `exp` to `pow`, give the CPU's bits on the GPU.

## Neural networks on the GPU

```toml
nn_gpu = { git = "https://github.com/lkurcak/t-libs", rev = "<full commit hash>", subdirectory = "nn_gpu" }
```

```text
let ctx = Context::new(Device::get(0)?)?;
let module = nn_gpu::kernels(&ctx)?;                 // nn_gpu's, compiled by the driver
let gpu = Gpu::new(&ctx, &module)?;
let mut rng = Rng::new(1);                           // the same weights as nn's
let l1 = Linear::new(&gpu, 784, 128, &mut rng)?;
let l2 = Linear::new(&gpu, 128, 10, &mut rng)?;
let mut net = Seq::new(l1, Seq::new(Relu::new(&gpu, 128)?, l2));
let x = Matrix::from_host(&gpu, &batch)?;            // a row an example
let y = Labels::new(&gpu, labels, 10)?;
let (loss, dz) = softmax_cross_entropy(&net.forward(x)?, &y)?;
net.learn(dz)?;
net.step(0.1)?;
loss.value()?                                        // waits for the GPU
```

`nn`'s layers, `f32` only, as a kernel isn't generic: `dense::Linear` and
`Relu`, `conv::Conv2d`, `MaxPool2d` and `MeanPool`, `Seq`, `Residual` and
`loss::softmax_cross_entropy`, with `nn`'s contracts. Each layer is made
by `nn`'s constructor, so from the same draws of `rand` it has the same
weights, then copied to the GPU; `save` and `load` move them as `nn`'s do.
A `Matrix` is in the GPU's memory; `select` takes rows of one by a list of
indices there, so a data set is copied once and each batch chosen on the
GPU, and `Labels` are a batch's classes.

Every kernel is T (`#[kernel]`), a thread an element of what it writes,
which adds its terms in the order `nn` does, each product and each sum
rounded. So a network trained here, from `nn`'s weights, on the same
batches, gives `nn`'s bits, every epoch: t-mnist's models do, at 0.70 s an
epoch of LeNet-5 on an RTX 5070 against 6.9 on a core of a Ryzen 9 7950X,
and 1.9 s of its residual net against 34. Nothing waits for the GPU but
what reads a value back: `Matrix::to_host`, `Loss::value`.

Its tests, like `cuda`'s, need a GPU: `nn_gpu/tests/lib.t` trains small
models of every layer both ways and compares each output, loss, gradient
and weight, to the bit, on random values and on values chosen to tie (a
pool's greatest, the first) and to sum to `-0.0`.

## Regular expressions

```toml
regex = { git = "https://github.com/lkurcak/t-libs", rev = "<full commit hash>", subdirectory = "regex" }
```

```text
use regex::{Cache, Regex};

let re = Regex::new("fn [a-z_]+\\(").unwrap();    // with alloc
re.find(b"pub fn main() {}")                   // Some(Match { start: 4, end: 12 })
re.is_match(b"let x = 1;")                     // false
let mut cache = Cache::new();                  // for many searches
cache.find_at(&re, b"fn a() fn b()", 5)        // Some(Match { start: 7, end: 12 })
```

- `Regex`: `new`, `with_options` (`Options { ignore_case }`), `is_match`,
  `find`, `find_at`, and `candidate`, a place in a haystack that every
  match ends at or after, found by literals alone: a grep searches only the
  line it's in. `Cache`: `new`, `with_capacity`, `is_match` and `find_at`
  of any regex, keeping a lazy DFA from one search to the next.
- `Match`: `start` and `end`, `end` at least `start`, and no more than the
  haystack's length, which `find` says in its type, so `hay.slice(m.start..
  m.end)` needs no check.
- `Error`: where in the pattern (`at`, in bytes) and what (`kind`, a
  `Kind`); `Display` says both.

The syntax is Rust's `regex`'s, less captures, Unicode's classes and
cases, and `(?m)`, `(?s)` and `(?x)`; `regex/lib.t` says what's in it. A
haystack is bytes, which needn't be UTF-8: a char, `.` and a class match a
char's UTF-8, and nothing else. A pattern is compiled to an NFA, which a
`Cache` runs as a lazy DFA, as Rust's `regex-automata` does: a state is
made of the NFA's threads the first time a search reaches them, and a byte
then costs a look into a table, a nanosecond or so. The states take up to
4 MB, or what `with_capacity` says; a search that makes too many for too
few bytes has a Pike VM step every thread instead, as `Regex`'s own
methods do, which keep nothing: 20 ns or so a byte, but linear in the
haystack whatever the pattern. Every index into the program, the table and
the haystack is proved, and nothing in it panics.

Either way, a search first looks for the literals every match holds, with
`memchr`: a tenth of a nanosecond a byte. A
pattern's chars one after another are one, `PM_RESUME` or the `_RESUME` of
`[A-Z]+_RESUME`, `(?i)` and classes of one byte too, as a set of bytes at
each place, and so is each alternative's first run in an alternation. Where
every match starts with one, the search runs only from each found; where
the pattern is nothing else, the first found is the match, and nothing else
runs. Otherwise a search skips to a byte a match can start with. A grep of
T's, t-grep, takes about ripgrep's time on one thread: its README has the
numbers.

`regex/tests/differential/differential.py` compares where it matches with
Rust's `regex`, on random patterns and haystacks, and with Python's `re`,
which differs in a few places it says; it needs `t` and `cargo`.

## A byte's place

```toml
memchr = { git = "https://github.com/lkurcak/t-libs", rev = "<full commit hash>", subdirectory = "memchr" }
```

```text
memchr::find(b"ab\ncd\n", 0, b'\n')      // Some(2), from 0 on
memchr::find2(b"Hello", 0, b'l', b'o')   // Some(2): either
memchr::rfind(b"ab\ncd\n", 5, b'\n')     // Some(2): the last before 5
memchr::count(b"ab\ncd\n", b'\n')        // 2
```

`find`, `find2`, `find3`, `rfind` and `count`, which read a slice eight
bytes at a time as a `u64` and tell a byte that's the one with a few of its
operations, as glibc's `memchr` does where it has no vector instructions:
0.06 ns a byte for a byte not there, against 0.47 for a loop over each and
0.016 for glibc's own. It's core only, every index is proved, and nothing
in it panics.
