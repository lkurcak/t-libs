# Friction log

What got in the way of writing libraries in T, with the code that hit
it. Each entry is labelled:

- **gap**: T should have it;
- **by design**: T leaves it out on purpose, and the entry says what that
  costs here;
- **unsure**: not clear which.

Positive findings, where something worked better than expected, are
labelled **works**. The log is evidence for t-lang's plans, not a design
for them.

Written against `t` 0.40.0; updated for 0.41.0, 0.42.0 and 0.43.0; the
grid's entries against 0.67.0, updated to 0.70.0; the heap's and the
graph's against 0.74.0, updated to 0.75.0; `rand`'s and `term`'s against
0.77.0; `matrix`'s and `nn`'s against 0.116.0, for MNIST (t-mnist); `cuda`'s against
0.121.0; `nn_gpu`'s against 0.123.0; `regex`'s, its lazy DFA's too, against
0.144.0.

## Looking up `String` keys by `&str` — unsure

Rust does this with `Borrow<Q>`, and `get<Q: ?Sized>(&self, k: &Q) where
K: Borrow<Q>`. T has neither: a trait can't have type parameters yet
("a trait can't have type parameters (yet); its methods can"), and a type
parameter can't stand for `str` ("`str` can only be behind a shared
reference"). An associated type `type View = str;` fails for the same
reason.

What works is the other way round: a *probe* type that knows which keys
it's for.

```rust,ignore
export trait Probe: Copy {
    type Key;
    fn hash_with(self, h: &mut Hasher);
    fn is(self, key: &Self::Key) -> bool;
}
impl<'a, K: Hash + Eq> Probe for &'a K { type Key = K; .. }
impl<'a> Probe for &'a str { type Key = String; .. }
```

and `get<P: Probe<Key = K>>(&self, p: P)`. The two impls don't overlap (the
checker accepts them: `str` can't be a `K`), `ages.get("ada")` and
`m.get(&777)` both infer, the literal's type included. It's arguably
clearer than `Borrow` (one trait, says what it's for), but every library
that wants this will invent its own `Probe`.

**Half way in 0.73.0** (t-lang step 57, unsized parameters): a type
parameter declared `unsized Q` may stand for `str`, so `get<unsized Q>(&self,
k: &Q)` can be written. `K: Borrow<Q>` still can't: a trait can't have type
parameters yet. `Probe` stays until it can.

## `x % n < n` isn't proved for a variable `n` — fixed in 0.41.0

The bucket of a hash is `h % n`, and indexing needs `i < n`:

```rust,ignore
fn slot(h: u64, n: { n: usize | n > 0 }) -> { i: usize | i < n } {
    ((h & 0xffff_ffff) as usize) % n
}
// error: can't prove `i < n` for the result of `slot`
```

`%` by a variable isn't linear, so the solver knows nothing of it. But `0 <=
x % n < n` for `n > 0` (unsigned) is a fact the checker could add whenever
it sees `%`, as it does for `&`: the mask version, `& (n - 1)`, is proved,
and that's what the map uses, with a power of two of buckets.

Since 0.41.0 the checker knows what `%` by any divisor gives (t-lang step
28), so `h % n` proves `i < n`. The map keeps the mask, now with a comment
saying why: one `&` instead of a division, and `n` is always a power of
two (`grow` doubles it). What's still missing is saying so: `n & (n - 1)
== 0` isn't a fact T can state of a field, so the mask's correctness
rests on the comment.

## The map's invariant can't be stated — gap

`len` is the number of entries in all the buckets. T can't say so: a
field refinement can't sum over a list, and facts don't survive `&mut`
borrows anyway (step 21 deferred invariants across `&mut`). So taking a key
out can't prove `len > 0`:

```rust,ignore
// It has this key, so `len` is at least 1; but that's the map's
// invariant, which T can't state yet.
if self.len > 0 {
    self.len = self.len - 1;
}
```

The guard is dead code that hides a bug if the invariant ever breaks.

## Facts are forgotten at every `&mut` call — unsure

`insert` checks `len` can still count one more, then puts the entry in,
then adds one: the call in between forgets the check.

```rust,ignore
if self.len == greatest() { out_of_memory(); }
self.put(Entry { key, value });
self.len = self.len + 1;
// error: `+` may panic ... mutable lending invalidated facts about `(*self)`
```

Moving the check after `put` fixes it. `put` can't change `len`, but its
signature doesn't say so: knowing which fields a `&mut self` method writes
would need effects on places, or `put` taking `&mut self.buckets` instead
(which it can't, being a method).

Since 0.43.0 (t-lang step 30) it can say so: `put` is `ensures self.len()
== old(self.len())`, and `len` is a `#[measure]`, so the check can sit
before `put`. Not before `grow`, though, which can't say the same: it
moves the entries over with `old.free_with(|b| b.free_with(|e|
self.put(e)))`, and a closure that captures `self` makes `*self` a value
nothing's known of after each call, so `grow`'s body can't prove what it
would ensure. The check sits between them. Similar in `remove_entry`: `m ==
bucket.len()` is lost in a loop that lends `bucket`, so the loop compares
with `bucket.len()` each time instead.

Since t 0.84.0 (t-lang step 69) a closure's capture forgets `*self` only
where it's made, and keeps what the closure's body keeps of it: the only
change `grow`'s closures make to `self` is `put`, which keeps `len()`, so
`grow` ensures it too, and `insert` checks before growing.

## No `if let` — fixed in 0.41.0

Four places want "return early if it's there":

```rust,ignore
match self.get_mut(&key) {
    Option::Some(v) => return Option::Some(replace(v, value)),
    Option::None => {},
}
```

(tcalc's findings noted it too.)

Since 0.41.0 (t-lang step 28) they're `if let`, and the iterators'
"next bucket or stop" is a `let .. else`:

```rust,ignore
if let Option::Some(e) = self.bucket.next() {
    return Option::Some(e);
}
let Option::Some(b) = self.buckets.next() else { return Option::None };
self.bucket = b.iter();
```

Nothing surprising in porting: the borrow of `self.bucket` in the
`if let` ends where the arm does, as it did in the `match`.

## `insert` needs `K: Discard` — by design

When the key is there, the new key is thrown away (the old one stays, as
in Rust), so `insert` is in an `impl<K: Hash + Eq + Discard, V>`. A map of
linear keys can be built and used, but not inserted into. A linear-key
`insert` would have to give the key back: `Result<Option<V>, K>`, or an
`Entry`-returning `replace`. Linear values are fine: `insert` gives the
old value back, and the caller must use it up, which the demo's `Token`s
show.

## One `Hash` impl per integer type — fixed in 0.42.0

`impl<T: Int> Hash for T` would overlap with `impl Hash for String` (no
negative reasoning, so `String: Int` can't be ruled out), so it's ten
impls. And a signed integer's bits need a trick, as `as` doesn't
reinterpret and there's no `to_bits`:

```rust,ignore
fn bits(x: i64) -> u64 {
    if x < 0 { (-(x + 1)) as u64 | 0x8000_0000_0000_0000 } else { x as u64 }
}
```

Since 0.42.0 (t-lang step 29), `Int` is a `sealed` trait, which the
overlap check uses: no impl of `Int` is for `String`, and none can be
added, so the two impls don't overlap. And `core::num::wrap::<T, u64>`
gives any integer's two's complement bits. So it's one impl:

```rust,ignore
impl<T: Int> Hash for T {
    fn hash(&self, h: &mut Hasher) { h.u64(wrap(*self)) }
}
```

## No tuples — unsure (fixed in t 0.74.0)

Iterating gives `&Entry<K, V>` (`e.key`, `e.value`) and `iter_mut` an
`EntryMut { key: &K, value: &mut V }`, where Rust gives `(&K, &V)`. Named
fields read fine; it's two more exported types.

With tuples (t 0.74.0, step 58) the map gives what Rust's does: `iter`
gives `(&K, &V)`, `iter_mut` `(&K, &mut V)`, `remove_entry` an
`Option<(K, V)>` and `free_with` each `(K, V)`; `Entry` is private storage
and `EntryMut` is gone. `for (k, v) in m.iter()` and `|(k, v)| ..` take
them apart.

## The hash can't be keyed — by design

A keyed hash (SipHash with a random key, as Rust's `HashMap`) needs
randomness, which is I/O, which needs the `Os` (docs/19). A map could take
a key from its creator (`Map::with_key(k)`), and `std` could give one out
from `Os`. Until then keys from an adversary can be made to collide.

## No `t test` — fixed in 0.44.0

The tests are a dependent program in `tests/demo` (by path: `hashmap = {
path = "../.." }`), its output compared with `tests/expected.txt` by a
shell script, as tcalc does. Each check is a printed line and a `//`
comment saying what it should be, which nothing checks but the diff.

Since t 0.44.0 they're `#[test]`s in `tests/lib.t`, with `assert_eq`, and
`t test tests/lib.t` runs them; `t check --deny-warnings` replaced looking
at what `t check` printed.

## Named constants — fixed in 0.50.0

FNV-1a's offset basis and prime, and the first bucket count, were
literals in the code, with comments saying what they were. Since t 0.50.0
they're `const` items (`OFFSET`, `PRIME`, `FIRST`), worked out while
compiling.

## The grid: products of unknowns — fixed in 0.67.0

A grid stored row by row has the cell in column `x` of row `y` at `y *
width + x`, and its invariant is `cells.len() == width * height`: before
t 0.67.0 neither could be proved or even stated (t-nonograms' FRICTION.md,
"Two-dimensional indexing"). t-lang step 51 made products of two unknowns
part of the logic, and the grid is written the obvious way:

```rust,ignore
export struct Grid<T> {
    width: usize,
    height: usize,
    cells: { c: List<T> | c.len() == width * height },
}

export fn get(&self, x: { x: usize | x < self.width() }, y: { y: usize | y < self.height() }) -> &T {
    &self.cells[y * self.width + x]
}
```

`x_of(i)` and `y_of(i)`, `i % width` and `i / width`, are proved inside
the grid from `i < width * height` too, from what division now says.

## Writing a list that's a refined field — fixed in 0.67.0

`self.cells[i] = v` lends the list for as long as the `&mut T` lives,
which a refined field can't be. t 0.67.0 added `List::replace` and
`List::set`, which lend it for the call and say its length stays.

## A sub-slice can't be proved — fixed in 0.72.0

`row(y)` would be `&cells[y * width .. y * width + width]`, as a slice.
T had no range indexing, and `split_at` gave an `Option`, which said
nothing of how long the halves are. So the grid had no `row`; a
dependent copied a row out cell by cell.

t 0.72.0 added `s.slice(a..b)`, for a range proved in the slice, which
says how long what it gives is, and `split_at`'s halves say theirs. So
`Grid::row(y)` is `self.cells.slice(start..start + self.width)`, proved
from `y < height` and the grid's invariant, and `row(y)[x]` for `x <
width()` needs no check.

## Nested loops that write forget the size — fixed in 0.68.0

```rust,ignore
while y < g.height() {
    let mut x: usize = 0;
    while x < g.width() {
        g.set(x, y, v);
        x = x + 1;
    }
    y = y + 1;
}
```

The inner loop lends `g` to `set`, and up to 0.67.0 the checker forgot
at its head what it knew of `g`, the outer `y < g.height()` included, so
the inner condition had to say `&& y < g.height()` again. t 0.68.0's loop
frames keep a measure that every lend in the loop ensures unchanged, and
`set` ensures the width and height stay.

## `for x in 0..n` says nothing of `x` — fixed in 0.69.0

`Range`'s `next` gave an `Option<T>`, which couldn't say `x < n`, so in
`for x in 0..g.width()` the checker didn't know `x < g.width()` and
`g.get(x, y)` wasn't proved. Every proved loop over a grid was a
`while`. t 0.69.0's `next` gives an `Option<{ v: T | v < self.end() }>`
and keeps the end, so the tests' loops over a grid are `for`s.

## A grid of values that aren't `Copy` — fixed in 0.70.0

`Grid::new(width, height, fill)` copies `fill` into each cell, so `T:
Copy`. A `from_fn(width, height, |x, y| ..)` would make the rest, but
filling a list in a loop couldn't prove its length either (the loop
forgot), so it'd have needed the trick `List::filled` used: the list in a
struct whose refinement says how long it may grow.

t 0.70.0's loop invariants (t-lang step 54) say it, one loop per row:

```rust,ignore
while y < height invariant cells.len() == y * width && y <= height {
    let mut x: usize = 0;
    while x < width invariant cells.len() == y * width + x && x <= width {
        cells.push(f(x, y));
        x = x + 1;
    }
    y = y + 1;
}
```

and `from_fn` makes a grid of anything. (`List::filled` lost its trick
too.)

## `new` gives an `Option` that can't say how big — fixed in 0.69.0

```rust,ignore
let Some(mut g) = Grid::new(3, 2, 0u8) else { .. };
if g.width() == 3 && g.height() == 2 {   // to call get/set with literals
```

A refinement couldn't be inside an `Option`, so what `new` made had no
known size and the caller asked again. t 0.69.0 lets an enum's type
argument be a refinement: `new` gives an `Option<{ g: Grid<T> |
g.width() == width && g.height() == height }>`, and the tests no longer
ask.

## What's in a list can't be refined — fixed in 0.76.0

The graph's invariant is that every edge goes to a node: each edge's
target is less than `node_count()`. `add_edge` asks for that, so it's
proved when the edge goes in:

```rust,ignore
export fn add_edge(
    &mut self,
    from: { v: usize | v < self.node_count() },
    to: { v: usize | v < self.node_count() },
    value: E,
)
```

But the edges are a `List<(usize, E)>`, and a refinement can't be a
type argument of a `List` (t 0.69.0 allows one only in an enum's), so
what comes out is a `usize` nothing's known of. Every search reads
targets, and the BFS queue and Dijkstra's heap hold nodes, so each is
checked again where it's used, by a check that never fails:

```rust,ignore
fn node_id(&self, i: usize) -> Option<{ v: usize | v < self.node_count() }> {
    if i < self.nodes.len() { Some(i) } else { None }
}

for (to, _) in self.nodes[v].out.iter() {
    let Some(t) = self.node_id(*to) else { continue };   // never `continue`s
    if !seen[t] { .. }
}
```

Nine of those in `graph/lib.t`, and `walk_back` reads a parent with
`get`, and `topo_order` checks a count it knows is positive. A dependent
has it too: `for (t, _) in g.edges(v)` gives targets it can't pass to
`g.node(*t)` without a check. What's wanted is `List<({ t: usize | t <
n }, E)>`, a `Heap<(u64, { v: usize | v < n })>`, a queue of `List<{ v:
usize | v < n }>`, where `n` is the node count; and for the graph's own
field, a refinement that names the list it's in: every target in
`nodes` is less than `nodes.len()`.

t 0.76.0 lets any type argument be a refinement, kept by parametricity:
generic code can only keep and give back the values it's given, so
`List<{ t: usize | t < n }>`'s `push` takes, and its `index`, `pop` and
iterator give, numbers below `n`. The graph says so of its own field:

```rust,ignore
export struct Graph<N, E> { nodes: List<Node<N, E, { t: usize | t < nodes.len() }>> }
```

which `add_node` keeps (what was below the old count is below the new
one) and `add_edge` proves. `node_id` is gone; the queues are `List<{ v:
usize | v < n }>`, Dijkstra's heap a `Heap<(u64, { v: usize | v < n })>`
(`Ord` makes no values, so a refined type can be what it bounds), the
parents `List<Option<{ p: usize | p < n }>>`, and `walk_back` indexes
them. `edges`, `breadth_first` and `topo_order` give refined node numbers,
so a dependent can pass them back with no check. `topo_order` still checks
a count it knows is positive: that's a fact about how many edges are in
the lists, which no element's refinement says.

## Writing through `l[i]` forgets how long `l` is — fixed in 0.75.0

```rust,ignore
let mut l: List<u8> = List::filled(3, 0);
l[0] = 3;
l[1] = 4;
// error: can't prove `i < self.len()` for argument `i` of `index_mut`
// note: mutable lending invalidated facts about the previous value of `l`
```

`l[i] = v` is `*l.index_mut(i) = v`, and `index_mut`'s result borrows
the list, so the checker forgot everything about it, its length
included, though a `&mut u8` into the list can't change how long it is.
`List::set` lends the list only for the call and says the length stays,
so the graph's searches used it, `dist.set(t, ..)` for `dist[t] = ..`.

It was worse for a list of structs. `self.nodes[from].out.push(e)` had
the same problem (and the checker picked `index`, not `index_mut`, for a
method call's receiver: "cannot borrow `*a temporary` as mutable"), so
`add_edge` took the node out and put it back, each step lending the list
only for a call, with an `else { loop {} }` that never ran. A
dependent's `*g.node_mut(a) = x` forgot `node_count()` in the same way.

t 0.75.0 (t-lang step 59): a method whose result can write nothing but
values of its type parameters can say what stays, as `index_mut`,
`get_mut`, `iter_mut` and `as_mut_slice` now say the length does; and
`l[i].push(x)` is `index_mut`'s. So `add_edge` is one line,
`self.nodes[from].out.push((to, value))`, and `node_mut` says the node
count stays, which `node_values_change` in the tests uses.

## A postcondition can't say which variant — fixed in 0.75.0

`pop` gives `Some` exactly when there was something to pop, but neither
`List::pop` nor `Heap::pop` could say so: a refinement can call only
measures, and `is_some` wasn't one. So `while let Some(v) = h.pop()`
didn't know `h` got shorter.

Since t 0.75.0 `is_some` is a measure, and both `pop`s say `r.is_some()
== (old(self.len()) > 0)`. `into_sorted` still doesn't say how long its
list is, for another reason: what's left of the heap is used up by
`h.free_with(|v| sorted.push(v))` (a heap of linear values must be,
even when it's empty), and a closure that captures `sorted` makes the
checker forget its length everywhere in the function, not only after.
Since t 0.84.0 it's forgotten only from the closure on, but that's enough
to lose it: the closure pushes, and nothing says `free_with` never calls it
on an empty heap.

Since t 0.95.0 (t-lang step 80) an empty heap may be dropped, whatever
its values are: `Heap` has `impl<T> Discard for { h: Heap<T> | h.len() ==
0 }`, and `List` the same. So `into_sorted` drops `h` once `pop` gives
`None`, with no closure, and says how long its list is: `{ l: List<T> |
l.len() == self.len() }`, by a loop invariant on the `while let`.

## `swap` takes indices it checks — fixed in 0.75.0

`List::swap(i, j)` and `<[T]>::swap` gave a `bool`, whether both were in
range, for any indices. The heap's are always proved, so it was `let _ =
self.items.swap(i, parent)`, three times in the heap and three in the
graph. Since t 0.75.0 `swap` asks for proved indices, as `l[i]` does, and
gives nothing.

## A variant's field can't be refined — fixed in t 0.81.0

`term`'s decoder, part way through a character in UTF-8, holds the
number so far, which has at most 15 bits before the next byte's 6 are
shifted in. The variant can't say so:

```rust,ignore
enum State { .., Utf8(u8, { c: u32 | c < 0x8000 }, u32) }
// a refinement can only be the whole type of a parameter, a result, a
// `let` or a struct's field
```

so `code << 6` isn't proved, and the shift masks first, to tell the
checker what it can't be told: `((code & 0x7FFF) << 6) | (b & 0x3F) as
u32`. docs/08.1 leaves refinements on variants out because "positional
fields have no names to name", but this one names nothing but itself, as
a type argument's refinement does (`Option<{ c: u32 | c < 0x8000 }>`
works since 0.76.0). A struct as the payload would do, at the cost of a
type for one field.

(Fixed in t 0.81.0: a variant's field can be refined, naming the fields
before it by their binders. Only the number's own bound wasn't enough:
`Utf8(left - 1, code, ..)` needs it in terms of `left`, `(left == 1 && c <
0x8000) || (left == 2 && c < 0x200) || (left == 3 && c < 8)`. The mask is
gone.)

## `read` and `Screen` can't be tested here — unsure

They take `std::io::Raw` and `Stdout`, which only `Os` gives, and a test
has no terminal. So `term`'s tests are the decoder's, from bytes, and the
games' `tests/terminal.py` play them on a pseudo-terminal. Taking a trait
instead would let a test fake a terminal, but `core::io` has `Read` and no
way to wait for input with a deadline, which escape alone needs.

## Random numbers and keys — works

- `below(n: { n | n > 0 }) -> { r | r < n }` with a rejection loop
  proves as the plain remainder did, and for small `n` gives the same
  numbers, so neither game's transcript changed.
- `chance` takes `{ p: u64 | p <= 100 }`; t-maze's `LOOPS`, a `const`, is
  proved to be.
- Char patterns and renamed imports make a game's key map one `match`:
  `use term::Key::{self as Pressed, Char, Ctrl}`, then
  `Pressed::Up | Char('k') => ..`, `Char('q') | Ctrl('c') | Pressed::Escape
  => Quit`.
- `#![warn(implicit_panics)]` in each library's root, with
  `--deny-warnings`, checks the README's "nothing in it panics"; only the
  shift above needed help.

## The heap — works

The heap is proved through and through: moving a value up the tree
(`(i - 1) / 2 < i`) and down it (`i < n / 2`, so the children `2 * i +
1` and `2 * i + 2` don't pass `n`), with loop invariants that the length
stays, and step 51's division facts. Tuples' derived `Ord` (t 0.74.0)
makes Dijkstra's `(cost, node)` entries one line, and a heap of linear
values works, as `free_with` uses them up.

Since t 0.139.0 the heap is alloc's, `alloc::heap::Heap<P, V>`, with
priorities apart from values (t-lang step 131, which Advent of Code's
tenth day asked for: its search's states weren't to be compared), and
`heap/` is gone; the graph's entries are `push(cost, node)`.

## What worked — works

- Nested closures capturing `&mut self`, through effect-polymorphic
  `free_with`, to move every entry into the new buckets when growing:
  `old.free_with(|b| b.free_with(|e| self.put(e)))`.
- Linear values in a generic container with no `unsafe`: `free_with` is
  how a map of them is used up, as for `List`.
- Separate checking: `t check lib.t` checks the library alone, with no
  `main`, and what it exports is what's live.
- The library needed no `unsafe` and no `with panic`: overflow of `len` is
  `out_of_memory()`, as in `List::push`. The graph's in-degree count in
  `topo_order` is the same: there can't be more edges than memory holds.
- `add_node`'s result says it's a node, and its `ensures` that there's
  one more: a dependent builds a graph with no checks, and `add_edge`
  takes the numbers `add_node` gave.

# Matrices and neural networks

Written against 0.116.0, the first numeric library: `Matrix<F>` and
`nn`'s layers, trained on MNIST by t-mnist from a linear model to a
residual network, beside Rust and PyTorch.

## A concrete matrix can't lend its values and keep its shape — fixed in 0.117.0

`impl Matrix { fn as_mut_slice(&mut self) -> &mut [f32] ensures
self.rows() == old(self.rows()) }`, of a `Matrix` of `f32`s, is refused:
"`ensures` can't name `self` at return: the borrow it's lent can outlive
the call". `Grid<T>`'s `cells_mut` is the same and is accepted, by
parametricity: `width()` is free in `T`, so what's written through a
`&mut [T]` can't change it (lemma L2 of docs/59-lends.md). A `&mut [f32]`
can't change `rows` either, as it writes only `f32`s and `rows` is a
`usize` field: framing by the types a borrow can write would cover any
concrete container. `Matrix<F>` is generic for it (and for `f64` gradient
checks, which wanted it anyway). t 0.117.0 frames a lend by the types it
writes (step 109), so a concrete one would say it too; `Matrix<F>` stays
generic, for `f64`.

## `B: Layer<Num = A::Num>` — fixed in 0.135.0

`struct Seq<A: Layer, B: Layer<Num = A::Num>>` said "an equality bound can
only say a projection is a type without projections in it (for now)". So
`Seq` took the float's type as a parameter of its own, `Seq<F, A:
Layer<Num = F>, B: Layer<Num = F>>`, and a model's type said `f32` at every
level: `Seq<f32, Linear<f32>, Seq<f32, Relu<f32>, Linear<f32>>>`. T 0.135.0
takes an equality bound between projections (t-lang's step 127), and `Seq`
is `Seq<A, B>`: `Seq<Linear<f32>, Seq<Relu<f32>, Linear<f32>>>`. `nn_gpu`'s
`Seq` dropped its matrices' type `M` the same way, for `B: Layer<Batch =
A::Batch>`.

## Equality bounds on a type parameter — fixed in 0.116.1

With that workaround, two checker bugs: an inherent `impl<F, T: Tr<N = F>>
W<F, T>` of a `struct W<F, T: Tr<N = F>>` said "`W` needs `T::N` to be
`F`, and nothing says it is" (the header was checked under another item's
equalities), and a measure of an impl with such a bound wasn't found in a
signature's refinement ("`size` isn't a measure": signatures were read
without their equalities). Both fixed in t 0.116.1.

## A struct's invariant can't survive lending its field to its own method — fixed in 0.117.0

`Seq { a: A, b: { b: B | b.inputs() == a.outputs() } }`, then
`self.b.forward(h)`: "can't prove `b.inputs() == a.outputs()` of what
`forward` may write behind argument `1`: `Self: Layer` can make or change
a value of it", though `forward` ensures `self.inputs() ==
old(self.inputs())`. The receiver's own place is proved again after a call
from the callee's postconditions where its type isn't a type parameter's,
not where it is (the refined instantiation of `Self`). So `Seq::new` asks
for the fit, the struct doesn't keep it, and `forward` compares the widths
again, which never fails. The whole model's fit is still checked where
it's made: `Seq::new` chains of LeNet and a residual net prove from
literal sizes. Since t 0.117.0 (step 109) a place lent straight to a
call-scoped `&mut X` is proved again after the call whatever `X` is: `Seq`
and `Residual` keep their fit as their fields' refinements, and the
checks that compared the widths again are gone.

## Three unknowns in a product — unsure

"a refinement can multiply at most two unknowns: `h * w * c` multiplies
three". So a convolution's constructor says `in_pixels() == h * w &&
inputs() == c * in_pixels()`, a measure between, and the same of its
output; callers still prove what they need. The decidable fragment is a
design choice; naming the intermediate products is cheap.

## Image indices — works, through a `Shape`

`(ch * h + y) * w + x` over sizes known only at run time doesn't prove
written out. A `Shape { h, w, c, pixels: { p | p == h * w }, size: { s | s
== c * pixels } }` with `at(y, x) -> { p | p < pixels() }`, `index(ch, p)
-> { i | i < size() }` and `plane(img, ch)` makes each step a product of
two, the pattern `Grid` proves; with an invariant tying the output's,
kernel's and padded input's sizes (`o.h() + kernel.h() == padded.h() +
1`), every index in im2col and its inverse proves, `oy + ky` included, and
`nn` has no implicit panic. The checks left are explicit, of
configuration (`a kernel that doesn't fit`).

## Equal factors, equal products — fixed in 0.117.0

From `z.rows() == o.c()` and `z.cols() == o.pixels()`, the checker doesn't
get `z.rows() * z.cols() == o.c() * o.pixels()` (a slice's length against
a row's), and from `rows == n * p` it doesn't get `rows * c == n * (p *
c)`. So a convolution's output is copied after an explicit length check,
and its gradient taken apart with `reshape`, which checks the count. The
first was a chain of equalities longer than the logic's lemmas went: t
0.117.0 compares products as monomials (step 109), and the length check
is gone.

## A local's facts in a `for` loop — unsure

A `Matrix` made before a loop and written in it (`patches.row_mut(..)`)
loses what's known of its size, as `for` takes no `invariant`; giving the
`let` a refined type (`let mut m: { m: Matrix<F> | m.rows() == r } =
..`) keeps it, as a parameter's does. Natural once known; the message
("facts from before this loop are not assumed") doesn't say it.

## Formatting a panic's message — gap

`panic` takes a `&str`, so a test that says which weight was wrong writes
`panic(String::of(&f"weight {i}: {got}").as_str())`. An `f".."` isn't a
`String` either: `String::of(&f"..")` makes one.

## Floats — by design

Floats aren't `Eq`, so two gradients are compared by `to_bits()`; a test
that wants closeness writes its own.

## `List::filled` was slow — fixed in 0.116.1

Each `Matrix::zeros` pushed its values, a capacity check and a store of
the length each: a third of a convolutional network's training. Written
straight into the buffer since 0.116.1.

## Speed — works, mostly

- T and Rust, the same algorithm written the same way, give the same bits
  on every epoch of every model; T is as fast as Rust (t-mnist's README).
- The first layout, channels last (HWC), made every product's inner loop
  as long as a convolution's channels, 6 or 16: 22.8 s an epoch of LeNet.
  Channels first (CHW, PyTorch's) runs them along the pixels.
- `axpy4`, four `k`s of a product at a time, the same additions in the
  same order, so the same bits: a fifth off LeNet's epoch.
- Profiling took `T_LANG_CFLAGS=-pg` and gprof: a compiled T program's
  functions keep their names (`f_mul_add_f32`), which made it easy.


## For reinforcement learning — against 0.119.1

t-maze's agent (A2C, an actor and a critic) needed a network's weights as
one list, to step them by Adam, and two losses. `nn` now has `parameters`,
`save`, `load` and `take_gradients` on every `Layer`, `nn::optim::Adam`,
and `policy_gradient` and `squared_error` in `nn::loss`.

### A sum in a measure — gap

`Seq`'s `parameters()` is its two layers', `a.parameters() +
b.parameters()`, but a measure can't panic, and nothing says the sum fits
in a `usize`: "`+` may panic, but `parameters` doesn't say `with panic`".
It can't overflow, as both are lengths of lists in memory, but nothing
says a list's length is less than half the greatest `usize`. So each layer
with weights keeps its count in a field, `count: { n: usize | n ==
a.parameters() + b.parameters() }`, added once in `new` by `checked_add`,
and `Seq::new` says `with panic`. Then every method of `Layer`'s contract
has to say the count stays, as it says `inputs()` and `outputs()` do, or a
`Seq`'s field invariant can't be kept across `self.a.forward(x)`.

### A generic function must say what it keeps — by design

`Adam::step<L: Layer<Num = F>>(&mut self, net: &mut L)` first said
nothing of `net`'s measures. t-maze lends it `&mut self.critic`, a field
refined `n.inputs() == FEATURES && n.outputs() == 1`, which then couldn't
be proved after the call. That's what a contract's for: it now ensures
`inputs`, `outputs` and `parameters` stay. Easy to miss in a library;
the error appears in the first dependent with a refined field.

### `with` is a keyword — gap

`Adam::with(rate, beta1, beta2, eps)` is a syntax error, "expected `;` or
`}`, found `::`" at the call, which doesn't say why: it's `Adam::tuned`.

**Fixed in t 0.133.0 (step 125):** T's own keywords, `with` among them,
are names wherever a name can be. `Adam::tuned` keeps its name, as t-maze
calls it.

### What worked — works

- The flat weights, Adam, `policy_gradient` and `squared_error` checked
  with every index proved at the first try: Adam's four lists of one
  length, taken from four fields of `self` at once, included.
- A logit of minus infinity, for a way the agent can't step, is 0 in the
  softmax with no special case; only its part of the entropy, `0 * -inf`,
  needs one (`p > 0`).

## The GPU — against 0.121.0

`cuda`, CUDA's driver API, with step 113's `Plain`: a `Buffer<T>` of the
GPU's memory for any `Plain` `T`, copied with one generic import each
way, and launches checked against what the kernel says it takes.

### A lifetime with no reference to hold it — gap

`Arg<'a>`, a kernel's argument, holds the address of a value it borrows,
a `Ptr<u8>`, which has no lifetime. `struct Arg<'a> { at: Ptr<u8>, size:
usize }` is accepted, but `'a` then borrows nothing: `let a = { let x =
5u32; Arg::of(&x) };` checks, and `a` outlives `x`. Rust refuses a
lifetime no field uses, and has `PhantomData<&'a T>` for this. Here,
`lent: &'a ()` would do, but `&()` is a temporary, dropped at the end of
the statement, and a `static` of `()` is refused ("make it a const"). What
works is a field `lent: &'a [u8]` of `core::slice::empty()`, a slice of
any lifetime. `Function<'m>` holds `&'m Ptr<CuModule>` for the same
reason.

**Fixed in t 0.139.4:** a lifetime parameter no field mentions borrows for
as long as it says, as a field `&'a ()` would, and a type parameter is
held, as a field `T` would be (lemma V1 of t-lang's
docs/05-ownership.md). `Arg` has no `lent`, nor `Function` its `module`:
a `Function` that outlives its `Module` is refused all the same.

### `Plain` — works

`cuMemcpyDtoH` writing a `&mut [T]` of any `Plain` `T`, imported once,
its length tied by `bytes: { n: usize | n <= dst.byte_len() }`, made the
whole of `Buffer` safe to use: nothing in the package's interface is
`unsafe`. The kernel for a matrix product, 40 lines of PTX adding in
`matrix::mul`'s order with each product and sum rounded (`mul.rn`,
`add.rn`, which keep the compiler from fusing them), gave `matrix::mul`'s
bits at every shape tried, at the first run.

### Which context is current — by design (CUDA's)

CUDA loads a module, allocates and unloads in the thread's *current*
context, not the one a `&Context` names: with two on a thread,
`Module::load(&first, ..)` loaded into the second, made last. Each call
now makes its own context current first (`cuCtxSetCurrent`), and
`contexts_are_each_their_own` fails without it. Not T's, but the kind of
thing a borrow can't say: what a C library keeps per thread.

### A test's error must be `Display` — works

`#[test] fn f() -> Result<(), Error>` wants `Error: Display`, to write
it out; `name()` was there, so it took four lines, and a failing test
then says `CUDA_ERROR_INVALID_IMAGE`.

## `nn` on the GPU — against 0.123.0

`nn_gpu`: `nn`'s layers as kernels of T's (step 114), a thread an element
of what each writes, giving `nn`'s bits; t-mnist's LeNet-5 trains at 0.70 s
an epoch on an RTX 5070, against 6.9 on a core.

### What it needed was an order, not shared memory — works

The plan said a tiled product, so shared memory and barriers, a language
step. Measured first, with a kernel a thread an element: every forward and
backward product took 10 to 200 µs a batch, but a convolution's weight
gradient took 8.5 ms, as each was one sum in order over the batch's images
and pixels, 50,176 terms, on 150 threads: a chain of adds, each waiting for
the last. A tiled product wouldn't have shortened it; summing each image's
apart, then the images' in order, did, to 52 µs. That's a change of `nn`'s
order on the CPU too, which costs it nothing (6.87 s an epoch against
6.85), and the GPU then gives its bits. Core's `dot` and `sum` (step 108),
which a kernel can call, did it too, but a sum in order from 0, as
`matrix`'s products add, was quicker on the GPU (0.70 s an epoch against
0.73), and every sum in `nn` is now one order.

### A measure of a reference a call gives — fixed in 0.124.0

`nn`'s `Linear::weights` says `{ w: &Matrix<F> | w.rows() == self.inputs()
&& w.cols() == self.outputs() }`, and where it's called nothing of that is
known: `Linear::of`, which copies a CPU layer to the GPU, checks the shape
at run time, and panics if it's wrong. The smallest case:

```rust,ignore
fn free(l: &L) -> { w: &M | w.rows() == l.inputs() } { &l.w }
fn a(l: &L) -> { n: usize | n == l.inputs() } with {} { free(l).rows() }   // can't prove
```

A method's is the same, and so is one of a constant, `w.rows() == 3`. What
is known: a slice's length (`{ b: &[F] | b.len() == ..}`, so `biases()`
works), a measure of a value a call gives, and a measure of a reference
parameter, inside the function.

Fixed in t 0.124.0 (step 116): what a call's shared reference or box points
to is one value, so what the call says of it is known where it's read.
`Linear::of` no longer checks the shape, and `Conv2d::weights()` and
`biases()` say they're `out_channels()` long, so `nn_gpu`'s convolution
doesn't check its biases either.

### A trait can't take a lifetime — works, through an associated type

A GPU layer's batches borrow the GPU (`Matrix<'g>`), and a trait can't have
a lifetime parameter, so `Layer` says `type Batch: Shaped + Discard`, and a
layer's impl names `Matrix<'g>`. Its contracts' measures are `Shaped`'s,
and `Seq<M, A: Layer<Batch = M>, B: Layer<Batch = M>>` checks as `nn`'s
does. The bound has to say `Discard`, or a batch dropped in a generic
function is refused.

### `Seq` and `Residual` twice — unsure

`nn`'s `Layer` is of a host `Matrix<F>`, and `nn_gpu`'s of `Matrix<'g>`, so
`Seq` and `Residual`, which only pass batches on, are written again, 140
lines. `nn`'s could take a batch as an associated type too, and both
packages share one trait; but a batch on the CPU is `Matrix<F>` and its
contracts' measures `rows()` and `cols()`, so the trait would move to a
package both depend on. Not worth it for two.

### Kernels are `f32`'s — by design (step 114)

A kernel isn't generic, so `nn_gpu` is `f32` only, where `nn` is any
`Float`. An `f64` network would be every kernel again.

### A kernel's name is the package's — by design

A kernel shares its name with its PTX entry, so it's in the package's
namespace with every other function: a kernel `step` beside a host function
`step` is "already defined". The host's are `descend` and `accumulate`.

### Indices in `u64` — unsure

`usize` may be 32 bits as far as the checker knows, so a product of two
dimensions is proved only below 2^32. The kernels take their dimensions as
`u32`s, work out an index as `u64` with `checked_add` and `checked_mul`
(`at(a, b, c)`, `a * b + c`), compare it with a slice's `len() as u64`, and
only then index; a thread whose index fails returns. 64-bit division is
slow on a GPU, a call of its own, so a thread's coordinates come of a
`u32`'s (`split`).

### A sum's last bit — works

Mutating each kernel and running the tests found three changes they
missed: the first of a pool's ties for the last, a mean's `v / n` for `v *
(1 / n)` (the same while `n`, 64, was a power of two), and a ReLU's `-0.0`
for `0.0`. The tests now pool values chosen to tie, mean 7 by 7 images,
and compare a ReLU's output; each of the three fails them.

## Regular expressions — against 0.144.0

`regex`, on bytes, for a grep of T's (t-grep): a
parser, char classes split into UTF-8's byte sequences, an NFA compiled
back to front, and a Pike VM. Each index into the program and into the
haystack is proved, and nothing in it says `with panic`.

### An NFA whose every edge is an instruction — works

`Prog { insts: List<Inst<{ t: usize | t < insts.len() }>> }` is the graph's
shape, and it held a whole compiler. Compiled back to front, whatever an
instruction goes on to is there before it; a loop's `Split` goes in as
`Split(k, k)` and is made what it is with `set` once its body is. The
recursive `node`, which `ensures self.len() >= old(self.len())`, keeps
every index it was given good. The VM's lists of threads,
`List<Thread<{ p: usize | p < on.len() }, { s: usize | s <= at }>>`, prove
each `insts[pc]`, and that a match starts before it ends, with no check.
Splitting a class into UTF-8's sequences, `/` and `%` by constants, checked
as written: a `top > lo` put in for the checker wasn't needed.

Every one of 160,000 random patterns, on random haystacks with bytes that
aren't UTF-8 among them, matches where Rust's `regex` does
(`regex/tests/differential/`). The two bugs there were were found first by
the tests, and neither was T's: `x*` where `x` can match nothing is
`(x+)?`, as Rust compiles it, or a thread that went round the loop taking
nothing is preferred to one that takes something; and the size limit was
looked at before each node only, so the last copy of `(a{1000}){1000}`
went past it.

### A local can't hold indices into what `&mut self` lends — by design

A class's `Ranges` goes on to a chain of instructions for each of its
sequences, made first. A list of the transitions to put in it, built as the
chains are, is refused: "the refinement of a `mut` variable can't name a
measure of what's behind `&mut` `self`, which can change". So the `Ranges`
goes in first, with no transitions, and each is added to it in place
(`add_trans`), as the graph's `add_edge` adds an edge: the struct's
refinement is the one proved again at each `push`.

### A list's refinement, once it's empty — fixed in 0.145.0

```rust,ignore
struct T { at: usize, items: List<{ s: usize | s <= at }> }

fn reset(t: &mut T, at: usize) {
    t.items.clear();
    t.at = at; // error: can't prove `s <= at` for field `items` of `T`
}
```

`clear` ensures `len() == 0`, but what's proved of the list's values again
isn't proved of none. So `Threads::clear` takes an `at` no less than it
had, as a search goes forward, and each search makes its lists of threads
anew, growing their buffers again, where a `Cache` would have kept them:
it keeps only the flags of which instructions are in them, as long as the
program.

Fixed in t 0.145.0 (step 137): a list or a deque known to be empty has
every refinement of its values, as it holds none. `Threads::clear` takes
any `at`, and the `Cache` keeps the four lists of threads, of
`Thread<usize, usize>`, emptied, and takes them to be a search's.

### A measure of another module is a name — by design (step 21)

`Prog::len` is `self.insts.len()`, in `compile`. In `vm`, `prog.len()` and
`prog.insts.len()` aren't known to be equal, though `insts` is `pub`, as a
measure that reads a field is opaque outside its module. So `vm` names
`prog.insts.len()` throughout, and `Nfa`'s `start` is refined by it.

### A slice's length and one more — gap

`i + 1` of an `i <= hay.len()` may overflow as far as the checker knows:
nothing says a slice is shorter than the greatest `usize`, as Rust's are
at most `isize::MAX` bytes. The search steps on only while `pos <
hay.len()`, and takes the end apart. `nn`'s `A sum in a measure` is the
same want.

### `to_digit` says nothing of what it gives — gap

`c.to_digit(10)` is an `Option<u32>` with no `d < 10` in it, so `n * 10 +
d` may overflow; the parser has its own `digit`, an `Option<{ d: u32 | d <
16 }>`. core's could say `d < radix`.

### No sort — fixed in 0.148.0

A class's ranges were put in order by an insertion sort of `class.t`'s own,
as neither core's slices nor alloc's lists sorted. Both do now, and it's
`self.spans.sort_by_key(|s| s.lo)`.

### Speed — works, with literals

Line by line, `Cache::is_match` on each of 92,000 lines (3.6 MB of
t-lang's Rust), compiled with `--release`, took 90 to 140 ms, where `grep
-cP` takes 4 to 5 and Python's `re` 30 to 90: the VM stepped through every
byte, 20 to 25 ns each. Now a search looks first for the literals every
match holds (`literal.t`), with `memchr`, and runs the VM only from where
one is, or not at all where the pattern is nothing but them: t-grep, on
one thread, takes 0.032 s for `-c Checker` over t-lang's 14 MB where it took
0.37, and ripgrep 0.036. A needle is a set of bytes at each place, so `(?i)`
and an alternation of literals are needles too, and each is looked for at
its rarest place, by a table of how often each byte is in text. A pattern
with no literal, as `[A-Za-z0-9_]{5}\s+…`, still stepped the VM through each
byte where a match can start, which a lazy DFA now does in its place (`A
table whose next states are rows of it`, below).

### Eight bytes at a time — works

`memchr` reads a slice as `u64`s and tells a byte that's 0 with `!(((x &
0x7F..) + 0x7F..) | x | 0x7F..)`, all of it checked as written: that eight
bytes shifted into a `u64` fit, as a `u8` is at most 255, and that the sum
can't overflow, as `x & m` is at most `m`. 0.06 ns a byte, a loop over each
0.47, glibc's `memchr`, with vector instructions, 0.016.

### No count of trailing zeros — gap

core has no `trailing_zeros`, `leading_zeros` or `count_ones`, so `memchr`
finds which of eight bytes is the first it's after by multiplying the mask's
lowest bit by `0x0001020304050607` (`first`), where a machine's `tzcnt` is
one instruction.

## A lazy DFA — against 0.144.0

`regex`'s `dfa.t`, after Rust's `regex-automata`'s `hybrid`: the NFA's
threads at a place made a state the first time a search reaches them, a
row of next states for each, found as they're taken. It took t-grep's
`[A-Za-z0-9_]{5}\s+[A-Za-z0-9_]{5}\s+[A-Za-z0-9_]{5}` over Linux's 1.6 GB
from 87 s to 3.5 on one thread, where ripgrep takes 3.4.

### A table whose next states are rows of it — works

```rust,ignore
stride: { n: usize | n >= 1 && n <= 257 },
class: [{ c: usize | c < stride }; 256],
trans: List<{ v: usize | v >= UNKNOWN
    || (v < TAG && v + stride <= trans.len())
    || (v >= TAG && v - TAG + stride <= trans.len()) }>,
```

A list refined by its own length, and an array by a field beside it,
were taken as written, and they prove the search's every step:
`self.trans[sid + self.class[hay[pos] as usize]]`, with `sid + stride <=
trans.len()` the loop's invariant, compiles to a loop of ten instructions
with no check, 1.2 ns a byte, about how long its two loads take, one
waiting on the other. What makes a state, a few hundred lines that push
rows, clear the table and give up, is proved each place it writes too;
where the proof would need what a `Map` holds, or whether the table was
cleared while the next state was made, it's a check at run time.

### No identity — gap

A `Cache` keeps the DFAs of the last regex it searched for, and has to
know whether the next is that one. T has no `Rc`, no address to compare
and no `ptr_eq`, and a count of regexes made, in a `global`, would make
`Regex::new` say it touches one. So a regex carries a 64-bit fingerprint
of its pattern and options (FNV-1a, finished as splitmix64 is), and the
DFA is rebuilt when it, or the program's length, differs. Two patterns
with one fingerprint, made to, would share a DFA.

### A list's refinement, once it's empty — gap, again

The DFA's lists of instructions, `List<{ p: usize | p < seen.len() }>`,
couldn't be filled after `seen` was made as long as the program: the
struct is made whole, each list empty, `seen` with it. Clearing the
table assigns new lists, as `clear()` on each wouldn't let a later
assignment to what they name be proved.

### A refinement has no name — gap

`trans`'s refinement is written out in the field, and again in what
`next` gives: a type alias can't take an expression, `Next<trans.len()>`,
and one that names a field can't be written outside the struct.

### Every local zeroed where its function starts — gap

T's C sets each local of a function to zero where the function starts,
so that nothing reads what was never written. `dfa::is_match` had a
`Dfa`, 4 KB with its two arrays of a byte's class, made only when the
regex changes, `cache.fwd = Dfa::new(..)`; clang zeroed it on every call
all the same, a `memset` of 4 KB for each line t-grep searched. Line by
line over Linux's tree that was 4.6 s where 3.5 is the search, and `-c
-v e` over t-lang's, where a literal answers and no DFA is made, 0.055
where it was 0.048 without the DFA, and is 0.047 now. Made in a method of its own, `Dfa::renew`, whose
locals are set where it's called, it costs nothing. It had also made
rows of a column for each class of bytes, eight for the pattern above,
look slower than 257 columns, whose `Dfa` was smaller: over one 157 MB
file both search at 1.2 ns a byte, and the classes keep 25 times the
states in a cache's 4 MB.
