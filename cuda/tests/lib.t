//! Uses the GPU as a dependent would: a vector added, a matrix product
//! the same to the bit as `matrix::mul`'s, which adds in the same order,
//! and what a launch refuses. They need an NVIDIA GPU and its driver, so CI,
//! which has neither, only checks them: `t test cuda/tests/lib.t` runs them.

use cuda::{Arg, Buffer, Context, Device, Error, Function, Module};
use matrix::{Matrix, mul};
use rand::Rng;

/// `c[i] = a[i] + b[i]`, for each `i < n`, a thread each.
const VADD: core::ffi::CStr = c"
.version 7.0
.target sm_50
.address_size 64

.visible .entry vadd(.param .u64 a, .param .u64 b, .param .u64 c, .param .u32 n)
{
    .reg .pred p;
    .reg .b32 r<5>;
    .reg .b64 rd<10>;
    .reg .f32 f<4>;

    ld.param.u64 rd1, [a];
    ld.param.u64 rd2, [b];
    ld.param.u64 rd3, [c];
    ld.param.u32 r1, [n];
    mov.u32 r2, %ctaid.x;
    mov.u32 r3, %ntid.x;
    mov.u32 r4, %tid.x;
    mad.lo.s32 r2, r2, r3, r4;
    setp.ge.u32 p, r2, r1;
    @p bra DONE;
    cvta.to.global.u64 rd4, rd1;
    cvta.to.global.u64 rd5, rd2;
    cvta.to.global.u64 rd6, rd3;
    mul.wide.u32 rd7, r2, 4;
    add.s64 rd8, rd4, rd7;
    ld.global.f32 f1, [rd8];
    add.s64 rd8, rd5, rd7;
    ld.global.f32 f2, [rd8];
    add.rn.f32 f3, f1, f2;
    add.s64 rd8, rd6, rd7;
    st.global.f32 [rd8], f3;
DONE:
    ret;
}
";

/// `c = a b`, `a` `m` by `k`, `b` `k` by `n`, row by row, a thread for each
/// element of `c`: `a[i][kk] * b[kk][j]` added to 0, `kk` from 0 up, each
/// product rounded, then each sum, as `matrix::mul` does. An explicit
/// rounding, `.rn`, keeps the compiler from fusing the two.
const MATMUL: core::ffi::CStr = c"
.version 7.0
.target sm_50
.address_size 64

.visible .entry matmul(
    .param .u64 pa, .param .u64 pb, .param .u64 pc,
    .param .u32 pm, .param .u32 pn, .param .u32 pk)
{
    .reg .pred p;
    .reg .b32 r<16>;
    .reg .b64 rd<8>;
    .reg .f32 f<4>;

    ld.param.u64 rd1, [pa];
    ld.param.u64 rd2, [pb];
    ld.param.u64 rd3, [pc];
    ld.param.u32 r1, [pm];
    ld.param.u32 r2, [pn];
    ld.param.u32 r3, [pk];
    cvta.to.global.u64 rd1, rd1;
    cvta.to.global.u64 rd2, rd2;
    cvta.to.global.u64 rd3, rd3;
    mov.u32 r4, %ctaid.y;
    mov.u32 r5, %ntid.y;
    mov.u32 r6, %tid.y;
    mad.lo.u32 r4, r4, r5, r6;
    mov.u32 r7, %ctaid.x;
    mov.u32 r8, %ntid.x;
    mov.u32 r9, %tid.x;
    mad.lo.u32 r7, r7, r8, r9;
    setp.ge.u32 p, r4, r1;
    @p bra DONE;
    setp.ge.u32 p, r7, r2;
    @p bra DONE;
    mov.f32 f1, 0f00000000;
    mov.u32 r10, 0;
    mul.lo.u32 r11, r4, r3;
    mul.wide.u32 rd4, r11, 4;
    add.s64 rd4, rd1, rd4;
    mul.wide.u32 rd5, r7, 4;
    add.s64 rd5, rd2, rd5;
    mul.wide.u32 rd6, r2, 4;
LOOP:
    setp.ge.u32 p, r10, r3;
    @p bra STORE;
    ld.global.f32 f2, [rd4];
    ld.global.f32 f3, [rd5];
    mul.rn.f32 f2, f2, f3;
    add.rn.f32 f1, f1, f2;
    add.s64 rd4, rd4, 4;
    add.s64 rd5, rd5, rd6;
    add.u32 r10, r10, 1;
    bra LOOP;
STORE:
    mad.lo.u32 r12, r4, r2, r7;
    mul.wide.u32 rd7, r12, 4;
    add.s64 rd7, rd3, rd7;
    st.global.f32 [rd7], f1;
DONE:
    ret;
}
";

/// PTX with a mistake: `ld.f32` of no address.
const BROKEN: core::ffi::CStr = c"
.version 7.0
.target sm_50
.address_size 64

.visible .entry k()
{
    .reg .f32 f;
    ld.f32 f;
    ret;
}
";

/// A matrix `rows` by `cols` of values from -1 to 1.
fn random(
    rng: &mut Rng,
    rows: usize,
    cols: usize,
) -> { m: Matrix<f32> | m.rows() == rows && m.cols() == cols } {
    let mut m = Matrix::zeros(rows, cols);
    let s = m.as_mut_slice();
    for i in 0..s.len() {
        let bits = (rng.u64() >> 40) as u32;
        s[i] = bits as f32 / 8388608.0 - 1.0;
    }
    m
}

#[test]
fn a_device() -> Result<(), Error> {
    assert(Device::count()? > 0);
    let d = Device::get(0)?;
    assert(d.name()?.len() > 0);
    let (major, _) = d.capability()?;
    assert(major >= 5);
    Ok(())
}

#[test]
fn vectors_add() -> Result<(), Error> {
    let ctx = Context::new(Device::get(0)?)?;
    let module = Module::load(&ctx, VADD)?;
    let vadd = module.function(c"vadd")?;
    assert(vadd.params() == 4);
    let mut xs = [0.0f32; 1000];
    let mut ys = [0.0f32; 1000];
    for i in 0..1000 {
        xs[i] = i as f32;
        ys[i] = 0.5 * i as f32;
    }
    let a = Buffer::from_slice(&ctx, xs.as_slice())?;
    let b = Buffer::from_slice(&ctx, ys.as_slice())?;
    let c: Buffer<f32> = Buffer::zeros(&ctx, 1000)?;
    let n = 1000u32;
    vadd.launch((4, 1, 1), (256, 1, 1), &[a.arg(), b.arg(), c.arg(), Arg::of(&n)])?;
    let mut zs = [0.0f32; 1000];
    c.copy_to(zs.as_mut_slice())?;
    for i in 0..1000 {
        assert(zs[i] == xs[i] + ys[i]);
    }
    Ok(())
}

/// Whether `a b` on the GPU is `matrix::mul`'s, `a` `m` by `k` and `b` `k`
/// by `n`, to the bit.
fn same_product(
    rng: &mut Rng,
    matmul: &Function<'_>,
    ctx: &Context,
    m: usize,
    k: usize,
    n: usize,
) -> Result<bool, Error> {
    let a = random(rng, m, k);
    let b = random(rng, k, n);
    let want = mul(&a, &b);
    let ga = Buffer::from_slice(ctx, a.as_slice())?;
    let gb = Buffer::from_slice(ctx, b.as_slice())?;
    let gc: Buffer<f32> = Buffer::zeros(ctx, m * n)?;
    let (m32, n32, k32) = (m as u32, n as u32, k as u32);
    let args = [ga.arg(), gb.arg(), gc.arg(), Arg::of(&m32), Arg::of(&n32), Arg::of(&k32)];
    matmul.launch((n32 / 16 + 1, m32 / 16 + 1, 1), (16, 16, 1), args.as_slice())?;
    let mut got: Matrix<f32> = Matrix::zeros(m, n);
    gc.copy_to(got.as_mut_slice())?;
    let (g, w) = (got.as_slice(), want.as_slice());
    for i in 0..g.len() {
        if g[i].to_bits() != w[i].to_bits() {
            return Ok(false);
        }
    }
    Ok(true)
}

#[test]
fn products_are_the_cpus() -> Result<(), Error> {
    let mut rng = Rng::new(113);
    let ctx = Context::new(Device::get(0)?)?;
    let module = Module::load(&ctx, MATMUL)?;
    let matmul = module.function(c"matmul")?;
    assert(same_product(&mut rng, &matmul, &ctx, 37, 53, 29)?);
    assert(same_product(&mut rng, &matmul, &ctx, 1, 1, 1)?);
    assert(same_product(&mut rng, &matmul, &ctx, 1, 784, 128)?);
    assert(same_product(&mut rng, &matmul, &ctx, 200, 300, 70)?);
    assert(same_product(&mut rng, &matmul, &ctx, 64, 1, 250)?);
    Ok(())
}

/// Adds `xs` to itself on the GPU, in `ctx`'s module `module`.
fn doubled(ctx: &Context, module: &Module<'_>) -> Result<f32, Error> {
    let vadd = module.function(c"vadd")?;
    let xs = [1.0f32, 2.0, 3.0];
    let a = Buffer::from_slice(ctx, xs.as_slice())?;
    let n = 3u32;
    vadd.launch((1, 1, 1), (32, 1, 1), &[a.arg(), a.arg(), a.arg(), Arg::of(&n)])?;
    let mut ys = [0.0f32; 3];
    a.copy_to(ys.as_mut_slice())?;
    Ok(ys[0] + ys[1] + ys[2])
}

#[test]
fn contexts_are_each_their_own() -> Result<(), Error> {
    let d = Device::get(0)?;
    let first = Context::new(d)?;
    // Made after `first`, so current: but `first`'s module is `first`'s,
    // and outlives it.
    let module = {
        let second = Context::new(d)?;
        let m = Module::load(&first, VADD)?;
        assert(doubled(&second, &Module::load(&second, VADD)?)? == 12.0);
        m
    };
    assert(doubled(&first, &module)? == 12.0);
    Ok(())
}

#[test]
fn launches_check_their_arguments() -> Result<(), Error> {
    let ctx = Context::new(Device::get(0)?)?;
    let module = Module::load(&ctx, VADD)?;
    let vadd = module.function(c"vadd")?;
    let a: Buffer<f32> = Buffer::zeros(&ctx, 4)?;
    let n = 4u32;
    // Three of four.
    let few = vadd.launch((1, 1, 1), (4, 1, 1), &[a.arg(), a.arg(), a.arg()]);
    assert(few == Err(Error::Arguments));
    // A `u64` where it takes a `u32`.
    let wide = 4u64;
    let big = vadd.launch((1, 1, 1), (4, 1, 1), &[a.arg(), a.arg(), a.arg(), Arg::of(&wide)]);
    assert(big == Err(Error::Arguments));
    vadd.launch((1, 1, 1), (4, 1, 1), &[a.arg(), a.arg(), a.arg(), Arg::of(&n)])?;
    ctx.synchronize()
}

#[test]
fn bad_ptx_is_an_error() -> Result<(), Error> {
    let ctx = Context::new(Device::get(0)?)?;
    let none = Module::load(&ctx, c"not PTX");
    let wrong = Module::load(&ctx, BROKEN);
    match (none, wrong) {
        (Err(a), Err(b)) => {
            assert(a.name() == "CUDA_ERROR_INVALID_IMAGE");
            assert(b.name() == "CUDA_ERROR_INVALID_PTX");
        },
        _ => assert(false),
    }
    Ok(())
}
