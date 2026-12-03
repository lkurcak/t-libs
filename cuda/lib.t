//! The GPU, through CUDA's driver API, `libcuda`: devices, contexts,
//! kernels loaded from PTX, buffers of the GPU's memory, and launches.
//!
//! ```text
//! #[kernel]
//! fn add(_: usize, c: &mut f32, a: &f32, b: &f32) with {} { *c = *a + *b; }
//!
//! let ctx = Context::new(Device::get(0)?)?;
//! let module = Module::load(&ctx, core::gpu::ptx())?; // the package's kernels
//! let add = module.function(c"add")?;
//! let a = Buffer::from_slice(&ctx, xs)?;              // copies of the host's values
//! let b = Buffer::from_slice(&ctx, ys)?;
//! let mut c: Buffer<f32> = Buffer::zeros(&ctx, n)?;
//! add.run(n, &[c.write(), a.read(), b.read()])?;      // a thread for each of `n`
//! c.copy_to(out)?;                                    // waits for the kernel
//! ```
//!
//! A kernel is a function of T's, `#[kernel]`, which `t build` compiles to
//! PTX (docs/114-kernels.md of t-lang), or PTX written by hand, launched
//! with `launch`, given each buffer's `address()`.
//!
//! Nothing here is `unsafe` to use. A kernel reads and writes the GPU's
//! memory, never the host's: what it writes reaches a program only through
//! `copy_to`, into `Plain` values, every pattern of whose bytes is one
//! (docs/113-plain.md of t-lang). And `launch` checks its arguments against
//! what the kernel says it takes, how many and how big each, so CUDA reads
//! nothing of the host's but them.
//!
//! The package links `libcuda` (`links = ["cuda"]`), which NVIDIA's driver
//! installs: no toolkit, no NVRTC. A kernel is PTX, NVIDIA's assembly
//! language, which the driver compiles for the GPU it finds. A context stays
//! on the thread that made it, and each call made with it makes it that
//! thread's current one, so none of these types is `Send`. It needs a
//! driver of CUDA 12.4 or later, 550 or later, for `cuFuncGetParamInfo`.
#![warn(implicit_panics)]

use alloc::list::List;
use alloc::string::String;
use core::ffi::{CStr, Ptr};
use core::fmt::{Display, Write};
use core::mem::{Plain, size_of};
use core::num::checked_mul;

/// What `cuCtxCreate` makes, `cuModuleLoadData` loads and
/// `cuModuleGetFunction` finds: CUDA's own, which T never sees inside.
struct CuContext {}
struct CuModule {}
struct CuFunction {}

extern fn cuInit(flags: u32) -> i32;
extern fn cuGetErrorName(status: i32, name: &mut Ptr<u8>) -> i32;
extern fn cuDeviceGetCount(count: &mut i32) -> i32;
extern fn cuDeviceGet(device: &mut i32, ordinal: i32) -> i32;
extern fn cuDeviceGetName(
    name: &mut [u8],
    len: { n: i32 | n >= 0 && n <= name.len() },
    device: i32,
) -> i32;
extern fn cuDeviceGetAttribute(value: &mut i32, attribute: i32, device: i32) -> i32;
extern fn cuCtxCreate_v2(ctx: &mut Ptr<CuContext>, flags: u32, device: i32) -> i32;
extern fn cuCtxDestroy_v2(ctx: Ptr<CuContext>) -> i32;
extern fn cuCtxSetCurrent(ctx: Ptr<CuContext>) -> i32;
extern fn cuCtxSynchronize() -> i32;
extern fn cuModuleLoadData(module: &mut Ptr<CuModule>, image: CStr) -> i32;
extern fn cuModuleUnload(module: Ptr<CuModule>) -> i32;
extern fn cuModuleGetFunction(f: &mut Ptr<CuFunction>, module: Ptr<CuModule>, name: CStr) -> i32;
extern fn cuFuncGetParamInfo(
    f: Ptr<CuFunction>,
    index: usize,
    offset: &mut usize,
    size: &mut usize,
) -> i32;
extern fn cuMemAlloc_v2(at: &mut u64, bytes: usize) -> i32;
extern fn cuMemFree_v2(at: u64) -> i32;
extern fn cuMemsetD8_v2(at: u64, value: u8, bytes: usize) -> i32;
extern fn cuMemcpyHtoD_v2<T: Plain>(
    dst: u64,
    src: &[T],
    bytes: { n: usize | n <= src.byte_len() },
) -> i32;
extern fn cuMemcpyDtoH_v2<T: Plain>(
    dst: &mut [T],
    src: u64,
    bytes: { n: usize | n <= dst.byte_len() },
) -> i32;
extern fn cuLaunchKernel(
    f: Ptr<CuFunction>,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    shared: u32,
    stream: Ptr<u8>,
    params: &[Ptr<u8>],
    extra: Ptr<Ptr<u8>>,
) -> i32;

/// CUDA's statuses this package names: success, a value it doesn't take,
/// and too little memory.
const SUCCESS: i32 = 0;
const INVALID_VALUE: i32 = 1;
const OUT_OF_MEMORY: i32 = 2;

/// `cuDeviceGetAttribute`'s numbers for a compute capability's two parts.
const CAPABILITY_MAJOR: i32 = 75;
const CAPABILITY_MINOR: i32 = 76;

/// More parameters than a kernel can have: CUDA's limit is 32,764 bytes of
/// them.
const MOST_PARAMS: usize = 8192;

/// What went wrong.
#[derive(Copy, Discard, Debug, Eq)]
export enum Error {
    /// A status of CUDA's that isn't success, by its number in `cuda.h`:
    /// `name` says which.
    Cuda(i32),
    /// A launch's arguments aren't what its kernel takes: as many as its
    /// parameters, each as big as its parameter.
    Arguments,
}

impl Error {
    /// CUDA's name for it, as `CUDA_ERROR_INVALID_VALUE`, or what it is.
    export fn name(&self) -> &'static str {
        match *self {
            Error::Cuda(status) => {
                let mut at = Ptr::null();
                // SAFETY: `cuGetErrorName` writes the address of a string
                // of its own, which it never frees nor changes, or NULL.
                let found = unsafe { cuGetErrorName(status, &mut at) };
                if found != SUCCESS || at.is_null() {
                    return "an unknown status of CUDA's";
                }
                // SAFETY: as above: a C string of CUDA's, there for good.
                let name: CStr<'static> = unsafe { CStr::from_ptr(at) };
                match name.to_str() {
                    Some(s) => s,
                    None => "an unknown status of CUDA's",
                }
            },
            Error::Arguments => "the arguments aren't what the kernel takes",
        }
    }
}

/// Its name: `CUDA_ERROR_INVALID_PTX`.
impl Display for Error {
    fn fmt<W: Write>(&self, w: &mut W) -> Result<(), W::Error> with W::e {
        w.write_str(self.name())
    }
}

/// `Ok` if CUDA's status `r` is success.
fn status(r: i32) -> Result<(), Error> {
    match r == SUCCESS {
        true => Ok(()),
        false => Err(Error::Cuda(r)),
    }
}

/// Starts CUDA, if nothing has: every call of the driver's needs it first.
fn init() -> Result<(), Error> {
    // SAFETY: `cuInit` takes flags, which must be 0, and may be called
    // again.
    status(unsafe { cuInit(0) })
}

/// A GPU CUDA can use, by its number, from 0.
#[derive(Copy, Discard, Debug, Eq)]
export struct Device { ordinal: i32 }

impl Device {
    /// How many GPUs CUDA can use.
    export fn count() -> Result<i32, Error> {
        init()?;
        let mut n = 0;
        // SAFETY: `cuDeviceGetCount` writes the count, an `int`.
        status(unsafe { cuDeviceGetCount(&mut n) })?;
        Ok(n)
    }

    /// GPU `n`, if there's one: from 0 to `count() - 1`.
    export fn get(n: i32) -> Result<Device, Error> {
        init()?;
        let mut ordinal = 0;
        // SAFETY: `cuDeviceGet` writes the device's handle, an `int`.
        status(unsafe { cuDeviceGet(&mut ordinal, n) })?;
        Ok(Device { ordinal })
    }

    /// Its name, as its maker gives it: `NVIDIA GeForce RTX 5070`.
    export fn name(&self) -> Result<String, Error> with alloc {
        let mut buf = [0u8; 256];
        // SAFETY: `cuDeviceGetName` writes at most `len` bytes, the last a
        // 0.
        status(unsafe { cuDeviceGetName(buf.as_mut_slice(), 256, self.ordinal) })?;
        let name = match CStr::from_bytes(buf.as_slice()) {
            Some(c) => c.to_str(),
            None => None,
        };
        Ok(String::from(name.unwrap_or("")))
    }

    /// Its compute capability, which says what PTX it can run: `(12, 0)` for
    /// an RTX 5070.
    export fn capability(&self) -> Result<(i32, i32), Error> {
        let (mut major, mut minor) = (0, 0);
        // SAFETY: `cuDeviceGetAttribute` writes the attribute, an `int`.
        unsafe {
            status(cuDeviceGetAttribute(&mut major, CAPABILITY_MAJOR, self.ordinal))?;
            status(cuDeviceGetAttribute(&mut minor, CAPABILITY_MINOR, self.ordinal))?;
        }
        Ok((major, minor))
    }
}

/// A context of CUDA's on a GPU: what its memory and its kernels are of.
/// It stays on the thread that made it, and each call made with it makes
/// it current first, so a thread can have several. Dropping it frees all
/// of it, after what borrows it, its modules and buffers.
export struct Context { ctx: Ptr<CuContext> }

impl Context {
    /// A context on `device`, current on this thread.
    export fn new(device: Device) -> Result<Context, Error> {
        let mut ctx = Ptr::null();
        // SAFETY: `cuCtxCreate` writes the context's handle.
        status(unsafe { cuCtxCreate_v2(&mut ctx, 0, device.ordinal) })?;
        Ok(Context { ctx })
    }

    /// Waits for everything launched to end, and says how the first that
    /// failed did, if one did.
    export fn synchronize(&self) -> Result<(), Error> {
        enter(self.ctx)?;
        // SAFETY: it waits for the current context, which is this one.
        status(unsafe { cuCtxSynchronize() })
    }
}

/// Makes `ctx` the thread's current context: what CUDA loads modules
/// into, allocates in, and waits for.
fn enter(ctx: Ptr<CuContext>) -> Result<(), Error> {
    // SAFETY: `ctx` is a live context's, as whatever holds it borrows the
    // `Context`.
    status(unsafe { cuCtxSetCurrent(ctx) })
}

impl Discard for Context {
    fn discard(self) {
        // SAFETY: the context is this one's, destroyed once, after all
        // that borrowed it is dropped. A failure leaves nothing to do.
        let _ = unsafe { cuCtxDestroy_v2(self.ctx) };
    }
}

/// Kernels CUDA loaded from PTX, into a context.
export struct Module<'c> { module: Ptr<CuModule>, ctx: &'c Context }

impl<'c> Module<'c> {
    /// The kernels of `ptx`, PTX's text, which the driver compiles for the
    /// GPU: `Err` if it can't.
    export fn load(ctx: &'c Context, ptx: CStr) -> Result<Module<'c>, Error> {
        enter(ctx.ctx)?;
        let mut module = Ptr::null();
        // SAFETY: `cuModuleLoadData` reads the text up to its 0, and writes
        // the module's handle.
        status(unsafe { cuModuleLoadData(&mut module, ptx) })?;
        Ok(Module { module, ctx })
    }

    /// The kernel called `name`, which knows how many parameters it takes,
    /// and how big each is.
    export fn function(&self, name: CStr) -> Result<Function<'_>, Error> with alloc {
        let mut f = Ptr::null();
        // SAFETY: `cuModuleGetFunction` reads the name up to its 0, and
        // writes the kernel's handle.
        status(unsafe { cuModuleGetFunction(&mut f, self.module, name) })?;
        let mut sizes = List::new();
        let mut i: usize = 0;
        while i < MOST_PARAMS {
            let (mut offset, mut size) = (0, 0);
            // SAFETY: `cuFuncGetParamInfo` writes parameter `i`'s offset and
            // size, or gives back `INVALID_VALUE` if there's none.
            let r = unsafe { cuFuncGetParamInfo(f, i, &mut offset, &mut size) };
            if r == INVALID_VALUE {
                break;
            }
            status(r)?;
            sizes.push(size);
            i += 1;
        }
        Ok(Function { f, sizes, ctx: self.ctx.ctx, module: &self.module })
    }
}

impl<'c> Discard for Module<'c> {
    fn discard(self) {
        if enter(self.ctx.ctx).is_ok() {
            // SAFETY: the module is this one's, unloaded once, from its
            // context, after its functions, which borrow it, are dropped.
            // A failure leaves nothing to do.
            let _ = unsafe { cuModuleUnload(self.module) };
        }
    }
}

/// A kernel of a module's, which a launch runs on the GPU.
#[derive(Discard)]
export struct Function<'m> {
    f: Ptr<CuFunction>,
    sizes: List<usize>,
    ctx: Ptr<CuContext>,
    module: &'m Ptr<CuModule>,
}

impl<'m> Function<'m> {
    /// How many parameters it takes.
    export fn params(&self) -> usize { self.sizes.len() }

    /// Runs it for each index below `n`, a kernel of T's, in blocks of 256
    /// threads: given `args`, as `launch` is. A thread whose index is past
    /// a buffer it's given an element of does nothing, so `n` is the length
    /// of the shortest, or less. `Error::Arguments` if `n` needs more than
    /// 2^31 - 1 blocks, the most a grid has.
    export fn run(&self, n: usize, args: &[Arg<'_>]) -> Result<(), Error> with alloc {
        let blocks = n / 256 + if n % 256 > 0 { 1 } else { 0 };
        if blocks == 0 {
            return Ok(());
        }
        if blocks > 2147483647 {
            return Err(Error::Arguments);
        }
        self.launch((blocks as u32, 1, 1), (256, 1, 1), args)
    }

    /// Runs it, in `grid` blocks of `block` threads each, in three
    /// dimensions, given `args`: as many as it has parameters, each as big
    /// as its parameter, which CUDA copies as it starts, or else
    /// `Error::Arguments`. It returns once the launch is queued: whatever
    /// waits for the context, a copy out of a buffer or `synchronize`,
    /// waits for it, and says if it failed.
    export fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[Arg<'_>],
    ) -> Result<(), Error> with alloc {
        let sizes = self.sizes.as_slice();
        if args.len() != sizes.len() {
            return Err(Error::Arguments);
        }
        let mut at = List::new();
        for i in 0..args.len() {
            if args[i].size != sizes[i] {
                return Err(Error::Arguments);
            }
            at.push(args[i].at);
        }
        enter(self.ctx)?;
        // SAFETY: CUDA reads each parameter's size of bytes at the address
        // given for it, which is an argument of that many, as checked, lent
        // for this call; the kernel runs on the GPU, where it reads and
        // writes only the GPU's memory.
        status(unsafe {
            cuLaunchKernel(
                self.f,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                Ptr::null(),
                at.as_slice(),
                Ptr::null(),
            )
        })
    }
}

/// An argument of a kernel's: a value of the host's, which CUDA copies as
/// a launch starts, as many bytes as it takes.
#[derive(Copy, Discard)]
export struct Arg<'a> { at: Ptr<u8>, size: usize, lent: &'a [u8] }

impl<'a> Arg<'a> {
    /// `x`, as an argument.
    export fn of<T: Plain>(x: &'a T) -> Arg<'a> {
        Arg { at: Ptr::to(x).cast(), size: size_of::<T>(), lent: core::slice::empty() }
    }
}

/// `len` values of `T` in the GPU's memory, in a context: what a kernel
/// reads and writes. Dropping it frees them.
export struct Buffer<'c, T> {
    at: u64,
    len: usize,
    /// Its address and length, as a kernel of T's takes a buffer: a
    /// slice's, `&[T]`, as T compiles one.
    slice: [u64; 2],
    ctx: &'c Context,
}

impl<'c, T> Buffer<'c, T> {
    /// How many values it has.
    #[measure]
    export fn len(&self) -> usize { self.len }

    /// Its address, a kernel's argument, for PTX written by hand.
    export fn address(&self) -> Arg<'_> { Arg::of(&self.at) }

    /// It, for a kernel of T's to read: a whole buffer, `&[T]`, or the
    /// thread's own element, `&T`.
    export fn read(&self) -> Arg<'_> { Arg::of(&self.slice) }

    /// It, for a kernel of T's to write: the thread's own element, `&mut
    /// T`. It's borrowed as long as the argument is, so no other argument
    /// of the launch reads it.
    export fn write(&mut self) -> Arg<'_> ensures self.len() == old(self.len()) {
        Arg::of(&self.slice)
    }
}

impl<'c, T: Plain> Buffer<'c, T> {
    /// `len` values whose bytes are all 0: `0` or `0.0`.
    export fn zeros(
        ctx: &'c Context,
        len: usize,
    ) -> Result<{ b: Buffer<'c, T> | b.len() == len }, Error> {
        let Some(bytes) = checked_mul(len, size_of::<T>()) else {
            return Err(Error::Cuda(OUT_OF_MEMORY));
        };
        let mut at = 0;
        if bytes > 0 {
            enter(ctx.ctx)?;
            // SAFETY: `cuMemAlloc` writes the address of `bytes` bytes of
            // the GPU's, then `cuMemsetD8` sets each to 0.
            unsafe {
                status(cuMemAlloc_v2(&mut at, bytes))?;
                if let Err(e) = status(cuMemsetD8_v2(at, 0, bytes)) {
                    let _ = cuMemFree_v2(at);
                    return Err(e);
                }
            }
        }
        let slice = [at, len as u64];
        Ok(Buffer { at, len, slice, ctx })
    }

    /// Copies of `src`'s values.
    export fn from_slice(
        ctx: &'c Context,
        src: &[T],
    ) -> Result<{ b: Buffer<'c, T> | b.len() == src.len() }, Error> {
        let mut b = Buffer::zeros(ctx, src.len())?;
        b.copy_from(src)?;
        Ok(b)
    }

    /// Puts copies of `src`'s values in it, as many as it has.
    export fn copy_from(&mut self, src: { s: &[T] | s.len() == self.len() }) -> Result<(), Error>
    ensures
        self.len() == old(self.len()),
    {
        let bytes = src.byte_len();
        if bytes == 0 {
            return Ok(());
        }
        enter(self.ctx.ctx)?;
        // SAFETY: `cuMemcpyHtoD` reads `bytes` bytes of `src`, and writes
        // as many at the buffer's address, which has `len` values of `T`,
        // as many as `src`.
        status(unsafe { cuMemcpyHtoD_v2(self.at, src, bytes) })
    }

    /// Puts copies of its values in `dst`, after what was launched before
    /// has ended.
    export fn copy_to(&self, dst: { d: &mut [T] | d.len() == self.len() }) -> Result<(), Error> {
        let bytes = dst.byte_len();
        if bytes == 0 {
            return Ok(());
        }
        enter(self.ctx.ctx)?;
        // SAFETY: `cuMemcpyDtoH` reads `bytes` bytes at the buffer's
        // address, which has as many, and writes them in `dst`'s values,
        // which are `Plain`: whatever they are, they're values of `T`.
        status(unsafe { cuMemcpyDtoH_v2(dst, self.at, bytes) })
    }
}

impl<'c, T> Discard for Buffer<'c, T> {
    fn discard(self) {
        if self.len > 0 && self.at != 0 && enter(self.ctx.ctx).is_ok() {
            // SAFETY: the memory is this buffer's, freed once, in its
            // context.
            let _ = unsafe { cuMemFree_v2(self.at) };
        }
    }
}
