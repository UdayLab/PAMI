"""Run the CUDA C source of a kernel on the CPU (a test helper for the GPU miners; it needs g++).

The source string that a miner hands to ``cupy.RawKernel`` or ``pycuda.compiler.SourceModule`` is compiled
unchanged with g++ behind a shim header that defines the CUDA qualifiers, the built-in index variables, the
atomics and the bit intrinsics, and the kernel is called through ctypes once per thread of the launch grid that the
host code computed. The threads of a block run as coroutines (``ucontext``) on one CPU thread: each runs until it
reaches ``__syncthreads()`` or returns, and a barrier is released when every thread of the block that has not
returned has reached it, so that the lock-step phases of a block are emulated exactly. ``__shared__`` variables
are static locals, shared by the threads of a block (the blocks run one after the other). Dynamic shared memory
(``extern __shared__``) and warp intrinsics are not supported and fail to compile.

``fakeCupy()`` and ``fakePycuda()`` return NumPy-backed stand-ins for the parts of CuPy and PyCUDA that the miners
use; their kernel objects route the launches to the compiled CPU version.
"""
import ctypes
import hashlib
import os
import re
import shutil
import subprocess
import sys
import types

import numpy as np
import tempfile

CACHE = os.environ.get("PAMI_CUDASHIM_CACHE") or os.path.join(tempfile.gettempdir(), "pami_cudashim_%s" % getattr(os, "getuid", os.getpid)())

SHIM = r'''
#ifdef __APPLE__             /* macOS declares ucontext only for _XOPEN_SOURCE, which hides the rest without the other */
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ucontext.h>
#include <utility>
#include <type_traits>
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __shared__ static
struct shimDim3 { unsigned int x, y, z; };
static shimDim3 threadIdx, blockIdx, blockDim, gridDim;
struct shimThread { ucontext_t ctx; int done; unsigned int x, y, z; };
static ucontext_t shimScheduler;
static shimThread *shimThreads = 0;
static char *shimStacks = 0;
static int shimCurrent = 0;
static long long shimBarriers = 0;
static void (*shimBody)(void) = 0;
#ifndef SHIM_STACK
#define SHIM_STACK (128 * 1024)
#endif
static void shimSetThread(int i) {
    shimCurrent = i;
    threadIdx.x = shimThreads[i].x; threadIdx.y = shimThreads[i].y; threadIdx.z = shimThreads[i].z;
}
static void __syncthreads() {
    int me = shimCurrent;
    shimBarriers++;
    swapcontext(&shimThreads[me].ctx, &shimScheduler);
    shimSetThread(me);
}
static void shimEntry(int i) {
    shimSetThread(i);
    shimBody();
    shimThreads[i].done = 1;
}
static void shimRun(unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, void (*body)(void)) {
    int n = (int)(bx * by * bz);
    shimBody = body;
    shimThreads = (shimThread *)calloc(n, sizeof(shimThread));
    shimStacks = (char *)malloc((size_t)n * SHIM_STACK);
    gridDim.x = gx; gridDim.y = gy; gridDim.z = gz;
    blockDim.x = bx; blockDim.y = by; blockDim.z = bz;
    for (unsigned z = 0; z < gz; z++) for (unsigned y = 0; y < gy; y++) for (unsigned x = 0; x < gx; x++) {
        blockIdx.x = x; blockIdx.y = y; blockIdx.z = z;
        int i = 0;
        for (unsigned tz = 0; tz < bz; tz++) for (unsigned ty = 0; ty < by; ty++) for (unsigned tx = 0; tx < bx; tx++, i++) {
            shimThread *t = &shimThreads[i];
            t->done = 0; t->x = tx; t->y = ty; t->z = tz;
            getcontext(&t->ctx);
            t->ctx.uc_stack.ss_sp = shimStacks + (size_t)i * SHIM_STACK;
            t->ctx.uc_stack.ss_size = SHIM_STACK;
            t->ctx.uc_link = &shimScheduler;
            makecontext(&t->ctx, (void (*)(void))shimEntry, 1, i);
        }
        // one phase runs every live thread up to its next barrier or its end
        for (;;) {
            int live = 0;
            for (i = 0; i < n; i++) {
                if (shimThreads[i].done) continue;
                shimSetThread(i);
                swapcontext(&shimScheduler, &shimThreads[i].ctx);
                if (!shimThreads[i].done) live++;
            }
            if (!live) break;
        }
    }
    free(shimThreads); free(shimStacks); shimThreads = 0; shimStacks = 0;
}
template <typename... P, size_t... I>
static void shimCallImpl(void (*f)(P...), void **a, std::index_sequence<I...>) {
    f(*(typename std::remove_cv<typename std::remove_reference<P>::type>::type *)a[I]...);
}
template <typename... P>
static void shimCall(void (*f)(P...), void **a) { shimCallImpl(f, a, std::index_sequence_for<P...>{}); }
static void **shimArgs = 0;
static inline unsigned int atomicAdd(unsigned int *a, unsigned int v) { unsigned int o = *a; *a += v; return o; }
static inline int atomicAdd(int *a, int v) { int o = *a; *a += v; return o; }
static inline unsigned long long atomicAdd(unsigned long long *a, unsigned long long v) { unsigned long long o = *a; *a += v; return o; }
static inline float atomicAdd(float *a, float v) { float o = *a; *a += v; return o; }
static inline double atomicAdd(double *a, double v) { double o = *a; *a += v; return o; }
static inline unsigned int atomicOr(unsigned int *a, unsigned int v) { unsigned int o = *a; *a |= v; return o; }
static inline unsigned long long atomicOr(unsigned long long *a, unsigned long long v) { unsigned long long o = *a; *a |= v; return o; }
static inline unsigned int atomicMax(unsigned int *a, unsigned int v) { unsigned int o = *a; if (v > o) *a = v; return o; }
static inline int atomicMax(int *a, int v) { int o = *a; if (v > o) *a = v; return o; }
static inline int __popc(unsigned int x) { return __builtin_popcount(x); }
static inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
static inline int __clz(unsigned int x) { return x ? __builtin_clz(x) : 32; }
static inline int __clzll(unsigned long long x) { return x ? __builtin_clzll(x) : 64; }
static inline int __ffs(int x) { return __builtin_ffs(x); }
static inline int __ffsll(long long x) { return __builtin_ffsll(x); }
extern "C" long long shimBarrierCount() { return shimBarriers; }
'''

LAUNCHER = r'''
extern "C" void shimLaunch(unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, void **a) {
    shimArgs = a;
    shimRun(gx, gy, gz, bx, by, bz, []() { shimCall(%s, shimArgs); });
}
'''

#: every kernel launch: (kernel name, grid, block, number of threads)
LAUNCHES = []


def available():
    return shutil.which("g++") is not None


def _stripComments(src):
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


def _macros(src):
    return dict(re.findall(r"#define\s+(\w+)\s+([^\n]+)", src))


_SCALAR = [
    (("unsigned long long", "uint64_t", "unsigned long", "size_t"), ctypes.c_uint64, "u", 8),
    (("long long", "int64_t", "long"), ctypes.c_int64, "i", 8),
    (("unsigned int", "uint32_t", "unsigned"), ctypes.c_uint32, "u", 4),
    (("unsigned short", "uint16_t"), ctypes.c_uint16, "u", 2),
    (("short", "int16_t"), ctypes.c_int16, "i", 2),
    (("unsigned char", "uint8_t"), ctypes.c_uint8, "u", 1),
    (("double",), ctypes.c_double, "f", 8),
    (("float",), ctypes.c_float, "f", 4),
    (("bool",), ctypes.c_bool, "b", 1),
    (("char", "int8_t"), ctypes.c_int8, "i", 1),
    (("int", "int32_t"), ctypes.c_int32, "i", 4),
]


def _baseType(text, macros):
    words = re.sub(r"\b(const|volatile|__restrict__|restrict)\b", " ", text).replace("*", " ").split()
    words = words[:-1]   # drop the parameter name
    words = " ".join(macros.get(w, w) for w in words)
    words = " ".join(words.split())
    for names, ctype, kind, size in _SCALAR:
        if words in names or words + " int" in names or words.replace(" int", "") in names:
            return ctype, kind, size
    raise ValueError("unknown parameter type %r" % text)


def parameters(src, name):
    """[(isPointer, ctype, kind, size)] of the parameters of kernel ``name`` in ``src``."""
    clean = _stripComments(src)
    m = re.search(r"__global__\s+void\s+" + re.escape(name) + r"\s*\(", clean)
    if not m:
        raise ValueError("kernel %s not found" % name)
    depth, i = 1, m.end()
    while depth:
        depth += {"(": 1, ")": -1}.get(clean[i], 0)
        i += 1
    macros = _macros(clean)
    out = []
    for p in clean[m.end():i - 1].split(","):
        p = " ".join(p.split())
        ctype, kind, size = _baseType(p, macros)
        out.append(("*" in p, ctype, kind, size))
    return out


def compile(src, name):
    """Compile ``src`` and return (library, kernel function, parameter list)."""
    if not available():
        raise RuntimeError("g++ is not available")
    os.makedirs(CACHE, exist_ok=True)
    if re.search(r"extern\s+__shared__", src):
        raise RuntimeError("kernel %s uses dynamic shared memory, which the shim cannot run" % name)
    body = src if 'extern "C"' in src else 'extern "C" {\n' + src + '\n}\n'
    code = SHIM + "\n#line 1 \"kernel.cu\"\n" + body + "\n#line 1 \"launcher\"\n" + LAUNCHER % name
    sanitize = os.environ.get("CUDASHIM_SANITIZE", "")
    key = hashlib.sha1((code + sanitize).encode()).hexdigest()[:16]
    so = os.path.join(CACHE, "k_%s.so" % key)
    if not os.path.exists(so):
        cpp = os.path.join(CACHE, "k_%s.cpp" % key)
        with open(cpp, "w") as f:
            f.write(code)
        flags = ["-O1", "-g", "-shared", "-fPIC", "-std=c++14", "-Wall", "-Wno-unused-variable",
                 "-Wno-unused-but-set-variable", "-Werror=return-type"]
        if sanitize:
            flags += ["-fsanitize=" + sanitize, "-fno-omit-frame-pointer", "-DSHIM_STACK=(1024*1024)"]
        res = subprocess.run(["g++"] + flags + [cpp, "-o", so + ".tmp"], capture_output=True, text=True)
        if res.returncode:
            raise RuntimeError("g++ failed for kernel %s:\n%s" % (name, res.stderr))
        os.replace(so + ".tmp", so)
    lib = ctypes.CDLL(so)
    fn = lib.shimLaunch
    fn.argtypes = [ctypes.c_uint] * 6 + [ctypes.c_void_p]
    fn.restype = None
    lib.shimBarrierCount.restype = ctypes.c_longlong
    params = parameters(src, name)
    return lib, fn, params


def _dims(d):
    if isinstance(d, (int, np.integer)):
        d = (int(d),)
    d = tuple(int(x) for x in d) + (1, 1, 1)
    return d[:3]


def _scalar(value, ctype, kind, size, pos, name):
    if kind == "f":
        return ctype(float(value))
    v = int(value)
    if v != value:
        raise TypeError("kernel %s argument %d: non-integral %r for an integer parameter" % (name, pos, value))
    lo, hi = (0, 2 ** (8 * size) - 1) if kind in "ub" else (-2 ** (8 * size - 1), 2 ** (8 * size - 1) - 1)
    if not lo <= v <= hi:
        raise OverflowError("kernel %s argument %d: %d does not fit the parameter" % (name, pos, v))
    return ctype(v)


def launch(fn, lib, params, name, grid, block, args, pointerOf):
    """Run every thread of the grid; ``pointerOf(arg, pos, kind, size)`` returns a pointer or None for scalars."""
    if len(args) != len(params):
        raise TypeError("kernel %s takes %d arguments, %d given" % (name, len(params), len(args)))
    cargs = []
    keep = []
    for pos, (a, (ptr, ctype, kind, size)) in enumerate(zip(args, params)):
        if ptr:
            p = pointerOf(a, pos, kind, size)
            keep.append(a)
            cargs.append(ctypes.c_void_p(p))
        else:
            if isinstance(a, np.ndarray) and a.ndim > 0:
                raise TypeError("kernel %s argument %d: an array for a scalar parameter" % (name, pos))
            cargs.append(_scalar(a, ctype, kind, size, pos, name))
    g, b = _dims(grid), _dims(block)
    if b[0] * b[1] * b[2] > 1024:
        raise ValueError("kernel %s: %d threads per block exceed the CUDA limit of 1024" % (name, b[0] * b[1] * b[2]))
    if g[0] > 2 ** 31 - 1 or g[1] > 65535 or g[2] > 65535:
        raise ValueError("kernel %s: grid %s exceeds the CUDA limits" % (name, g))
    pointers = (ctypes.c_void_p * max(len(cargs), 1))(*[ctypes.cast(ctypes.pointer(c), ctypes.c_void_p) for c in cargs])
    before = lib.shimBarrierCount()
    fn(g[0], g[1], g[2], b[0], b[1], b[2], pointers)
    LAUNCHES.append((name, g, b, g[0] * g[1] * g[2] * b[0] * b[1] * b[2], lib.shimBarrierCount() - before))


def _checkDtype(arr, pos, kind, size, name):
    dt = arr.dtype
    k = {"u": "u", "i": "i", "f": "f", "b": "b"}[dt.kind] if dt.kind in "uifb" else dt.kind
    if dt.itemsize != size or (k != kind and not (kind == "b" and size == 1)):
        raise TypeError("kernel %s argument %d: array of %s for a pointer to a %s%d type" % (name, pos, dt, kind, 8 * size))


# ----------------------------------------------------------------------------------------------------- CuPy fake
class _A(np.ndarray):
    def get(self):
        return np.asarray(self)


def _wrap(x):
    return np.asarray(x).view(_A)


class RawKernel:
    def __init__(self, code, name, **kwargs):
        self.code, self.name = code, name
        self._compiled = None

    def __call__(self, grid, block, args, **kwargs):
        if self._compiled is None:
            self._compiled = compile(self.code, self.name)
        lib, fn, params = self._compiled

        def pointerOf(a, pos, kind, size):
            if not isinstance(a, np.ndarray):
                raise TypeError("kernel %s argument %d: %r for a pointer parameter" % (self.name, pos, type(a)))
            if not a.flags.c_contiguous:
                raise TypeError("kernel %s argument %d: array is not contiguous" % (self.name, pos))
            _checkDtype(a, pos, kind, size, self.name)
            return a.ctypes.data
        launch(fn, lib, params, self.name, grid, block, args, pointerOf)


class RawModule:
    def __init__(self, code=None, **kwargs):
        self.code = code

    def get_function(self, name):
        return RawKernel(self.code, name)


def fakeCupy():
    cp = types.ModuleType("cupy")
    cp.RawKernel = RawKernel
    cp.RawModule = RawModule
    cp.ndarray = _A
    for t in ("uint8", "uint32", "uint64", "int32", "int64", "float32", "float64", "bool_"):
        setattr(cp, t, getattr(np, t))
    cp.array = lambda x, dtype=None, **k: _wrap(np.array(x, dtype=dtype))
    cp.asarray = lambda x, dtype=None, **k: _wrap(np.asarray(x, dtype=dtype))
    cp.zeros = lambda n, dtype=float, **k: _wrap(np.zeros(n, dtype=dtype))
    cp.ones = lambda n, dtype=float, **k: _wrap(np.ones(n, dtype=dtype))
    cp.empty = lambda n, dtype=float, **k: _wrap(np.zeros(n, dtype=dtype))
    cp.arange = lambda *a, **k: _wrap(np.arange(*a, **k))
    for name in ("sort", "diff", "max", "min", "sum", "count_nonzero", "reshape", "ravel", "concatenate",
                 "where", "nonzero", "argsort", "unique", "cumsum", "bitwise_and", "bitwise_or", "flatnonzero"):
        cp.__dict__[name] = (lambda f: lambda *a, **k: _wrap(f(*a, **k)))(getattr(np, name))
    cp.asnumpy = lambda x, **k: np.asarray(x)

    def _fallback(name):
        # any other NumPy function, with its array results wrapped so that they have .get()
        f = getattr(np, name)
        if not callable(f):
            return f

        def wrapped(*a, **k):
            r = f(*a, **k)
            return _wrap(r) if isinstance(r, np.ndarray) else r
        return wrapped
    cp.__getattr__ = _fallback
    cp.get_default_memory_pool = lambda: types.SimpleNamespace(used_bytes=lambda: 0, total_bytes=lambda: 0,
                                                              free_all_blocks=lambda: None)
    stream = types.SimpleNamespace(synchronize=lambda: None)
    cp.cuda = types.SimpleNamespace(Device=lambda i=0: types.SimpleNamespace(use=lambda: None, synchronize=lambda: None),
                                    runtime=types.SimpleNamespace(memGetInfo=lambda: (0, 0)),
                                    get_current_stream=lambda: stream, Stream=types.SimpleNamespace(null=stream))
    return cp


# --------------------------------------------------------------------------------------------------- PyCUDA fake
class DeviceAllocation:
    def __init__(self, nbytes):
        self.buf = np.zeros(max(int(nbytes), 1), dtype=np.uint8)
        self.nbytes = int(nbytes)

    def free(self):
        pass

    def __int__(self):
        return self.buf.ctypes.data


class _Function:
    def __init__(self, code, name):
        self.code, self.name = code, name
        self._compiled = compile(code, name)

    def __call__(self, *args, block=None, grid=(1, 1), **kwargs):
        lib, fn, params = self._compiled

        def pointerOf(a, pos, kind, size):
            if isinstance(a, DeviceAllocation):
                return a.buf.ctypes.data
            raise TypeError("kernel %s argument %d: %r for a pointer parameter" % (self.name, pos, type(a)))
        for pos, (a, (ptr, ctype, kind, size)) in enumerate(zip(args, params)):
            if not ptr and not isinstance(a, np.generic):
                # PyCUDA needs sized NumPy scalars for scalar parameters
                raise TypeError("kernel %s argument %d: PyCUDA needs a NumPy scalar, got %r" % (self.name, pos, type(a)))
            if not ptr and a.dtype.itemsize != size:
                raise TypeError("kernel %s argument %d: %s for a %d-byte parameter" % (self.name, pos, a.dtype, size))
        launch(fn, lib, params, self.name, grid, block, args, pointerOf)


class SourceModule:
    def __init__(self, code, **kwargs):
        self.code = code

    def get_function(self, name):
        return _Function(self.code, name)


def fakePycuda():
    pycuda = types.ModuleType("pycuda")
    driver = types.ModuleType("pycuda.driver")
    compiler = types.ModuleType("pycuda.compiler")
    autoinit = types.ModuleType("pycuda.autoinit")
    driver.mem_alloc = DeviceAllocation
    driver.DeviceAllocation = DeviceAllocation
    driver.mem_get_info = lambda: (0, 0)

    def htod(dev, arr):
        b = np.ascontiguousarray(arr).view(np.uint8).ravel()
        if b.nbytes > dev.nbytes:
            raise ValueError("memcpy_htod of %d bytes into %d" % (b.nbytes, dev.nbytes))
        dev.buf[:b.nbytes] = b

    def dtoh(arr, dev):
        b = arr.view(np.uint8).reshape(-1)
        if b.nbytes > dev.nbytes:
            raise ValueError("memcpy_dtoh of %d bytes from %d" % (b.nbytes, dev.nbytes))
        b[:] = dev.buf[:b.nbytes]
    driver.memcpy_htod, driver.memcpy_dtoh = htod, dtoh
    compiler.SourceModule = SourceModule
    pycuda.driver, pycuda.compiler, pycuda.autoinit = driver, compiler, autoinit
    return {"pycuda": pycuda, "pycuda.driver": driver, "pycuda.compiler": compiler, "pycuda.autoinit": autoinit}


def install():
    sys.modules["cupy"] = fakeCupy()
    sys.modules.setdefault("cudf", types.ModuleType("cudf"))
    sys.modules.update(fakePycuda())
