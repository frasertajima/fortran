"""rust_matrix_ops -- CuPy-facing wrapper for librust_matlib.so, the Rust
(cuda-oxide) counterpart of tensor_matrix_ops.py / cuda_matlib.so.

Same method names and contracts as TensorMatrixOps, so a benchmark cell can
swap `TensorMatrixOps()` for `RustMatrixOps()` and run unchanged: NumPy or
CuPy in, same kind out; f64 interfaces; row-major (CuPy's default C order),
so the Fortran wrapper's asfortranarray copies are simply not needed.

    from rust_matrix_ops import RustMatrixOps
    ops = RustMatrixOps()
    ops.matrix_power(a, 4)                # TF32, repeated squaring
    ops.matmul(a, b)                      # TF32
    ops.matmul_tc_split(a, b)             # 1 exact + 2 TF32 GEMMs, ~1e-6
    ops.improved_matmul32(a, b)           # 5 exact GEMMs, ~1e-7
    ops.batched_matmul(a, b)              # TF32 strided batched
    ops.batched_matmul_tc_split(a, b)
    ops.batched_matmul_fp64(a, b)         # cublasDgemmStridedBatched
    ops.batched_matmul_bias_relu(a, b, bias)   # cuBLASLt fused epilogue, exact FP32
                                               # (TME_EPILOGUE_TF32=1 -> TF32)
    ops.batched_matmul_bias(a, b, bias)
    ops.vector_matmul(v, a); ops.matmul_vector(a, v)   # FP64 Dgemv
    ops.batched_vector_matmul(v, a)       # TF32
    ops.strided_batch_matmul(m, k, n, batch, a, b)
    ops.tensor_4d_matmul(a, b); ops.tensor_5d_matmul(a, b)
    ops.tf32_gemm(a32, b32)               # this crate's own mma.sync kernel
    ops.gemm_f32_fp16tc(a32, b32)         # cuBLAS, FP16 tensor cores (v5.3 name cublas_tf32_gemm is a deprecated alias)
    ops.gemm_f32_tf32(a32, b32)           # cuBLAS, true TF32 (v5.4)

Build (inside the fedora43-oxide distrobox; or run ./build_embedder.sh, which also installs it):
    cd rust_matlib && cargo oxide build --materialize-cubin --arch sm_86
"""
import ctypes
import glob
import os

# The py314 env bundles an older libcublasLt.so.13 (v13.1) that CuPy loads
# first; librust_matlib.so (like cuda_matlib.so) links the newer 13.x and then
# fails with "undefined symbol: cublasLtZZZMatmulAlgoGetHeuristicForStream".
# Loading the matching libraries here, BEFORE cupy is imported, makes the
# dynamic loader resolve that SONAME to them. Only effective if this module
# is imported before cupy (or the notebook preloads them itself, as
# benchmark_v5_1_A1000*.ipynb cell 0 does); harmless otherwise.
# cublas_preload resolves the directory (it is NOT always /usr/local/cuda-13.4:
# inside the `fedora` distrobox the host toolkit lives at /run/host/usr/local).
# Failure is not fatal here -- the notebook may have preloaded already, and the
# real error surfaces at CDLL(librust_matlib.so) time -- but do say so, because
# a silent miss turns into a confusing "undefined symbol" later.
try:
    from cublas_preload import preload_system_cublas
    _CUBLAS_DIR = preload_system_cublas(quiet=True)
except Exception as _e:  # noqa: BLE001 - diagnostics only
    _CUBLAS_DIR = None
    print(f"rust_matrix_ops: system cuBLAS preload skipped ({_e})")

import cupy as cp
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_TARGET = os.path.join(_HERE, "rust_matlib", "target", "release")


def _default_lib():
    """Locate librust_matlib.so.

    `cargo oxide build --materialize-cubin` does its final link inside the build
    script's OUT_DIR, and does not always leave a copy at target/release/ the way
    a plain `cargo build` does. Prefer target/release when it is there, else fall
    back to the newest build-script output, so a fresh build is usable either way.
    """
    # $RUST_MATLIB_SO, then this machine's own build (build_embedder.sh), then the copy in the source tree: the same order as corpus_map/merge_fused.py.
    for p in (os.environ.get("RUST_MATLIB_SO"), os.path.expanduser("~/.cache/v54-matlib/librust_matlib.so")):
        if p and os.path.exists(p):
            return p
    # then the prebuilt copy that ships next to this file (sm_86, runs on every RTX 30/40 card), then a build in the source tree
    for direct in (os.path.join(_HERE, "librust_matlib.so"), os.path.join(_TARGET, "librust_matlib.so")):
        if os.path.exists(direct):
            return direct
    outs = glob.glob(os.path.join(_TARGET, "build", "rust_matlib", "*", "out", "librust_matlib.so"))
    if not outs:
        raise RuntimeError(
            f"librust_matlib.so not found under {_TARGET} -- build it with\n"
            "  ./build_embedder.sh"
        )
    return max(outs, key=os.path.getmtime)

_TC_MODES = {"rust": 0, "cublas": 1, "3xtf32": 2}
_BATCH_TF32, _BATCH_FP64, _BATCH_TC_SPLIT = 0, 1, 2


class RustMatrixOps:
    def __init__(self, lib_path=None):
        path = lib_path or _default_lib()
        self.lib = ctypes.CDLL(path)
        u64, i32 = ctypes.c_uint64, ctypes.c_int32
        sigs = {
            "rs_version": ([], ctypes.c_uint32),
            "rs_init": ([], i32),
            "rs_workspace_cleanup": ([], i32),
            # (a, c, n, power, mode) -- mode 0 = TF32, 1 = tc_split chain
            "rs_matrix_power": ([u64, u64, u64, i32, i32], i32),
            "rs_matmul_tf32": ([u64] * 6 + [i32, i32], i32),
            "rs_improved_matmul32": ([u64] * 6 + [i32, i32], i32),
            "rs_matmul_tc_split": ([u64] * 6 + [i32, u64, i32, i32], i32),
            "rs_batched_matmul": ([u64] * 7 + [i32, i32], i32),
            "rs_batched_matmul_bias": ([u64] * 8 + [i32], i32),
            # v5.3 FP32-in/FP32-out twin; see _batched_bias
            "rs_batched_matmul_bias_f32": ([u64] * 8 + [i32, i32, i32], i32),
            "rs_vector_matmul": ([u64] * 4 + [i32], i32),
            "rs_matmul_vector": ([u64] * 4 + [i32], i32),
            "rs_batched_vector_matmul": ([u64] * 5, i32),
            "rs_tf32_gemm": ([u64] * 6, i32),
            "rs_cublas_tf32_gemm": ([u64] * 6, i32),   # DEPRECATED alias of rs_gemm_f32_fp16tc
            "rs_gemm_f32_fp16tc": ([u64] * 6, i32),
            "rs_gemm_f32_tf32": ([u64] * 6, i32),
            # v5.4 Stage 1: (a, b, c, m, k, n, dt_in, dt_out, flags)
            "rs_gemm_ex": ([u64] * 6 + [i32] * 3 + [u64], i32),
            # (a, b, c, batch, m, k, n, dt_in, dt_out, flags, stride_a, stride_b, stride_c)
            "rs_gemm_ex_batched": ([u64] * 7 + [i32] * 3 + [ctypes.c_int64] * 3 + [u64], i32),
            # (a, b, c, bias, m, k, n, dt_in, dt_out, epilogue, flags, ws_mb)
            "rs_lt_gemm": ([u64] * 7 + [i32] * 5 + [u64], i32),
            "rs_lt_release": ([], i32),
            "rs_pool_set_cap_mb": ([u64], i32),
            "rs_pool_stats": ([ctypes.c_void_p], i32),
            "rs_pool_reset_peak": ([], i32),
            "rs_pool_release": ([], i32),
            "rs_mlp_chain_f32": ([u64, u64, u64, u64] + [ctypes.c_void_p] * 4 + [i32, u64], i32),
        }
        for name, (argtypes, restype) in sigs.items():
            fn = getattr(self.lib, name, None)
            if fn is None:                      # v5.4 names are absent from a v5.3 .so (used by the regression test)
                if name in ("rs_gemm_f32_fp16tc", "rs_gemm_f32_tf32", "rs_gemm_ex", "rs_gemm_ex_batched", "rs_lt_gemm", "rs_lt_release", "rs_mlp_chain_f32", "rs_pool_set_cap_mb", "rs_pool_stats", "rs_pool_reset_peak", "rs_pool_release"):
                    continue
                raise AttributeError(name)
            fn.argtypes, fn.restype = argtypes, restype
        rc = self.lib.rs_init()
        if rc != 0:
            raise RuntimeError(f"rs_init failed with code {rc}")
        self.version = self.lib.rs_version()

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _check(rc, what):
        if rc == 7:
            raise MemoryError(f"{what}: engine memory cap reached (code 7; RUST_MATLIB_MAX_POOL_MB / set_pool_cap_mb) -- see stderr")
        if rc == 9:
            raise ValueError(f"{what}: an operand holds values above 3.4e38, which do not fit in FP32 (see stderr); scale it, or use an FP64 function")
        if rc != 0:
            raise RuntimeError(f"{what} failed with code {rc} (see stderr)")

    @staticmethod
    def _dev(x, dtype=cp.float64):
        """Contiguous row-major CuPy array of `dtype` (no copy if already so)."""
        return cp.ascontiguousarray(cp.asarray(x, dtype=dtype))

    @staticmethod
    def _dev2(x):
        """2-D f64 operand without copying: returns (C-contiguous buffer, trans).
        An F-order array is handed over as its C-contiguous transpose view with
        trans=1, and the library consumes it in place via OP_T -- the
        counterpart of the Fortran wrapper's asfortranarray being a no-op on
        F-order inputs. Anything else becomes C-contiguous (copy if needed)."""
        x = cp.asarray(x, dtype=cp.float64)
        if x.ndim == 2 and x.flags.f_contiguous and not x.flags.c_contiguous:
            return x.T, 1
        return cp.ascontiguousarray(x), 0

    @staticmethod
    def _buf(name, x, dtype, need=None, shape=None):
        """Check a caller's array before its bare address goes to the library, which cannot see its type, layout or size."""
        if not isinstance(x, cp.ndarray):
            raise TypeError(f"{name} must be a cupy array, got {type(x).__name__}")
        if x.dtype != np.dtype(dtype):
            raise TypeError(f"{name} must be {np.dtype(dtype)}, got {x.dtype}")
        if not x.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous (use cupy.ascontiguousarray)")
        if shape is not None and tuple(x.shape) != tuple(shape):
            raise ValueError(f"{name} must have shape {tuple(shape)}, got {x.shape}")
        if need is not None and x.size < need:
            raise ValueError(f"{name} holds {x.size} elements, the call needs {need}")
        return x

    @staticmethod
    def _out(result, like):
        return cp.asnumpy(result) if isinstance(like, np.ndarray) else result

    @staticmethod
    def _sq_ptr(x):
        """(kept-alive array, device pointer, trans) for a square f64 operand.

        The pointer-only twin of _dev2, for the Dgemv paths. _dev2 hands back
        `x.T` for an F-order input, and building that view costs ~1.5 us of
        Python -- which is real money on a call whose GPU work is a few
        microseconds and whose total is ~20-35 us. A transpose view shares its
        base pointer, so for a square matrix the pointer and the shape are the
        same either way and only the trans flag is needed. Returns the array
        too, so the caller keeps the (possibly freshly copied) buffer alive
        until the library has read it.
        """
        x = cp.asarray(x, dtype=cp.float64)
        if x.ndim == 2 and x.flags.f_contiguous and not x.flags.c_contiguous:
            return x, x.data.ptr, 1
        x = cp.ascontiguousarray(x)
        return x, x.data.ptr, 0

    @staticmethod
    def _vec_ptr(x):
        """(kept-alive array, device pointer) for a 1-D f64 operand."""
        x = cp.asarray(x, dtype=cp.float64)
        if not x.flags.c_contiguous:
            x = cp.ascontiguousarray(x)
        return x, x.data.ptr

    # -- 2-D ---------------------------------------------------------------
    def matrix_power(self, a, power, mode="tf32"):
        """A^power on tensor cores.

        mode:
            "tf32"     — TF32 tensor cores per multiply (default). Fastest;
                         ~6e-5 to 1.7e-4 relative error, which compounds over
                         the chain, so a power of 4 is ~3x the error of a
                         single matmul.
            "tc_split" — every multiply goes through matmul_tc_split (1 exact
                         FP32 + 2 TF32 GEMMs). ~2.6e-7 to 4.8e-6 relative,
                         roughly 100x better, at 2.2-5x the cost. Intermediates
                         stay FP64 between multiplies, so nothing is lost
                         between steps. Measured on an RTX 4060 at power=4:
                         n=256 942 -> 417 GFLOPS, n=4048 23166 -> 4571.

        The chain is binary exponentiation either way, so A^4 costs 2 multiplies.
        """

        if mode not in ("tf32", "tc_split"):
            raise ValueError(f"mode must be 'tf32' or 'tc_split', got {mode!r}")
        if not isinstance(power, (int, np.integer)) or not 1 <= power < 2**31:      # ctypes would cut a larger one to 32 bits
            raise ValueError(f"power must be an integer from 1 to 2**31 - 1, got {power!r}")
        a_g, trans = self._dev2(a)  # F-order A: a_g = A^T (C-order), no copy
        n = a_g.shape[0]
        if a_g.shape != (n, n):
            raise ValueError("Input must be a square matrix")
        c = cp.empty((n, n), dtype=cp.float64)
        self._check(self.lib.rs_matrix_power(a_g.data.ptr, c.data.ptr, n, int(power), 0 if mode == "tf32" else 1), "rs_matrix_power")
        # (A^T)^p = (A^p)^T, so for an F-order input the C-order result viewed
        # transposed is A^p in F-order -- still no copy.
        return self._out(c.T if trans else c, a)

    @staticmethod
    def _mkn(a_g, at, b_g, bt):
        m, k = (a_g.shape[1], a_g.shape[0]) if at else a_g.shape
        k2, n = (b_g.shape[1], b_g.shape[0]) if bt else b_g.shape
        if k != k2:
            raise ValueError("inner dimensions must match")
        if 0 in (m, k, n):
            raise ValueError(f"empty matrix: {m}x{k} times {k}x{n}")
        return m, k, n

    # -- v5.4 Stage 3: memory ----------------------------------------------------
    @staticmethod
    def _free_budget_bytes():
        free, _ = cp.cuda.runtime.memGetInfo()
        return int(0.85 * (free + cp.get_default_memory_pool().free_bytes()))

    def pool_stats(self):
        """Engine device memory in MiB: f32 pool, f64 scratch, cuBLASLt workspaces, max-abs partials, cap (0 = none), peak since start/reset."""
        import ctypes as ct
        buf = (ct.c_uint64 * 6)()
        self._check(self.lib.rs_pool_stats(ct.cast(buf, ct.c_void_p)), "rs_pool_stats")
        names = ("f32_pool", "f64_scratch", "lt_workspace", "maxabs", "cap", "peak")
        return {n: v / 2**20 for n, v in zip(names, buf)}

    def set_pool_cap_mb(self, mb):
        """Cap the engine's own device memory (0 = unlimited; env RUST_MATLIB_MAX_POOL_MB sets the start-up value). Over-cap requests fail early (code 7)."""
        if mb < 0:
            raise ValueError(f"the cap must be 0 (unlimited) or a number of MiB, got {mb}")
        self._check(self.lib.rs_pool_set_cap_mb(int(mb)), "rs_pool_set_cap_mb")

    def pool_release(self):
        """Free every optional engine buffer (f32 pool, f64 scratch, max-abs partials, Stage-1 workspace/plans)."""
        self._check(self.lib.rs_pool_release(), "rs_pool_release")

    def pool_reset_peak(self):
        self._check(self.lib.rs_pool_reset_peak(), "rs_pool_reset_peak")

    mem_budget_mb = None     # None = auto (85% of free GPU memory + CuPy's free pool at call time); set a number to force chunking

    def _row_chunk(self, m, k, n, kind, f64_in):
        """Rows of A per call so that the engine pool + Python-side FP64 temporaries fit the budget; m if everything fits.
        plain tier slots: a(rk) b(kn) c(rn) f32; tc_split: hi/lo of a and b, t1/t23, c. f64_in: A arrives as f32 and is widened per chunk."""
        budget = int(self.mem_budget_mb * 2**20) if self.mem_budget_mb else self._free_budget_bytes()
        fixed = (4 if kind == "plain" else 8) * k * n                           # the engine's narrowed B (hi/lo for tc_split); B-widened and C are already allocated
        per_row = (4 * (k + n) + 8 * n + (8 * k if f64_in else 0)) if kind == "plain" else (4 * (2 * k + 3 * n) + 8 * n + (8 * k if f64_in else 0))
        r = (budget - fixed) // per_row
        try:
            cap = self.pool_stats()["cap"] * 2**20
        except AttributeError:                           # a v5.3 library (no pool stats): no cap
            cap = 0
        if cap:                                            # the engine's own pool must also stay under its cap
            eng_fixed, eng_row = fixed + (8 << 20), (4 * (k + n) if kind == "plain" else 4 * (2 * k + 3 * n))
            r = min(r, (cap - eng_fixed) // eng_row)
        if r >= m:
            return m
        if r < 256:
            raise MemoryError(f"matmul {m}x{k}x{n}: needs more than the {budget >> 20} MiB budget even at 256 rows per chunk "
                              f"(B alone is {fixed >> 20} MiB); free GPU memory or raise mem_budget_mb")
        return int(r // 256 * 256)

    @staticmethod
    def _lazy_a(a):
        """A C-order float32 device matrix is widened to FP64 one row-chunk at a time instead of whole (an 8192^2 widening alone is 512 MiB)."""
        return isinstance(a, cp.ndarray) and a.ndim == 2 and a.dtype == cp.float32 and a.flags.c_contiguous

    @staticmethod
    def _a_chunk(a_g, k, r0, r1, lazy):
        if lazy:
            t = a_g[r0:r1].astype(cp.float64)
            return t.data.ptr, t
        return a_g.data.ptr + r0 * k * 8, None

    def matmul(self, a, b):
        lazy = self._lazy_a(a)
        a_g, at = (a, 0) if lazy else self._dev2(a)
        b_g, bt = self._dev2(b)
        m, k, n = self._mkn(a_g, at, b_g, bt)
        c = cp.empty((m, n), dtype=cp.float64)
        if at:                                             # F-order A cannot be row-sliced in place: one call
            self._check(self.lib.rs_matmul_tf32(a_g.data.ptr, b_g.data.ptr, c.data.ptr, m, k, n, at, bt), "rs_matmul_tf32")
            return self._out(c, a)
        rows = self._row_chunk(m, k, n, "plain", lazy)
        for r0 in range(0, m, rows):                       # row-chunked: C[r0:r1] = A[r0:r1] @ B (power-of-two guard scaling is exact: same values)
            r1 = min(m, r0 + rows)
            ap, keep = self._a_chunk(a_g, k, r0, r1, lazy)
            self._check(self.lib.rs_matmul_tf32(ap, b_g.data.ptr, c.data.ptr + r0 * n * 8, r1 - r0, k, n, 0, bt), "rs_matmul_tf32")
            del keep
        return self._out(c, a)

    def improved_matmul32(self, a, b):
        a_g, at = self._dev2(a)
        b_g, bt = self._dev2(b)
        m, k, n = self._mkn(a_g, at, b_g, bt)
        c = cp.empty((m, n), dtype=cp.float64)
        self._check(self.lib.rs_improved_matmul32(a_g.data.ptr, b_g.data.ptr, c.data.ptr, m, k, n, at, bt), "rs_improved_matmul32")
        return self._out(c, a)

    def improved_matmul64(self, a, b):
        return cp.matmul(cp.asarray(a, dtype=cp.float64), cp.asarray(b, dtype=cp.float64))

    def matmul_tc_split(self, a, b, mode="cublas", kchunk=0):
        lazy = mode == "cublas" and self._lazy_a(a)
        if mode == "cublas":
            a_g, at = (a, 0) if lazy else self._dev2(a)
            b_g, bt = self._dev2(b)
        else:  # the hand-written kernels and 3xTF32 need row-major buffers
            a_g, at = self._dev(a), 0
            b_g, bt = self._dev(b), 0
        m, k, n = self._mkn(a_g, at, b_g, bt)
        c = cp.empty((m, n), dtype=cp.float64)
        if at or mode != "cublas":
            self._check(self.lib.rs_matmul_tc_split(a_g.data.ptr, b_g.data.ptr, c.data.ptr, m, k, n, _TC_MODES[mode], int(kchunk), at, bt), f"rs_matmul_tc_split[{mode}]")
            return self._out(c, a)
        rows = self._row_chunk(m, k, n, "tc", lazy)
        for r0 in range(0, m, rows):
            r1 = min(m, r0 + rows)
            ap, keep = self._a_chunk(a_g, k, r0, r1, lazy)
            self._check(self.lib.rs_matmul_tc_split(ap, b_g.data.ptr, c.data.ptr + r0 * n * 8, r1 - r0, k, n, _TC_MODES[mode], int(kchunk), 0, bt), f"rs_matmul_tc_split[{mode}]")
            del keep
        return self._out(c, a)

    # -- batched -----------------------------------------------------------
    def _batched(self, a, b, mode):
        """Batched GEMM. C-order (batch,m,k) buffers are consumed in place via
        C^T = B^T A^T. F-order ones (asfortranarray, batch axis innermost) have
        no unit stride in either matrix dimension, so cuBLAS cannot read them
        directly; for the TF32 / tc_split paths the relayout is fused into the
        f64->f32 conversion kernel (one strided pass, no f64 temporary) instead
        of ascontiguousarray + convert. The FP64 path has no conversion pass to
        fuse into and copies. Output is always C-order (values == cp.matmul)."""
        a_g = cp.asarray(a, dtype=cp.float64)
        b_g = cp.asarray(b, dtype=cp.float64)
        if a_g.shape[:-2] != b_g.shape[:-2]:
            raise ValueError("Batch dimensions must match")
        lead = a_g.shape[:-2]
        batch = int(np.prod(lead)) if lead else 1
        m, k = a_g.shape[-2:]
        n = b_g.shape[-1]
        f_order = (mode != _BATCH_FP64 and a_g.ndim >= 3
                   and a_g.flags.f_contiguous and b_g.flags.f_contiguous and not a_g.flags.c_contiguous)
        if f_order:
            a3 = cp.reshape(a_g, (batch, m, k), order="F")
            b3 = cp.reshape(b_g, (batch, k, n), order="F")
            if not (a3.flags.f_contiguous and b3.flags.f_contiguous):
                f_order = False
        if not f_order:
            a3 = cp.ascontiguousarray(a_g.reshape(batch, m, k))
            b3 = cp.ascontiguousarray(b_g.reshape(batch, k, n))
        c = cp.empty((batch, m, n), dtype=cp.float64)
        self._check(
            self.lib.rs_batched_matmul(a3.data.ptr, b3.data.ptr, c.data.ptr, batch, m, k, n, mode, int(f_order)),
            "rs_batched_matmul",
        )
        if f_order and len(lead) > 1:
            # The F-order reshape merged the leading axes with the FIRST one
            # fastest (B = i0 + b*i1 + ...); a C-order reshape of the output
            # batch axis merges them the other way round, so reshape with the
            # leading axes reversed and transpose them back -- a view, no copy.
            nl = len(lead)
            c = c.reshape((*lead[::-1], m, n)).transpose(*range(nl - 1, -1, -1), nl, nl + 1)
            return self._out(c, a)
        return self._out(c.reshape((*lead, m, n)), a)

    def batched_matmul(self, a, b):
        return self._batched(a, b, _BATCH_TF32)

    def batched_matmul_fp64(self, a, b):
        return self._batched(a, b, _BATCH_FP64)

    def batched_matmul_tc_split(self, a, b):
        return self._batched(a, b, _BATCH_TC_SPLIT)

    @staticmethod
    def _all_f32(*arrays):
        return all(getattr(x, "dtype", None) == np.float32 for x in arrays)

    def _batched_bias_f32(self, a, b, bias, relu):
        """FP32 in, FP32 out -- no narrowing, no range guard, no widening.

        v5.3. The FP64 entry point converts both operands down and the result
        back up on every call, which is amortised for one big op but paid per
        layer in a chained model; `mlp_example_fortran_vs_rust_vs_cupy.ipynb`
        showed that costing more than the fused epilogue saves. Here the
        operands reach cuBLASLt untouched.

        **Layout follows the activation block.** cuBLASLt's bias epilogue only
        emits column-major, so a C-order caller needs a transpose pass on the
        way out -- measured at ~1.3 ms for (1024 x 16384) f32, against the
        ~1.0 ms bias+ReLU pass the fusion saves, which is most of why the fused
        path did not beat unfused CuPy. Hand `b` in as an **F-order** 2-D array
        and that pass disappears: B is described column-major with TRANSB=N,
        the epilogue writes straight into an F-order result, and the result is
        itself a valid F-order `b` for the next layer. Weights stay C-order
        either way.
        """
        two_d = getattr(b, "ndim", None) == 2
        b_cm = bool(two_d and getattr(b, "flags", None) is not None
                    and b.flags.f_contiguous and not b.flags.c_contiguous)
        # v5.4: batched F-order. A 3-D (batch, k, n) block whose every slice is column-major and whose slices are stacked
        # contiguously, i.e. a C-contiguous (batch, n, k) buffer viewed through .transpose(0, 2, 1) -- the same convention
        # the result is returned in, so a chain of batched layers needs no copy anywhere.
        if (not b_cm and getattr(b, "ndim", None) == 3 and getattr(b, "dtype", None) == cp.float32
                and b.shape[1] > 1 and b.shape[2] > 1 and b.strides == (b.shape[1] * b.shape[2] * 4, 4, b.shape[1] * 4)):
            b_cm = True

        a_g = cp.ascontiguousarray(cp.asarray(a, dtype=cp.float32))
        bias_g = cp.ascontiguousarray(cp.asarray(bias, dtype=cp.float32))
        b_g = cp.asarray(b, dtype=cp.float32) if b_cm else cp.ascontiguousarray(cp.asarray(b, dtype=cp.float32))

        lead = a_g.shape[:-2]
        batch = int(np.prod(lead)) if lead else 1
        m, k = a_g.shape[-2:]
        n = b_g.shape[-1]
        if bias_g.shape != (m,):
            raise ValueError(f"bias must have shape ({m},), got {bias_g.shape}")
        self._bias_shapes(lead, k, b_g)
        if b_cm and b_g.ndim == 3 and b_g.shape[0] != batch:
            raise ValueError("F-order batch of b must match the batch of a")
        if b_cm and b_g.ndim == 2 and batch != 1:
            raise ValueError("a 2-D F-order b needs a single batch; pass a (batch, k, n) per-slice-F-order block for batches")
        a3 = a_g.reshape(batch, m, k)
        b3 = b_g if b_cm else b_g.reshape(batch, k, n)
        if b_cm and b_g.ndim == 3:
            c = cp.empty((batch, n, m), dtype=cp.float32).transpose(0, 2, 1)       # per-slice F-order result
        elif b_cm:
            c = cp.empty((m, n), dtype=cp.float32, order="F")
        else:
            c = cp.empty((batch, m, n), dtype=cp.float32)
        self._check(
            self.lib.rs_batched_matmul_bias_f32(
                a3.data.ptr, b3.data.ptr, bias_g.data.ptr, c.data.ptr,
                batch, m, k, n, int(relu), int(b_cm), int(b_cm)),
            "rs_batched_matmul_bias_f32",
        )
        if b_cm:
            return self._out(c, a)
        return self._out(c.reshape((*lead, m, n)), a)

    def mlp_chain(self, x, weights, biases, relus=None, out=None, sync=True, stream=None):
        """v5.4 Stage 2: a dense stack in one call, activations never leave the device. x: (batch, d0) float32 C-order;
        weights[i]: (d_{i+1}, d_i) float32 C-order; biases[i]: (d_{i+1},); relus: ReLU after layer i (default: every layer but the last).
        Returns (batch, d_L) float32. Exact-FP32 tier, identical numerics to chaining batched_matmul_bias_relu F-order calls."""
        import ctypes as ct
        nl = len(weights)
        if nl == 0 or len(biases) != nl or (relus is not None and len(relus) != nl):
            raise ValueError("weights, biases and relus must have the same, nonzero length")
        relus = [i < nl - 1 for i in range(nl)] if relus is None else list(relus)
        orig = [x, *weights, *biases]
        x = cp.ascontiguousarray(x, dtype=cp.float32)
        ws = [cp.ascontiguousarray(w_, dtype=cp.float32) for w_ in weights]
        bs = [cp.ascontiguousarray(b_, dtype=cp.float32).ravel() for b_ in biases]
        if not sync and any((not hasattr(o, 'data')) or o.data.ptr != n.data.ptr for o, n in zip(orig, [x, *ws, *bs])):
            raise ValueError("sync=False needs float32 C-contiguous inputs already (a temporary copy could be recycled before the GPU reads it)")
        dims = [x.shape[1]] + [w_.shape[0] for w_ in ws]
        for i, (w_, b_) in enumerate(zip(ws, bs)):
            if w_.shape[1] != dims[i] or b_.shape != (dims[i + 1],):
                raise ValueError(f"layer {i}: weight {w_.shape} / bias {b_.shape} do not fit width {dims[i]}")
        out = self._buf("out", out, cp.float32, shape=(x.shape[0], dims[-1])) if out is not None else cp.empty((x.shape[0], dims[-1]), dtype=cp.float32)
        c64 = lambda v: (ct.c_uint64 * len(v))(*v)
        d, wp, bp = c64(dims), c64([w_.data.ptr for w_ in ws]), c64([b_.data.ptr for b_ in bs])
        rl = (ct.c_int32 * nl)(*[int(r) for r in relus])
        self._check(self.lib.rs_mlp_chain_f32(x.data.ptr, out.data.ptr, nl, x.shape[0], ct.cast(d, ct.c_void_p), ct.cast(wp, ct.c_void_p), ct.cast(bp, ct.c_void_p), ct.cast(rl, ct.c_void_p), 0 if sync else 16, self._sp(stream)), "rs_mlp_chain_f32")
        return out

    @staticmethod
    def _bias_shapes(lead, k, b):
        """b must be (*lead, k, n) for a's (*lead, m, k). reshape() is no check: it compares only the total size (b (3, 4, 6) passed for batch 2, k 6)."""
        if b.ndim < 2 or b.shape[-2] != k:
            raise ValueError(f"inner dimensions must match: a has {k} columns, b has shape {b.shape}")
        if int(np.prod(b.shape[:-2])) != int(np.prod(lead)):
            raise ValueError(f"batch dimensions must match: a has {tuple(lead)}, b has {b.shape[:-2]}")

    def _batched_bias(self, a, b, bias, relu):
        # float32 in -> float32 out, through the v5.3 conversion-free path.
        if self._all_f32(a, b, bias):
            return self._batched_bias_f32(a, b, bias, relu)
        a_g, b_g, bias_g = self._dev(a), self._dev(b), self._dev(bias)
        lead = a_g.shape[:-2]
        batch = int(np.prod(lead)) if lead else 1
        m, k = a_g.shape[-2:]
        n = b_g.shape[-1]
        if bias_g.shape != (m,):
            raise ValueError(f"bias must have shape ({m},), got {bias_g.shape}")
        self._bias_shapes(lead, k, b_g)
        a3 = a_g.reshape(batch, m, k)
        b3 = b_g.reshape(batch, k, n)
        c = cp.empty((batch, m, n), dtype=cp.float64)
        self._check(
            self.lib.rs_batched_matmul_bias(a3.data.ptr, b3.data.ptr, bias_g.data.ptr, c.data.ptr, batch, m, k, n, int(relu)),
            "rs_batched_matmul_bias",
        )
        return self._out(c.reshape((*lead, m, n)), a)

    def batched_matmul_bias_relu(self, a, b, bias):
        return self._batched_bias(a, b, bias, True)

    def batched_matmul_bias(self, a, b, bias):
        return self._batched_bias(a, b, bias, False)

    def strided_batch_matmul(self, m, k, n, batch_size, a, b):
        """Same as batched_matmul, with the dimensions given explicitly.

        The shape check must NOT go through _dev(): that calls
        ascontiguousarray, which for an F-order input is a full FP64 relayout
        -- and its result was thrown away, because _batched() is handed the
        ORIGINAL arrays and does its own (fused, in-kernel) layout handling.
        Measured at (8, 2048^3) F-order: 25.4 ms of wasted copying on a call
        that otherwise takes 11.3 ms. Shapes alone need no materialisation.
        """
        sa = tuple(a.shape) if hasattr(a, "shape") else tuple(np.shape(a))
        sb = tuple(b.shape) if hasattr(b, "shape") else tuple(np.shape(b))
        if sa != (batch_size, m, k) or sb != (batch_size, k, n):
            raise ValueError("a must be (batch,m,k) and b (batch,k,n)")
        return self._batched(a, b, _BATCH_TF32)

    def tensor_4d_matmul(self, a, b):
        """(b1, b2, m, n) @ (b1, b2, n, n) -> (b1, b2, m, n), TF32 batched."""
        return self._batched(a, b, _BATCH_TF32)

    def tensor_5d_matmul(self, a, b):
        """(b, c, d, h, w) @ (b, c, d, w, nw) -> (b, c, d, h, nw), TF32 batched."""
        return self._batched(a, b, _BATCH_TF32)

    # -- vectors -----------------------------------------------------------
    def vector_matmul(self, v, a):
        v_g, pv = self._vec_ptr(v)
        a_g, pa, at = self._sq_ptr(a)
        n = v_g.shape[0]
        if a_g.shape != (n, n):
            raise ValueError("a must be (n, n) with n = len(v)")
        y = cp.empty(n, dtype=cp.float64)
        self._check(self.lib.rs_vector_matmul(pv, pa, y.data.ptr, n, at), "rs_vector_matmul")
        return self._out(y, v)

    def matmul_vector(self, a, v):
        a_g, pa, at = self._sq_ptr(a)
        v_g, pv = self._vec_ptr(v)
        n = v_g.shape[0]
        if a_g.shape != (n, n):
            raise ValueError("a must be (n, n) with n = len(v)")
        y = cp.empty(n, dtype=cp.float64)
        self._check(self.lib.rs_matmul_vector(pa, pv, y.data.ptr, n, at), "rs_matmul_vector")
        return self._out(y, a)

    def batched_vector_matmul(self, v, a):
        """v: (n, batch) columns are vectors; returns (batch, n) with row i = a @ v[:, i]."""
        v_g, a_g = self._dev(v), self._dev(a)
        n, batch = v_g.shape
        if a_g.shape != (n, n):
            raise ValueError("a must be (n, n) with n = v.shape[0]")
        y = cp.empty((batch, n), dtype=cp.float64)
        self._check(self.lib.rs_batched_vector_matmul(v_g.data.ptr, a_g.data.ptr, y.data.ptr, n, batch), "rs_batched_vector_matmul")
        return self._out(y, v)

    # -- f32 single GEMMs (this crate's own kernel vs cuBLAS) ----------------
    # FP32 in and out. f64 arrays are accepted and converted: a value above 3.4e38 becomes Inf and one below 1.4e-45 becomes 0, without a message.
    def tf32_gemm(self, a, b):
        a_g, b_g = self._dev(a, cp.float32), self._dev(b, cp.float32)
        m, k, n = self._mkn(a_g, 0, b_g, 0)
        c = cp.empty((m, n), dtype=cp.float32)
        self._check(self.lib.rs_tf32_gemm(a_g.data.ptr, b_g.data.ptr, c.data.ptr, m, k, n), "rs_tf32_gemm")
        return self._out(c, a)

    def _gemm_f32(self, sym, a, b):
        a_g, b_g = self._dev(a, cp.float32), self._dev(b, cp.float32)
        m, k, n = self._mkn(a_g, 0, b_g, 0)
        c = cp.empty((m, n), dtype=cp.float32)
        self._check(getattr(self.lib, sym)(a_g.data.ptr, b_g.data.ptr, c.data.ptr, m, k, n), sym)
        return self._out(c, a)

    def gemm_f32_fp16tc(self, a, b):
        """f32 in/out, FP16 tensor cores with FP32 accumulate (COMPUTE_32F_FAST_16F). ~1e-4 error; operands > 65504 overflow."""
        return self._gemm_f32("rs_gemm_f32_fp16tc", a, b)

    def gemm_f32_tf32(self, a, b):
        """f32 in/out, TRUE TF32 tensor cores (COMPUTE_32F_FAST_TF32). ~3e-5 error, full FP32 range."""
        return self._gemm_f32("rs_gemm_f32_tf32", a, b)

    def cublas_tf32_gemm(self, a, b):
        """DEPRECATED: misnamed -- this is FP16 tensor cores, not TF32. Use gemm_f32_fp16tc (or gemm_f32_tf32 for real TF32)."""
        import warnings
        warnings.warn("cublas_tf32_gemm is FP16-tensor-core math; use gemm_f32_fp16tc / gemm_f32_tf32", DeprecationWarning, stacklevel=2)
        return self.gemm_f32_fp16tc(a, b)

    # -- v5.4 Stage 1: FP16 / BF16 / FP32 in-out GEMM and cuBLASLt epilogues ----
    # Arrays are cupy arrays: float16, float32, or uint16 holding bfloat16 bits (cupy has no bf16).
    _DT = {"f32": 0, "f16": 1, "bf16": 2}
    _NP = {"f32": "float32", "f16": "float16", "bf16": "uint16"}
    _EPI = {"none": 0, "bias": 1, "gelu": 2, "gelu_bias": 3}

    @staticmethod
    def _sp(stream):
        """Raw CUstream for the `stream=` argument: None -> 0 (the default stream, old behaviour), a cupy Stream, or an int."""
        if stream is None:
            return 0
        return int(stream.ptr) if hasattr(stream, "ptr") else int(stream)

    def _flags(self, a_trans, b_trans, sync):
        return (1 if a_trans else 0) | (2 if b_trans else 0) | (0 if sync else 16)

    def gemm_ex(self, a, b, dt_in="f16", dt_out=None, a_trans=False, b_trans=False, out=None, sync=True, stream=None):
        """C = A @ B, FP32 accumulate on tensor cores. a_trans/b_trans: the buffer holds the operand transposed (b_trans=True: a (out,in) weight)."""
        dt_out = dt_out or dt_in
        m, k = (a.shape[1], a.shape[0]) if a_trans else a.shape
        k2, n = (b.shape[1], b.shape[0]) if b_trans else b.shape
        if k != k2:
            raise ValueError(f"inner dimensions differ: {k} vs {k2}")
        self._buf("a", a, self._NP[dt_in]); self._buf("b", b, self._NP[dt_in])
        c = self._buf("out", out, self._NP[dt_out], shape=(m, n)) if out is not None else cp.empty((m, n), dtype=self._NP[dt_out])
        self._check(self.lib.rs_gemm_ex(a.data.ptr, b.data.ptr, c.data.ptr, m, k, n, self._DT[dt_in], self._DT[dt_out], self._flags(a_trans, b_trans, sync), self._sp(stream)), "rs_gemm_ex")
        return c

    def gemm_ex_batched(self, a, b, batch, m, k, n, dt_in="f16", dt_out=None, sa=None, sb=None, sc=None, out=None, sync=True, stream=None):
        """Strided-batched C[i] = A[i] @ B[i] (row-major, strides in elements; 0 broadcasts)."""
        dt_out = dt_out or dt_in
        sa = m * k if sa is None else sa; sb = k * n if sb is None else sb; sc = m * n if sc is None else sc
        if min(batch, m, k, n) < 1 or min(sa, sb, sc) < 0 or (batch > 1 and sc < m * n):
            raise ValueError("batch, m, k, n must be >= 1, strides >= 0, and the output stride at least m*n")
        self._buf("a", a, self._NP[dt_in], need=sa * (batch - 1) + m * k)
        self._buf("b", b, self._NP[dt_in], need=sb * (batch - 1) + k * n)
        need_c = sc * (batch - 1) + m * n
        c = self._buf("out", out, self._NP[dt_out], need=need_c) if out is not None else cp.empty((batch, m, n) if sc == m * n else need_c, dtype=self._NP[dt_out])
        self._check(self.lib.rs_gemm_ex_batched(a.data.ptr, b.data.ptr, c.data.ptr, batch, m, k, n, self._DT[dt_in], self._DT[dt_out], self._flags(False, False, sync), sa, sb, sc, self._sp(stream)), "rs_gemm_ex_batched")
        return c

    def lt_gemm(self, a, b, bias=None, epilogue="none", dt_in="f16", dt_out=None, a_trans=False, b_trans=False, out=None, ws_mb=0, sync=True, stream=None):
        """cuBLASLt GEMM, row-major result written directly, epilogue in {none,bias,gelu,gelu_bias} (gelu = cuBLASLt's GELU). bias: n values of type dt_out."""
        dt_out = dt_out or dt_in
        m, k = (a.shape[1], a.shape[0]) if a_trans else a.shape
        k2, n = (b.shape[1], b.shape[0]) if b_trans else b.shape
        if k != k2:
            raise ValueError(f"inner dimensions differ: {k} vs {k2}")
        if not 0 <= ws_mb < 2**31:
            raise ValueError(f"ws_mb must be 0 (default) or a number of MiB, got {ws_mb}")
        if "bias" in epilogue and (bias is None or bias.size != n):
            raise ValueError("bias must have n values")
        if "bias" in epilogue:
            self._buf("bias", bias, self._NP[dt_out])
        self._buf("a", a, self._NP[dt_in]); self._buf("b", b, self._NP[dt_in])
        c = self._buf("out", out, self._NP[dt_out], shape=(m, n)) if out is not None else cp.empty((m, n), dtype=self._NP[dt_out])
        self._check(self.lib.rs_lt_gemm(a.data.ptr, b.data.ptr, c.data.ptr, bias.data.ptr if bias is not None else 0, m, k, n,
                                        self._DT[dt_in], self._DT[dt_out], self._EPI[epilogue], self._flags(a_trans, b_trans, sync), ws_mb, self._sp(stream)), "rs_lt_gemm")
        return c

    def lt_release(self):
        self._check(self.lib.rs_lt_release(), "rs_lt_release")

    def workspace_cleanup(self):
        self._check(self.lib.rs_workspace_cleanup(), "rs_workspace_cleanup")
