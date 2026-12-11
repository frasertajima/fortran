"""Ozaki-II (CRT) GEMM tier: C = A @ B in near-FP64 from INT8 tensor-core GEMMs.  Kernels: crt_gemm.cuf.

    from crt_gemm import crt_matmul
    C = crt_matmul(A, B, nmod=10)        # CuPy float64, C-contiguous; m, n, k multiples of 4

nmod sets the accuracy (about 10^-2.2 per extra modulus, relative to ||a_i|| ||b_j||): 8 -> ~1e-8, 10 -> ~1e-10,
12 -> ~1e-12, 14 -> FP64 level.  Memory: nmod * (m k + k n) int8 + nmod * m n int32 workspace (cached between calls).
"""
import ctypes as C, os
from math import prod, log2
import numpy as np, cupy as cp
from cupy.cuda import cublas, device

MODULI = [256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191]
_lib = C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "crt_gemm_kernels.so"))
_dp = C.c_void_p
_lib.py_crt_set.argtypes = [C.c_int] + [C.POINTER(C.c_int)] * 2 + [C.POINTER(C.c_float)] + [C.POINTER(C.c_int)] \
    + [C.POINTER(C.c_int64)] * 2 + [C.c_int64] * 2
_lib.py_crt_prepare.argtypes = [_dp, _dp] + [C.c_int] * 6 + [_dp] * 4
_lib.py_crt_rebuild.argtypes = [_dp, _dp] + [C.c_int] * 4 + [_dp, _dp, C.c_int]
CUDA_R_8I, CUDA_R_32I, COMPUTE_32I, ALGO_DEFAULT = 3, 10, 72, -1
_set = {"nmod": None}
_ws = {}


def constants(nmod):
    ps = MODULI[:nmod]; M = prod(ps); Mi = [M // p for p in ps]
    return dict(ps=ps, M=M, ys=[pow(x, -1, p) for x, p in zip(Mi, ps)], r23=[2 ** 23 % p for p in ps],
                invp=[1.0 / p for p in ps], mh=[x >> 48 for x in Mi], ml=[x & (2 ** 48 - 1) for x in Mi],
                MH=M >> 48, ML=M & (2 ** 48 - 1),
                )


def beta_for(nmod, k):
    """Operand bits: |C| <= (2^beta + sqrt(k)/2)^2 (Cauchy-Schwarz on 2-norm-scaled rows/cols, plus rounding) must stay below 0.47 M."""
    from math import sqrt
    M = prod(MODULI[:nmod])
    return min(50, int(log2(sqrt(0.47 * M) - sqrt(k) / 2)))


def _setup(nmod):
    if _set["nmod"] == nmod:
        return _set["c"]
    c = constants(nmod)
    I = C.c_int * nmod; F = C.c_float * nmod; L = C.c_int64 * nmod
    _lib.py_crt_set(nmod, I(*c["ps"]), I(*c["r23"]), F(*c["invp"]), I(*c["ys"]), L(*c["mh"]), L(*c["ml"]), c["MH"], c["ML"])
    _set.update(nmod=nmod, c=c)
    return c


def _buf(name, shape, dtype):
    n = int(np.prod(shape)); b = _ws.get(name)
    if b is None or b.size < n or b.dtype != dtype:
        _ws.pop(name, None); b = cp.empty(n, dtype); _ws[name] = b
    return b[:n].reshape(shape)


def _crt_batch(A, B, nmod=10, timing=None):
    """A (nb,m,k), B (nb,k,n): CuPy float64, C-contiguous; m, n, k multiples of 4. All nb x nmod INT8 GEMMs in one batched call."""
    nb, m, k = A.shape; n = B.shape[2]
    c = _setup(nmod); beta = beta_for(nmod, k)
    Ra = _buf("Ra", (nmod * nb, m, k), cp.int8); Rb = _buf("Rb", (nmod * nb, n, k), cp.int8)
    Ro = _buf("Ro", (nmod * nb, m, n), cp.int32)
    ea = _buf("ea", (nb * m,), cp.int32); eb = _buf("eb", (nb * n,), cp.int32)
    C_ = cp.empty((nb, m, n), cp.float64)
    ev = [cp.cuda.Event() for _ in range(4)] if timing is not None else None
    if ev: ev[0].record()
    _lib.py_crt_prepare(A.data.ptr, B.data.ptr, m, n, k, nb, nmod, beta, Ra.data.ptr, Rb.data.ptr, ea.data.ptr, eb.data.ptr)
    if ev: ev[1].record()
    one, zero = np.array([1], np.int32), np.array([0], np.int32)
    # TN: column-major C(m,n) = Ra^T Rb with Ra = A row-major (= col-major (k,m), ld k) and Rb = B^T row-major (= col-major (k,n), ld k).
    # cuBLAS INT8 tensor cores run TN at ~110 TOPS (RTX 4060) against ~27 for NN / NT / TT.
    cublas.gemmStridedBatchedEx(device.get_cublas_handle(), 1, 0, m, n, k, one.ctypes.data,
                                Ra.data.ptr, CUDA_R_8I, k, m * k, Rb.data.ptr, CUDA_R_8I, k, n * k,
                                zero.ctypes.data, Ro.data.ptr, CUDA_R_32I, m, m * n, nmod * nb, COMPUTE_32I, ALGO_DEFAULT)
    if ev: ev[2].record()
    _lib.py_crt_rebuild(Ro.data.ptr, C_.data.ptr, m, n, nb, nmod, ea.data.ptr, eb.data.ptr, beta)
    if ev:
        ev[3].record(); ev[3].synchronize()
        timing.update(prepare=cp.cuda.get_elapsed_time(ev[0], ev[1]), int8=cp.cuda.get_elapsed_time(ev[1], ev[2]),
                      rebuild=cp.cuda.get_elapsed_time(ev[2], ev[3]), beta=beta)
    return C_


def _crt_2d(A, B, nmod=10, out=None, timing=None):
    return _crt_batch(A[None], B[None], nmod, timing)[0]


def _pad(x, u=4):
    r, c = x.shape; pr, pc = -r % u, -c % u
    if pr == 0 and pc == 0:
        return x
    y = cp.zeros((r + pr, c + pc), cp.float64); y[:r, :c] = x
    return y


def crt_matmul(A, B, nmod=10, budget=2 << 30):
    """A @ B for any 2-D float arrays (NumPy or CuPy, any layout, any shape): zero-pads to multiples of 4, splits the rows of A
    when the INT8/INT32 workspace would pass `budget` bytes. Returns the type it was given (NumPy in -> NumPy out)."""
    if not 2 <= nmod <= len(MODULI):
        raise ValueError(f"nmod must be 2..{len(MODULI)}")
    host = isinstance(A, np.ndarray) or isinstance(B, np.ndarray)
    A = cp.ascontiguousarray(cp.asarray(A, dtype=cp.float64)); B = cp.ascontiguousarray(cp.asarray(B, dtype=cp.float64))
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0]:
        raise ValueError(f"cannot multiply {A.shape} by {B.shape}")
    m, k = A.shape; n = B.shape[1]
    if min(m, k, n) == 0:
        out = cp.zeros((m, n)); return cp.asnumpy(out) if host else out
    Bp = _pad(B); kp, npd = Bp.shape
    per_row = nmod * (kp + 4 * npd)                      # bytes per row of A: its residues + the INT32 products
    step = max(4, (int(budget - nmod * kp * npd) // per_row) // 4 * 4)
    out = cp.empty((m, n), cp.float64)
    for r0 in range(0, m, step):
        c = None
        for u in (4, 32, 128):     # cuBLAS rejects some small strided-batched INT8 shapes (m, n, k = 36..124 except 64, 96):
            try:                   # padding further with zeros always finds a supported one
                c = _crt_2d(_pad(A[r0:r0 + step], u), _pad(B, u) if u > 4 else Bp, nmod); break
            except cublas.CUBLASError:
                if u == 128: raise
        out[r0:r0 + step] = c[:min(step, m - r0), :n]
    return cp.asnumpy(out) if host else out


def _pad3(x, u):
    nb, r, c = x.shape; pr, pc = -r % u, -c % u
    if pr == 0 and pc == 0:
        return x
    y = cp.zeros((nb, r + pr, c + pc), cp.float64); y[:, :r, :c] = x
    return y


def crt_batched(A, B, nmod=10, budget=2 << 30):
    """(..., m, k) @ (..., k, n), same leading dimensions: all matrices and moduli in one INT8 batched GEMM
    (chunks of matrices when the workspace would pass `budget` bytes; a single matrix too big goes through crt_matmul)."""
    if A.shape[:-2] != B.shape[:-2]:
        raise ValueError("Batch dimensions must match")
    if not 2 <= nmod <= len(MODULI):
        raise ValueError(f"nmod must be 2..{len(MODULI)}")
    host = isinstance(A, np.ndarray) or isinstance(B, np.ndarray)
    A = cp.asarray(A, dtype=cp.float64); B = cp.asarray(B, dtype=cp.float64)
    lead = A.shape[:-2]; nb = int(np.prod(lead)) if lead else 1
    m, k = A.shape[-2:]; n = B.shape[-1]
    if A.shape[-1] != B.shape[-2]:
        raise ValueError(f"cannot multiply {A.shape} by {B.shape}")
    A3 = cp.ascontiguousarray(A.reshape(nb, m, k)); B3 = cp.ascontiguousarray(B.reshape(nb, k, n))
    out = cp.empty((nb, m, n), cp.float64)
    if min(m, k, n, nb) == 0:
        out[:] = 0
    else:
        per = nmod * (-m % 4 + m) * ((-k % 4 + k) + 4 * (-n % 4 + n)) + nmod * (-k % 4 + k) * (-n % 4 + n)
        step = int(budget // max(per, 1))
        if step < 1:
            for i in range(nb):
                out[i] = crt_matmul(A3[i], B3[i], nmod, budget)
        else:
            for b0 in range(0, nb, step):
                a_, b_ = A3[b0:b0 + step], B3[b0:b0 + step]
                for u in (4, 32, 128):
                    try:
                        c = _crt_batch(_pad3(a_, u), _pad3(b_, u), nmod); break
                    except cublas.CUBLASError:
                        if u == 128: raise
                out[b0:b0 + step] = c[:, :m, :n]
    out = out.reshape(*lead, m, n)
    return cp.asnumpy(out) if host else out
