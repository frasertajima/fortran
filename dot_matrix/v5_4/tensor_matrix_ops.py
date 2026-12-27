"""tensor_matrix_ops -- CuPy-facing wrapper for cuda_matlib.so, the CUDA Fortran engine (source: fortran_matlib/).

rust_matrix_ops.RustMatrixOps has the same methods on the Rust engine.  Import this module BEFORE cupy: cupy otherwise
loads its own older cuBLAS, which the engines cannot use.
"""
import os

from cublas_preload import find_cublas_dir, preload_system_cublas


def _refuse_older_cublas():
    """An error message instead of a segmentation fault when another cuBLAS is already loaded."""
    want = os.path.realpath(find_cublas_dir())
    with open("/proc/self/maps") as f:
        loaded = {line.split(None, 5)[5].strip() for line in f if "/libcublas" in line}
    other = sorted(p for p in loaded if os.path.dirname(os.path.realpath(p)) != want)
    if other:
        raise ImportError(f"cupy has already loaded {other[0]}, but the engine needs the one in {want}. "
                          "Restart the kernel and import tensor_matrix_ops before cupy.")


_refuse_older_cublas()
preload_system_cublas(quiet=True)

import numpy as np
import cupy as cp
import ctypes
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # crt_gemm.py lives next to this file
import time

# Define module-level variables for the singleton pattern
_CUDA_INITIALIZED = False
_LIB_INSTANCE = None

# Add this method after the imports but before the TensorMatrixOps class
def _get_singleton_library(lib_path):
    """Get or initialize the singleton library instance."""
    global _CUDA_INITIALIZED, _LIB_INSTANCE

    # If already initialized, return the existing instance
    if _CUDA_INITIALIZED and _LIB_INSTANCE is not None:
        return _LIB_INSTANCE

    # Otherwise, load the library
    try:
        print(f"Loading library: {lib_path}")
        _LIB_INSTANCE = ctypes.CDLL(lib_path)
        return _LIB_INSTANCE
    except Exception as e:
        print(f"Error loading library: {e}")
        raise

class TensorMatrixOps:
    """GPU-accelerated matrix operations using CUDA Fortran tensor cores (v5).

    Core operations
    ---------------
    matmul(a, b)                         FP64→TF32→FP64 rect GEMM  (~60× CuPy, ~1e-5 accuracy)
    matrix_power(a, p)                   A^p via repeated TF32 GEMMs
    improved_matmul32(a, b)              Ozaki 5×FP32 GEMMs → FP64 accum; ~1e-7 accuracy, ~6× FP64
    improved_matmul64(a, b)              Stock cublasDgemm via cp.matmul; FP64 accuracy (~1e-15)
    batched_matmul(a, b)                 Strided-batched TF32 GEMM
    batched_matmul_fp64(a, b)            Strided-batched FP64 GEMM (exact)
    vector_matmul(v, a)                  v @ A  (DGEMV)
    matmul_vector(a, v)                  A @ v  (DGEMV)
    batched_vector_matmul(v, a)          Batched A @ v (TF32)
    tensor_4d_matmul(a, b)              4-D batched matmul
    tensor_5d_matmul(a, b)              5-D batched matmul

    v5: cuBLAS-lt epilogue fusion (new in v5)
    -----------------------------------------
    batched_matmul_bias_relu(a, b, bias)
        Computes relu(a @ b + bias) in a single fused GEMM kernel.
        Bias and ReLU run in the GEMM output registers before the result
        is written to global memory, eliminating one full memory round-trip
        versus the unfused pattern:
            c = batched_matmul(a, b)
            c = cp.maximum(c + bias[:, None], 0.0)

        Measured speedups on RTX 4060 (min over 10 runs):

        F/U = fused vs unfused TF32 (fusion benefit only):
            (8, 128³)           1.12×   ← crossover point
            (8, 256³)           1.29×
            (8, 1024³)          1.16×
            fc1 (512×2048×128)  1.24×
            fc2 (256×512×128)   1.57×
            fc3 (10×256×128)    1.67×

        F/C = fused vs CuPy FP64 (full replacement gain, TF32 + fusion):
            (8, 256³)           7.77×
            (8, 1024³)         20.13×
            (8, 2048³)         30.46×
            fc1 (512×2048×128) 12.03×
            fc2 (256×512×128)   3.35×

        F/C is dominated by TF32 vs FP64 (~10–20×); fusion adds 4–67%
        on top. Do not read F/C as the fusion-only benefit.

        CROSSOVER WARNING: for output matrices smaller than ~16,000
        elements per batch slice (roughly 128³ per element), the
        cuBLAS-lt fixed overhead exceeds the round-trip savings and
        fused is ~10% SLOWER than unfused:
            (8, 16³)   F/U = 0.88×  — use batched_matmul instead
            (8, 32³)   F/U = 0.89×  — use batched_matmul instead
            (8, 64³)   F/U = 0.90×  — use batched_matmul instead

        When to use: output size per batch element ≥ ~16K elements
        (all FC layer shapes clear this threshold comfortably).

    batched_matmul_bias(a, b, bias)
        Same as batched_matmul_bias_relu but without ReLU. Use for the
        last FC layer (pre-softmax) or any linear/separate activation.
        Same crossover threshold applies.

    Function selection guide
    ------------------------
    GEMM + bias + relu, output ≥ ~16K elements  →  batched_matmul_bias_relu
    GEMM + bias only,   output ≥ ~16K elements  →  batched_matmul_bias
    GEMM only, OR output < ~16K elements         →  batched_matmul
    FP64 accuracy required                       →  batched_matmul_fp64
    Replacing cp.matmul + bias + relu anywhere   →  batched_matmul_bias_relu (3–30× gain)

    Implementation notes
    --------------------
    Both fused functions are backed by cublaslt_bridge.c which holds a
    persistent cublasLtHandle_t and a 16-entry algo cache keyed by
    (M, K, N, epilogue). The cuBLAS-lt heuristic runs once per unique
    shape; subsequent calls reuse the cached algorithm with zero overhead.
    Workspace: 4 MB static GPU allocation shared across all calls.
    """


    # Then modify your __init__ method to use the function:
    def __init__(self, lib_path=None, tensor_cores=None):
        import os
        if lib_path is None:
            lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cuda_matlib.so')
        """Initialize with proper device capability detection and tensor core configuration.

        Args:
            lib_path: Path to the compiled CUDA Fortran library
            tensor_cores: Number of tensor cores to use. None means use default.
        """
        global _CUDA_INITIALIZED

        try:
            # Initialize CUDA first
            self._init_cuda()

            # Get the singleton library instance
            self.lib = _get_singleton_library(lib_path)

            # Set up function signatures first
            self._setup_functions()

            # Initialize CUDA and cuBLAS first - but only once across all instances
            if not _CUDA_INITIALIZED:
                print("Initializing CUDA resources (one-time operation)...")
                self.lib.py_initialize_cuda_resources()
                _CUDA_INITIALIZED = True
                print("CUDA resources initialized")

        except Exception as e:
            print(f"Initialization error: {e}")
            raise

    def _init_cuda(self):
        """Initialize CUDA runtime and memory pools."""
        print("Initializing CUDA...")
        self.device = cp.cuda.Device(0)
        self.device.use()
        # Initialize memory pools
        self.mempool = cp.get_default_memory_pool()
        self.pinned_mempool = cp.get_default_pinned_memory_pool()
        self.stream = cp.cuda.Stream()
        print("CUDA initialization complete")

        # Initialize cuBLAS and CUDA resources done by fortran

    def _setup_functions(self):
        """Configure library function signatures."""
        # Core device functions
        self.lib.py_initialize_cuda_resources.argtypes = []
        self.lib.py_initialize_cuda_resources.restype = None

        # Set up all function signatures
        # (a, c, n, power, mode) -- mode 0 = TF32, 1 = tc_split chain
        self.lib.py_matrix_dot.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]

        self.lib.py_improved_matmul32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self.lib.py_improved_matmul32.restype = None

        self.lib.py_matmul_tc_split.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self.lib.py_matmul_tc_split.restype = None

        self.lib.py_tensor_matrix_multiply.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]

        self.lib.py_batched_matmul.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]

        self.lib.py_batched_matmul_fp64.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]

        self.lib.py_batched_matmul_tc_split.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]
        self.lib.py_batched_matmul_tc_split.restype = None

        # v5: epilogue-fused GEMM + bias + relu / bias-only
        self.lib.py_batched_matmul_bias_relu.argtypes = [
            ctypes.c_void_p,  # a  (batch, m, k) fp64
            ctypes.c_void_p,  # b  (batch, k, n) fp64
            ctypes.c_void_p,  # c  (batch, m, n) fp64
            ctypes.c_void_p,  # bias (m,) fp64
            ctypes.c_int,     # m
            ctypes.c_int,     # k
            ctypes.c_int,     # n
            ctypes.c_int,     # batch_size
        ]
        self.lib.py_batched_matmul_bias_relu.restype = None

        self.lib.py_batched_matmul_bias.argtypes = [
            ctypes.c_void_p,  # a
            ctypes.c_void_p,  # b
            ctypes.c_void_p,  # c
            ctypes.c_void_p,  # bias
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self.lib.py_batched_matmul_bias.restype = None

        self.lib.py_vector_matrix_multiply.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int
        ]

        self.lib.py_matrix_vector_multiply.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int
        ]

        self.lib.py_batched_vector_multiply.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int
        ]

        self.lib.py_strided_batch_multiply.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,   # a, b, c
            ctypes.c_int, ctypes.c_int, ctypes.c_int,            # m, k, n
            ctypes.c_int,                                        # batch_size
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,      # a (batch,row,col)
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,      # b (batch,row,col)
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,      # c (batch,row,col)
        ]

        # 4D tensor operation
        self.lib.py_tensor_4d_matmul.argtypes = [
            ctypes.c_void_p,    # Input tensor A
            ctypes.c_void_p,    # Input tensor B (weight)
            ctypes.c_void_p,    # Output tensor C
            ctypes.c_int,       # batch_size
            ctypes.c_int        # n (Matrix dimension)
        ]

        # 5D tensor operation - corrected to match Fortran
        self.lib.py_tensor_5d_matmul.argtypes = [
            ctypes.c_void_p,    # Input tensor A
            ctypes.c_void_p,    # Input tensor B
            ctypes.c_void_p,    # Output tensor C
            ctypes.c_int,       # batch_size
            ctypes.c_int,       # channels
            ctypes.c_int,       # depth
            ctypes.c_int,       # height
            ctypes.c_int,       # width
            ctypes.c_int        # new_width  <-- Added this argument
        ]
        self.lib.py_tensor_5d_matmul.restype = None

        # v4: workspace pool cleanup
        self.lib.py_workspace_cleanup.argtypes = []
        self.lib.py_workspace_cleanup.restype = None

        print("Function signatures configured")

    def workspace_cleanup(self):
        """Release the persistent FP32/FP16 device workspace pools.

        The pool grows on demand and is reused across calls (zero-cost when the
        same shape is reused, as in a training loop).  Call this at session end
        or when you want to reclaim the device memory explicitly.
        """
        self.lib.py_workspace_cleanup()



    def matrix_dot(self, a, power=1):
        """Compute matrix power A^n."""
        if not isinstance(a, (np.ndarray, cp.ndarray)):
            raise TypeError("Input must be numpy or cupy array")

        if a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise ValueError("Input must be square matrix")

        # Convert to GPU array in Fortran order
        a_gpu = cp.asfortranarray(cp.asarray(a, dtype=cp.float64))
        c_gpu = cp.zeros_like(a_gpu, order='F')

        # Call Fortran function
        self.lib.py_matrix_dot(
            ctypes.c_void_p(a_gpu.data.ptr),
            ctypes.c_void_p(c_gpu.data.ptr),
            ctypes.c_int(a_gpu.shape[0]),
            ctypes.c_int(power),
            ctypes.c_int(0)          # TF32; see matrix_power(mode=...)
        )

        cp.cuda.Stream.null.synchronize()
        return cp.asnumpy(c_gpu) if isinstance(a, np.ndarray) else c_gpu

    def improved_matmul32(self, a, b):
        """A @ B — Ozaki 5×exact-FP32 GEMMs + FP64 accumulation. FP32 accuracy (~1e-7), ~12× FP64 on RTX 4060."""
        a_f = cp.asfortranarray(cp.asarray(a, dtype=cp.float64))
        b_f = cp.asfortranarray(cp.asarray(b, dtype=cp.float64))
        M, K = a_f.shape
        _, N = b_f.shape
        c_f = cp.empty((M, N), dtype=cp.float64, order='F')
        self.lib.py_improved_matmul32(
            ctypes.c_void_p(a_f.data.ptr), ctypes.c_void_p(b_f.data.ptr),
            ctypes.c_void_p(c_f.data.ptr),
            ctypes.c_int(M), ctypes.c_int(K), ctypes.c_int(N))
        cp.cuda.Stream.null.synchronize()
        return cp.asnumpy(c_f) if isinstance(a, np.ndarray) else c_f

    def matmul_tc_split(self, a, b):
        """A @ B — hybrid split: exact-FP32 main term + TF32 correction terms.

        Algorithm:
            Split A = Ah + Al,  B = Bh + Bl  (Ah = FP32(A), Al = A - Ah, etc.)
            T1 = exact_FP32_GEMM(Ah, Bh)   main term, CUDA cores
            T2 = TF32_GEMM(Ah, Bl)         correction (~1e-7 magnitude), tensor cores
            T3 = TF32_GEMM(Al, Bh)         correction (~1e-7 magnitude), tensor cores
            C  = FP64(T1 + T2 + T3)

        TF32 error in T2/T3 is ~1e-5 x |correction| ~ 1e-12 x |A||B| -- negligible.
        Accuracy: ~1e-6 to 1e-7 (limited by FP32 accumulation in T1 for large N).
        Speed: 3 GEMMs (1 exact-FP32 + 2 TF32) vs 5 exact-FP32 in improved_matmul32.

        Use when: improved_matmul32 accuracy is sufficient but speed matters,
                  or when you want tensor cores involved in the computation.
        """
        a_f = cp.asfortranarray(cp.asarray(a, dtype=cp.float64))
        b_f = cp.asfortranarray(cp.asarray(b, dtype=cp.float64))
        M, K = a_f.shape
        _, N = b_f.shape
        c_f = cp.empty((M, N), dtype=cp.float64, order='F')
        self.lib.py_matmul_tc_split(
            ctypes.c_void_p(a_f.data.ptr), ctypes.c_void_p(b_f.data.ptr),
            ctypes.c_void_p(c_f.data.ptr),
            ctypes.c_int(M), ctypes.c_int(K), ctypes.c_int(N))
        cp.cuda.Stream.null.synchronize()
        return cp.asnumpy(c_f) if isinstance(a, np.ndarray) else c_f

    def matmul_crt(self, a, b, nmod=10):
        """A @ B by Ozaki scheme II (v5.3): exact INT8 tensor-core GEMMs modulo small primes, rebuilt by the CRT.

        nmod sets the accuracy, error relative to |a_i||b_j| (rows of A and columns of B are scaled by their 2-norm, so
        there is no FP16 range limit and no scale guard):   7 -> ~3e-8 (about tc_split's speed, 10x its accuracy),
        10 -> ~6e-12 (default; 7-10x faster than FP64 for n >= 512), 12 -> ~5e-14, 14 -> ~3e-15 (FP64 level).
        Any 2-D shape and layout (padded to multiples of 4 internally); NumPy in -> NumPy out, CuPy in -> CuPy out.
        NaN/Inf in a row of A or column of B gives NaN across that output row/column. Real only."""
        from crt_gemm import crt_matmul
        return crt_matmul(a, b, nmod)

    def batched_matmul_crt(self, a, b, nmod=10):
        """Batched matmul_crt: (..., m, k) @ (..., k, n). One CRT GEMM per matrix (no cross-batch fusion yet)."""
        from crt_gemm import crt_batched
        return crt_batched(a, b, nmod)

    def improved_matmul64(self, a, b):
        """A @ B — stock cublasDgemm (via cp.matmul). FP64 accuracy (~1e-15), same speed as CuPy."""
        a_g = cp.asarray(a, dtype=cp.float64)
        b_g = cp.asarray(b, dtype=cp.float64)
        c = cp.matmul(a_g, b_g)
        return cp.asnumpy(c) if isinstance(a, np.ndarray) else c

    def matrix_power(self, a, power, mode="tf32"):
        """Compute matrix power A^n using tensor cores.

        Args:
            a: Square matrix (numpy or cupy array)
            power: Integer power to raise matrix to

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

        Returns:
            Result of A^power, same type as input
        """
        if not isinstance(a, (np.ndarray, cp.ndarray)):
            raise TypeError("Input must be numpy or cupy array")

        if mode not in ("tf32", "tc_split"):
            raise ValueError(f"mode must be 'tf32' or 'tc_split', got {mode!r}")
        if not isinstance(power, (int, np.integer)) or power < 1:
            raise ValueError(f"power must be an integer >= 1, got {power!r}")

        a_gpu = cp.asarray(a, dtype=cp.float64)
        if a_gpu.shape[0] != a_gpu.shape[1]:
            raise ValueError("Matrix must be square")

        n = a_gpu.shape[0]
        c_gpu = cp.empty_like(a_gpu)

        self.lib.py_matrix_dot(
            ctypes.c_void_p(a_gpu.data.ptr),
            ctypes.c_void_p(c_gpu.data.ptr),
            n, power, 0 if mode == "tf32" else 1
        )

        return cp.asnumpy(c_gpu) if isinstance(a, np.ndarray) else c_gpu

    def matmul(self, a, b):
        """Compute matrix multiplication with Fortran BLAS conventions.
        Args:
            a: Matrix (batch_size x hidden_size)
            b: Matrix (hidden_size x output_size)
        """
        # Convert to Fortran ordering
        a_f = cp.asfortranarray(a, dtype=cp.float64)  # (M x K)
        b_f = cp.asfortranarray(b, dtype=cp.float64)  # (K x N)

        M, K = a_f.shape
        _, N = b_f.shape

        # Create output array in Fortran order
        c_f = cp.empty((M, N), dtype=cp.float64, order='F')

        #print(f"DEBUG:")
        #print(f"a shape: {a_f.shape}, order F: {a_f.flags.f_contiguous}")
        #print(f"b shape: {b_f.shape}, order F: {b_f.flags.f_contiguous}")
        #print(f"c shape: {c_f.shape}, order F: {c_f.flags.f_contiguous}")
        #print(f"M={M}, K={K}, N={N}")

        # BLAS DGEMM: C = alpha*A*B + beta*C
        self.lib.py_tensor_matrix_multiply(
            ctypes.c_void_p(a_f.data.ptr),
            ctypes.c_void_p(b_f.data.ptr),
            ctypes.c_void_p(c_f.data.ptr),
            ctypes.c_int(M),   # rows of A
            ctypes.c_int(K),   # cols of A = rows of B
            ctypes.c_int(N),   # cols of B
            ctypes.c_int(1)    # iterations
        )

        return c_f  # Already in correct shape

    """def batched_vector_matmul(self, v, a):
        #Compute batched vector-matrix multiplication matching Fortran dimensions.
        #Args:
        #    v: Batch of vectors (input_size x batch_size)
        #    a: Matrix (input_size x hidden_size)
        #
        input_size, batch_size = v.shape
        _, hidden_size = a.shape

        #print(f"DEBUG batched dimensions:")
        #print(f"v: {v.shape} - (input_size x batch_size)")
        #print(f"a: {a.shape} - (input_size x hidden_size)")

        # Need to pad matrix 'a' to be square (n x n) as expected by Fortran
        n = max(input_size, hidden_size)
        a_padded = cp.zeros((n, n), dtype=cp.float64, order='F')
        a_padded[:input_size, :hidden_size] = a

        # Convert vectors to Fortran order
        v_f = cp.asfortranarray(v, dtype=cp.float64)

        # Create output array matching Fortran expectations
        c_f = cp.empty((n, batch_size), dtype=cp.float64, order='F')

        #print(f"Padded dimensions:")
        #print(f"a_padded: {a_padded.shape} - (n x n)")
        #print(f"v_f: {v_f.shape} - (n x batch_size)")
        #print(f"c_f: {c_f.shape} - (n x batch_size)")

        try:
            self.lib.py_batched_vector_multiply(
                ctypes.c_void_p(v_f.data.ptr),
                ctypes.c_void_p(a_padded.data.ptr),
                ctypes.c_void_p(c_f.data.ptr),
                ctypes.c_int(n),
                ctypes.c_int(batch_size)
            )

            # Extract the relevant part of the result and reshape
            result = c_f[:hidden_size, :].T  # Transpose to get (batch_size x hidden_size)
            return cp.asfortranarray(result)

        except Exception as e:
            print(f"Error in batched_vector_matmul: {e}")
            print(f"Padded matrix:\n{a_padded}")
            print(f"Input vectors:\n{v_f}")
            raise"""

    def batched_vector_matmul(self, v, a):
        """Batched matrix-vector products with a shared matrix: A·v_b per batch.

        NOTE (v5.1 doc fix): despite the name, this computes A·v for each
        batch column (the batched analog of matmul_vector, NOT vector_matmul).
        Layout handling is correct (a_padded is built Fortran-order); only the
        original docstring was misleading.  Behavior is unchanged.

        Args:
            v: Batch of vectors (input_size x batch_size)
            a: Matrix (input_size x hidden_size)
        """
        input_size, batch_size = v.shape
        _, hidden_size = a.shape

        # Need to pad matrix 'a' to be square (n x n) as expected by Fortran
        n = max(input_size, hidden_size)
        a_padded = cp.zeros((n, n), dtype=cp.float64, order='F')
        a_padded[:input_size, :hidden_size] = a

        # Convert vectors to Fortran order and ensure column orientation
        v_f = cp.asfortranarray(v, dtype=cp.float64)

        # Create output array matching Fortran expectations
        c_f = cp.empty((n, batch_size), dtype=cp.float64, order='F')

        try:
            self.lib.py_batched_vector_multiply(
                ctypes.c_void_p(v_f.data.ptr),
                ctypes.c_void_p(a_padded.data.ptr),
                ctypes.c_void_p(c_f.data.ptr),
                ctypes.c_int(n),
                ctypes.c_int(batch_size)
            )

            # Extract the relevant part of the result and reshape
            result = c_f[:hidden_size, :].T  # Transpose to get (batch_size x hidden_size)
            return cp.asfortranarray(result)

        except Exception as e:
            print(f"Error in batched_vector_matmul: {e}")
            raise

    def batched_matmul(self, a, b):
        """Compute batched matrix multiplication.

        Args:
            a: Batch of matrices (..., m, k)
            b: Batch of matrices (..., k, n)

        Returns:
            Batch of matrix products (..., m, n)
        """
        if a.shape[:-2] != b.shape[:-2]:
            raise ValueError("Batch dimensions must match")

        batch_size = np.prod(a.shape[:-2])
        m, k = a.shape[-2:]
        n = b.shape[-1]

        a_gpu = cp.asarray(a.reshape(batch_size, m, k))
        b_gpu = cp.asarray(b.reshape(batch_size, k, n))
        c_gpu = cp.empty((batch_size, m, n), dtype=cp.float64)

        self.lib.py_batched_matmul(
            ctypes.c_void_p(a_gpu.data.ptr),
            ctypes.c_void_p(b_gpu.data.ptr),
            ctypes.c_void_p(c_gpu.data.ptr),
            m, k, n, batch_size
        )

        result = cp.asnumpy(c_gpu) if isinstance(a, np.ndarray) else c_gpu
        return result.reshape((*a.shape[:-2], m, n))

    @staticmethod
    def _all_f32(*arrays):
        return all(getattr(x, "dtype", None) == np.float32 for x in arrays)

    def _batched_bias_f32(self, a, b, bias, relu):
        """FP32 in, FP32 out (v5.3) -- skips the FP64<->FP32 conversions.

        **Layout follows the activation block**, as on the Rust side. With a
        C-order `b`, A and B are staged row-major -> column-major for the C
        bridge's OP_N layouts and the result is transposed back on the way out.
        With an **F-order** 2-D `b` the F-order path is taken instead
        (`lt_matmul_bias_*_fp32_t`): A is consumed via OP_T, B is already
        column-major, and D lands column-major straight in the result -- no
        staging and no transpose, and the result is itself a valid `b` for the
        next layer. Weights stay C-order either way.
        """
        two_d = getattr(b, "ndim", None) == 2
        b_cm = bool(two_d and getattr(b, "flags", None) is not None
                    and b.flags.f_contiguous and not b.flags.c_contiguous)

        if b_cm:
            m, k = a.shape[-2:]
            n = b.shape[-1]
            a_gpu = cp.ascontiguousarray(cp.asarray(a.reshape(m, k), dtype=cp.float32))
            b_gpu = cp.asarray(b, dtype=cp.float32)
            bias_gpu = cp.ascontiguousarray(cp.asarray(bias, dtype=cp.float32))
            c_gpu = cp.empty((m, n), dtype=cp.float32, order="F")
            fn = (self.lib.py_batched_matmul_bias_relu_f32_t if relu
                  else self.lib.py_batched_matmul_bias_f32_t)
            fn(ctypes.c_void_p(a_gpu.data.ptr), ctypes.c_void_p(b_gpu.data.ptr),
               ctypes.c_void_p(c_gpu.data.ptr), ctypes.c_void_p(bias_gpu.data.ptr),
               ctypes.c_int(m), ctypes.c_int(k), ctypes.c_int(n))
            cp.cuda.Stream.null.synchronize()
            return cp.asnumpy(c_gpu) if isinstance(a, np.ndarray) else c_gpu

        batch_size = int(np.prod(a.shape[:-2]))
        m, k = a.shape[-2:]
        n = b.shape[-1]

        a_gpu = cp.ascontiguousarray(cp.asarray(a.reshape(batch_size, m, k), dtype=cp.float32))
        b_gpu = cp.ascontiguousarray(cp.asarray(b.reshape(batch_size, k, n), dtype=cp.float32))
        c_gpu = cp.empty((batch_size, m, n), dtype=cp.float32)
        bias_gpu = cp.ascontiguousarray(cp.asarray(bias, dtype=cp.float32))

        fn = (self.lib.py_batched_matmul_bias_relu_f32 if relu
              else self.lib.py_batched_matmul_bias_f32)
        fn(ctypes.c_void_p(a_gpu.data.ptr), ctypes.c_void_p(b_gpu.data.ptr),
           ctypes.c_void_p(c_gpu.data.ptr), ctypes.c_void_p(bias_gpu.data.ptr),
           ctypes.c_int(m), ctypes.c_int(k), ctypes.c_int(n), ctypes.c_int(batch_size))
        cp.cuda.Stream.null.synchronize()
        result = cp.asnumpy(c_gpu) if isinstance(a, np.ndarray) else c_gpu
        return result.reshape((*a.shape[:-2], m, n))

    def batched_matmul_bias_relu(self, a, b, bias):
        """Fused GEMM + bias-add + ReLU via cuBLAS-lt epilogue (v5).

        Exact FP32 compute (~1.5e-7) by default; TME_EPILOGUE_TF32=1 selects
        TF32 tensor cores instead (~1e-4, 0-31% faster).  rust_matlib reads
        the same variable, so both engines stay in one precision tier.

        Eliminates the global-memory round-trip between the GEMM output and the
        separate bias/activation kernel. Bias and ReLU run in the GEMM output
        registers before the result is written to global memory.

        Args:
            a:    (batch, m, k) fp64
            b:    (batch, k, n) fp64
            bias: (m,) fp64 — one value per output row

        Returns:
            c: (batch, m, n) fp64, with relu(a@b + bias) applied element-wise
        """
        # float32 in -> float32 out, through the v5.3 conversion-free path.
        if self._all_f32(a, b, bias):
            return self._batched_bias_f32(a, b, bias, True)

        batch_size = int(np.prod(a.shape[:-2]))
        m, k = a.shape[-2:]
        n = b.shape[-1]

        a_gpu    = cp.ascontiguousarray(cp.asarray(a.reshape(batch_size, m, k), dtype=cp.float64))
        b_gpu    = cp.ascontiguousarray(cp.asarray(b.reshape(batch_size, k, n), dtype=cp.float64))
        c_gpu    = cp.empty((batch_size, m, n), dtype=cp.float64)
        bias_gpu = cp.ascontiguousarray(cp.asarray(bias, dtype=cp.float64))

        self.lib.py_batched_matmul_bias_relu(
            ctypes.c_void_p(a_gpu.data.ptr),
            ctypes.c_void_p(b_gpu.data.ptr),
            ctypes.c_void_p(c_gpu.data.ptr),
            ctypes.c_void_p(bias_gpu.data.ptr),
            ctypes.c_int(m), ctypes.c_int(k), ctypes.c_int(n), ctypes.c_int(batch_size),
        )
        cp.cuda.Stream.null.synchronize()
        result = cp.asnumpy(c_gpu) if isinstance(a, np.ndarray) else c_gpu
        return result.reshape((*a.shape[:-2], m, n))

    def batched_matmul_bias(self, a, b, bias):
        """Fused GEMM + bias-add via cuBLAS-lt epilogue (v5), no activation.

        Exact FP32 compute by default; see batched_matmul_bias_relu and
        TME_EPILOGUE_TF32.

        Same as batched_matmul_bias_relu but without ReLU — negative values are
        preserved. Use when you need bias fusion without clamping to zero.
        """
        # float32 in -> float32 out, through the v5.3 conversion-free path.
        if self._all_f32(a, b, bias):
            return self._batched_bias_f32(a, b, bias, False)

        batch_size = int(np.prod(a.shape[:-2]))
        m, k = a.shape[-2:]
        n = b.shape[-1]

        a_gpu    = cp.ascontiguousarray(cp.asarray(a.reshape(batch_size, m, k), dtype=cp.float64))
        b_gpu    = cp.ascontiguousarray(cp.asarray(b.reshape(batch_size, k, n), dtype=cp.float64))
        c_gpu    = cp.empty((batch_size, m, n), dtype=cp.float64)
        bias_gpu = cp.ascontiguousarray(cp.asarray(bias, dtype=cp.float64))

        self.lib.py_batched_matmul_bias(
            ctypes.c_void_p(a_gpu.data.ptr),
            ctypes.c_void_p(b_gpu.data.ptr),
            ctypes.c_void_p(c_gpu.data.ptr),
            ctypes.c_void_p(bias_gpu.data.ptr),
            ctypes.c_int(m), ctypes.c_int(k), ctypes.c_int(n), ctypes.c_int(batch_size),
        )
        cp.cuda.Stream.null.synchronize()
        result = cp.asnumpy(c_gpu) if isinstance(a, np.ndarray) else c_gpu
        return result.reshape((*a.shape[:-2], m, n))

    def batched_matmul_fp64(self, a, b):
        """Compute batched matrix multiplication with FP64 precision.

        Uses cublasDgemmStridedBatched for perfect accuracy (e-13 to e-16) but slower
        performance (~40x slower than tensor core version). Use when accuracy is critical.

        Args:
            a: Batch of matrices (..., m, k)
            b: Batch of matrices (..., k, n)

        Returns:
            Batch of matrix products (..., m, n)
        """
        if a.shape[:-2] != b.shape[:-2]:
            raise ValueError("Batch dimensions must match")

        batch_size = np.prod(a.shape[:-2])
        m, k = a.shape[-2:]
        n = b.shape[-1]

        # CRITICAL: Ensure C-order for strided batched GEMM
        # Convert to CuPy if needed, then ensure C-contiguous
        a_reshaped = a.reshape(batch_size, m, k)
        b_reshaped = b.reshape(batch_size, k, n)

        if isinstance(a, np.ndarray):
            a_gpu = cp.asarray(a_reshaped, order='C')
            b_gpu = cp.asarray(b_reshaped, order='C')
        else:
            a_gpu = cp.ascontiguousarray(a_reshaped)
            b_gpu = cp.ascontiguousarray(b_reshaped)

        c_gpu = cp.empty((batch_size, m, n), dtype=cp.float64, order='C')

        self.lib.py_batched_matmul_fp64(
            ctypes.c_void_p(a_gpu.data.ptr),
            ctypes.c_void_p(b_gpu.data.ptr),
            ctypes.c_void_p(c_gpu.data.ptr),
            m, k, n, batch_size
        )

        result = cp.asnumpy(c_gpu) if isinstance(a, np.ndarray) else c_gpu
        return result.reshape((*a.shape[:-2], m, n))

    def batched_matmul_tc_split(self, a, b):
        """Compute batched matrix multiplication with Ozaki split precision.

        3-GEMM algorithm: T1=Ah*Bh (exact FP32), T2=Ah*Bl (TF32), T3=Al*Bh (TF32).
        C = FP64(T1) + FP64(T2) + FP64(T3).

        Accuracy: ~1e-6 relative (matches improved_matmul32).
        Speed: ~3x faster than batched_matmul_fp64, close to batched_matmul (TF32).

        Args:
            a: Batch of matrices (..., m, k) FP64
            b: Batch of matrices (..., k, n) FP64

        Returns:
            Batch of matrix products (..., m, n) FP64
        """
        if a.shape[:-2] != b.shape[:-2]:
            raise ValueError("Batch dimensions must match")

        batch_size = int(np.prod(a.shape[:-2]))
        m, k = a.shape[-2:]
        n = b.shape[-1]

        a_reshaped = a.reshape(batch_size, m, k)
        b_reshaped = b.reshape(batch_size, k, n)

        if isinstance(a, np.ndarray):
            a_gpu = cp.asarray(a_reshaped, dtype=cp.float64, order='C')
            b_gpu = cp.asarray(b_reshaped, dtype=cp.float64, order='C')
        else:
            a_gpu = cp.ascontiguousarray(a_reshaped, dtype=cp.float64)
            b_gpu = cp.ascontiguousarray(b_reshaped, dtype=cp.float64)

        c_gpu = cp.empty((batch_size, m, n), dtype=cp.float64, order='C')

        self.lib.py_batched_matmul_tc_split(
            ctypes.c_void_p(a_gpu.data.ptr),
            ctypes.c_void_p(b_gpu.data.ptr),
            ctypes.c_void_p(c_gpu.data.ptr),
            ctypes.c_int(m), ctypes.c_int(k), ctypes.c_int(n), ctypes.c_int(batch_size)
        )
        cp.cuda.Stream.null.synchronize()

        result = cp.asnumpy(c_gpu) if isinstance(a, np.ndarray) else c_gpu
        return result.reshape((*a.shape[:-2], m, n))

    def vector_matmul(self, v, a):
        """Compute vector-matrix multiplication (v*A).

        Args:
            v: Input vector (n,)
            a: Input matrix (n x n)

        Returns:
            Result vector (n,)
        """
        v_gpu = cp.asarray(v, dtype=cp.float64)
        # v5.1 FIX: must be Fortran-order — the Fortran kernel assumes
        # column-major A.  With the old cp.asarray (C-order kept) Fortran saw
        # A^T and this function returned A.v instead of the documented v.A.
        a_gpu = cp.asfortranarray(cp.asarray(a, dtype=cp.float64))

        if v_gpu.shape[0] != a_gpu.shape[0]:
            raise ValueError("Dimensions must match")

        n = v_gpu.shape[0]
        c_gpu = cp.empty(n, dtype=cp.float64)

        self.lib.py_vector_matrix_multiply(
            ctypes.c_void_p(v_gpu.data.ptr),
            ctypes.c_void_p(a_gpu.data.ptr),
            ctypes.c_void_p(c_gpu.data.ptr),
            n
        )

        return cp.asnumpy(c_gpu) if isinstance(v, np.ndarray) else c_gpu

    def matmul_vector(self, a, v):
        """Compute matrix-vector multiplication (A*v).

        Args:
            a: Input matrix (n x n)
            v: Input vector (n,)

        Returns:
            Result vector (n,)
        """
        # v5.1 FIX: Fortran-order required (see vector_matmul) — the old
        # C-order pass-through made this function return v.A instead of A.v.
        a_gpu = cp.asfortranarray(cp.asarray(a, dtype=cp.float64))
        v_gpu = cp.asarray(v, dtype=cp.float64)

        if a_gpu.shape[1] != v_gpu.shape[0]:
            raise ValueError("Dimensions must match")

        n = v_gpu.shape[0]
        c_gpu = cp.empty(n, dtype=cp.float64)

        self.lib.py_matrix_vector_multiply(
            ctypes.c_void_p(a_gpu.data.ptr),
            ctypes.c_void_p(v_gpu.data.ptr),
            ctypes.c_void_p(c_gpu.data.ptr),
            n
        )

        return cp.asnumpy(c_gpu) if isinstance(a, np.ndarray) else c_gpu

    def strided_batch_matmul(self, m, k, n, batch_size, a, b):
        """Compute batched C[i] = A[i] @ B[i] via the strided-batch kernel.

        v5.1 FIX: the old wrapper passed raw pointers (so the caller had to
        supply contiguous column-major slabs — which no caller did) and then
        reinterpreted the column-major Fortran output as row-major
        (batch, m, n), scrambling the result.  It now accepts standard
        (batch, m, k) / (batch, k, n) arrays in any memory order and returns
        (batch, m, n) matching cp.matmul(a, b) and the batched_matmul
        convention.

        Args:
            m, k, n:     per-batch GEMM dimensions
            batch_size:  number of matrices in the batch
            a:           (batch_size, m, k) FP64 NumPy or CuPy array
            b:           (batch_size, k, n) FP64 NumPy or CuPy array

        Returns:
            (batch_size, m, n) result; NumPy if `a` was NumPy, else CuPy.
        """
        m = int(m)
        k = int(k)
        n = int(n)
        batch_size = int(batch_size)

        a_gpu = cp.asarray(a, dtype=cp.float64)
        b_gpu = cp.asarray(b, dtype=cp.float64)
        if a_gpu.shape != (batch_size, m, k):
            raise ValueError(
                f"a must be (batch,m,k)=({batch_size},{m},{k}), got {a_gpu.shape}")
        if b_gpu.shape != (batch_size, k, n):
            raise ValueError(
                f"b must be (batch,k,n)=({batch_size},{k},{n}), got {b_gpu.shape}")

        # v5.2: hand the kernel the arrays' real element strides and let it read
        # through them. No host-side relayout in ANY memory order -- the v5.1
        # wrapper's three FP64 relayouts were 35-47% of the call, and merely
        # flipping the contract to C-order would just have moved that cost onto
        # the F-order arrays this benchmark actually passes.
        a_f, b_f = a_gpu, b_gpu
        c_f = cp.empty((batch_size, m, n), dtype=cp.float64)

        def _strides(arr):
            """(batch, row, col) strides in elements, not bytes."""
            it = arr.dtype.itemsize
            sb, sr, sc = arr.strides
            return ctypes.c_int64(sb // it), ctypes.c_int64(sr // it), ctypes.c_int64(sc // it)

        sab, sar, sac = _strides(a_f)
        sbb, sbr, sbc = _strides(b_f)
        scb, scr, scc = _strides(c_f)

        self.lib.py_strided_batch_multiply(
            ctypes.c_void_p(a_f.data.ptr),
            ctypes.c_void_p(b_f.data.ptr),
            ctypes.c_void_p(c_f.data.ptr),
            ctypes.c_int(m),
            ctypes.c_int(k),
            ctypes.c_int(n),
            ctypes.c_int(batch_size),
            sab, sar, sac,
            sbb, sbr, sbc,
            scb, scr, scc,
        )
        cp.cuda.Stream.null.synchronize()

        # Already (batch, m, n) C-order — no output relayout needed.
        return cp.asnumpy(c_f) if isinstance(a, np.ndarray) else c_f

    # fortran column major, 1-base
    def tensor_4d_matmul(self, a, b):
        """
        Compute 4D tensor multiplication using cuBLAS.

        Handles both input formats:
        - Format 1: (batch1, batch2, m, n) - PyTorch/TF style
        - Format 2: (n, n, batch, 1) - Fortran style
        """
        import numpy as np
        import cupy as cp

        # Convert to CuPy if needed
        a_gpu = cp.asarray(a) if isinstance(a, np.ndarray) else a
        b_gpu = cp.asarray(b) if isinstance(b, np.ndarray) else b

        # Check if input is already in Fortran format (n,n,batch,1)
        if a_gpu.shape[-1] == 1:  # Already in Fortran format
            n = a_gpu.shape[0]
            batch_size = a_gpu.shape[2]
            c_gpu = cp.empty_like(a_gpu)
            input_was_fortran = True
        else:
            # (batch1, batch2, m, n) C-order: the leading axes are plain batch axes, so this is exactly
            # batched_matmul (same TF32 kernel + range guard) read in place. The old path transposed both
            # inputs and the output (3 full-array copies + a sync per call) -- v5.3 P13.
            return self.batched_matmul(a, b)

        # Call Fortran
        self.lib.py_tensor_4d_matmul(
            ctypes.c_void_p(a_gpu.data.ptr),
            ctypes.c_void_p(b_gpu.data.ptr),
            ctypes.c_void_p(c_gpu.data.ptr),
            ctypes.c_int(batch_size),
            ctypes.c_int(n)
        )

        # Convert back if needed
        if not input_was_fortran:
            result = c_gpu.reshape(m, n, batch1, batch2).transpose(2,3,0,1)
        else:
            result = c_gpu

        return cp.asnumpy(result) if isinstance(a, np.ndarray) else result

    def tensor_5d_matmul(self, a, b):
        """
        Compute 5D tensor multiplication using the Fortran tensor_5d_matmul_py_b.
        """
        # (batch, chan, depth, h, w) @ (batch, chan, depth, w, new_w): leading axes are batch axes, C-order,
        # so batched_matmul reads them in place (v5.3 P13; the old path made 3 transposed copies + a sync).
        if a.ndim != 5 or b.ndim != 5:
            raise ValueError("Input tensors must be 5D")
        if a.shape[:3] != b.shape[:3] or a.shape[4] != b.shape[3]:
            raise ValueError("Incompatible shapes for tensor multiplication")
        return self.batched_matmul(a, b)

    # python wrapper is running py_matmul, not tensor_5d_matmul; the answers are correct to e-5
    def parallel_tensor_5d_matmul(self, a, b, max_workers=4):
        """
        Parallel implementation of tensor_5d_matmul using task parallelism.

        Args:
            a: 5D tensor (batch, channels, depth, height, width)
            b: 5D tensor (batch, channels, depth, width, new_width)
            max_workers: Maximum number of concurrent workers

        Returns:
            5D tensor result of matrix multiplication
        """
        # Convert inputs to cupy arrays if needed
        a_gpu = cp.asarray(a) if isinstance(a, np.ndarray) else a
        b_gpu = cp.asarray(b) if isinstance(b, np.ndarray) else b

        # Get dimensions
        batch_size, channels, depth, height, width = a_gpu.shape
        new_width = b_gpu.shape[4]

        # Create output tensor
        c_gpu = cp.zeros((batch_size, channels, depth, height, new_width), dtype=a_gpu.dtype)

        # Create a list of all slice coordinates
        slice_coords = []
        for batch_idx in range(batch_size):
            for chan_idx in range(channels):
                for depth_idx in range(depth):
                    slice_coords.append((batch_idx, chan_idx, depth_idx))

        # Function to process a single slice
        def process_slice(coords):
            batch_idx, chan_idx, depth_idx = coords

            # Extract slices
            a_slice = a_gpu[batch_idx, chan_idx, depth_idx]
            b_slice = b_gpu[batch_idx, chan_idx, depth_idx]

            # Call the high-performance tensor_matrix_multiply
            c_slice = self.matmul(a_slice, b_slice)

            # Store result directly in output tensor
            c_gpu[batch_idx, chan_idx, depth_idx] = c_slice

            return f"Processed slice {coords}"

        # Use thread pool to process slices in parallel
        import time
        start_time = time.time()

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all slice processing tasks
            futures = [executor.submit(process_slice, coords) for coords in slice_coords]

            # Wait for all tasks to complete
            concurrent.futures.wait(futures)

        end_time = time.time()
        elapsed = end_time - start_time

        # Calculate GFLOPS
        total_flops = 2.0 * batch_size * channels * depth * height * width * new_width
        gflops = total_flops / (elapsed * 1e9)
        print(f"Parallel tensor_5d_matmul completed in {elapsed:.4f}s ({gflops:.2f} GFLOPS)")

        return cp.asnumpy(c_gpu) if isinstance(a, np.ndarray) else c_gpu

    def compare_implementations(self, a, b, debug=True):
        """
        Compare original and optimized implementations with debug output.
        """
        import time

        try:
            if debug:
                print("\nStarting comparison test...")
                print(f"Input shapes: A={a.shape}, B={b.shape}")
                print("Memory before operations:", cp.cuda.runtime.memGetInfo())

            # Run original implementation
            if debug:
                print("\nRunning original implementation...")
            start = time.perf_counter()
            result_orig = self.tensor_5d_matmul(a, b)
            time_orig = time.perf_counter() - start

            if debug:
                print("Original implementation complete")
                print("Memory after original:", cp.cuda.runtime.memGetInfo())

            # Run optimized implementation
            if debug:
                print("\nRunning optimized implementation...")
            start = time.perf_counter()
            result_opt = self.tensor_5d_matmul_optimized(a, b)
            time_opt = time.perf_counter() - start

            if debug:
                print("Optimized implementation complete")
                print("Memory after optimized:", cp.cuda.runtime.memGetInfo())

            # Calculate metrics
            batch, channels, depth, height, width = a.shape
            flops = 2.0 * batch * channels * depth * height * width * width
            gflops_orig = flops / (time_orig * 1e9)
            gflops_opt = flops / (time_opt * 1e9)

            # Compare results
            if isinstance(a, np.ndarray):
                max_diff = np.max(np.abs(result_orig - result_opt))
            else:
                max_diff = cp.max(cp.abs(result_orig - result_opt)).get()

            results = {
                'original_time': time_orig,
                'optimized_time': time_opt,
                'speedup': time_orig / time_opt,
                'original_gflops': gflops_orig,
                'optimized_gflops': gflops_opt,
                'max_difference': max_diff,
                'shapes': {
                    'input': a.shape,
                    'weights': b.shape,
                    'output': result_opt.shape
                }
            }

            if debug:
                print("\nResults:")
                for k, v in results.items():
                    print(f"{k}: {v}")

            return results

        except Exception as e:
            print(f"Error in comparison: {str(e)}")
            print("GPU Memory Info:")
            print(cp.cuda.runtime.memGetInfo())
            raise



    def _ensure_fortran_layout(self, arr):
        """Ensure array is in Fortran-order memory layout."""
        if not isinstance(arr, (np.ndarray, cp.ndarray)):
            raise TypeError("Input must be numpy or cupy array")
        if not arr.flags.f_contiguous:
            return cp.asfortranarray(arr)
        return arr


    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass  # Cleanup handled by CUDA Fortran

    def __del__(self):
        pass # cleanup handled by fortran

# added optimised vector matrix operations, removed image convolution (to separate wrapper and kernel)
