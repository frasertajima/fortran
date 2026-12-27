"""bench_suite.py -- benchmark harness for tensor_core v5.3 (CUDA Fortran engine vs Rust/cuda-oxide engine).

Design
  * Every (engine, operation) pair runs in its OWN subprocess (`python bench_suite.py worker <engine> <op> <out.jsonl>`).
    A CUDA crash, an out-of-memory, or a leaked workspace pool in one operation can no longer take the notebook kernel down
    or skew the next operation; partial results survive because each row is flushed to the JSONL file as soon as it exists.
  * The notebooks never import cupy or the engines themselves: they call `run()` (spawns workers, caches results under
    results/<tag>/), `load()` (-> pandas DataFrame) and the plotting helpers at the bottom of this file.
  * Each row: engine, op, variant, shape label, ms (min of several timed runs), gflops (nominal FLOPs / ms), rel_err
    (max|x - ref| / max|ref| against the FP64 reference result), plus op-specific extras.

Variants are colour-coded by ENTITY (variant name) and engines by line style (Fortran = solid circles, Rust = dashed squares),
so a colour never changes meaning between charts or between the two notebooks.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
PY = sys.executable


# --------------------------------------------------------------------------------------------- worker side
def _bootstrap():
    os.environ.setdefault("NV_ACC_MEM_MANAGE", "0")  # nvfortran's pool would keep freed workspaces resident across shapes
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    from cublas_preload import preload_system_cublas  # system cuBLAS must load before CuPy's older bundled copy

    preload_system_cublas()


def make_engine(name):
    if name == "fortran":
        from tensor_matrix_ops import TensorMatrixOps

        return TensorMatrixOps()
    if name == "rust":
        from rust_matrix_ops import RustMatrixOps

        return RustMatrixOps()
    raise ValueError(name)


def _sync():
    import cupy as cp

    cp.cuda.runtime.deviceSynchronize()


def _free():
    import gc

    import cupy as cp

    _sync()
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def time_ms(fn, flops):
    """min wall time (ms) of fn() with device syncs, and its last result. Small shapes are dispatch-bound -> more samples."""
    reps, warm = (25, 3) if flops <= 50e6 else ((5, 2) if flops <= 2e11 else (3, 1))
    for _ in range(warm):
        res = fn()
        _sync()
    best = float("inf")
    for _ in range(reps):
        _sync()
        t0 = time.perf_counter()
        res = fn()
        _sync()
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return best, res


def rel_err(x, ref):
    import cupy as cp

    x = cp.asarray(x)
    mag = float(cp.max(cp.abs(ref)))
    d = float(cp.max(cp.abs(x.reshape(ref.shape) - ref)))
    return d / mag if mag > 0 else float("nan")


# ---- operation specs (built lazily: they need cupy)
def _mat(rng, shape, order="F", k=None):
    import cupy as cp

    a = rng.standard_normal(shape, dtype=cp.float64) / ((k or shape[-1]) ** 0.5 * 1.1)
    return cp.asfortranarray(a) if order == "F" else cp.ascontiguousarray(a)


def _spec_matrix_power():
    import cupy as cp

    power = 4
    shapes = [(f"{n}", n) for n in (16, 64, 128, 256, 512, 1024, 2048, 4096)]
    return dict(
        title="Matrix power (A^4)", xlabel="n",
        shapes=shapes,
        make=lambda n: (_mat(cp.random.default_rng(0), (n, n)),),
        flops=lambda n: 2.0 * n ** 3 * 2,
        variants={"tf32": lambda o, a: o.matrix_power(a, power),
                  "tc_split": lambda o, a: o.matrix_power(a, power, mode="tc_split")},
        ref=lambda a: cp.linalg.matrix_power(a, power))


def _spec_matmul():
    import cupy as cp

    shapes = [(f"{n}", n) for n in (128, 256, 512, 1024, 2048, 4096)]
    return dict(
        title="Matrix multiply, precision tiers", xlabel="n (n x n x n)",
        shapes=shapes,
        make=lambda n: (_mat(cp.random.default_rng(1), (n, n)), _mat(cp.random.default_rng(2), (n, n))),
        flops=lambda n: 2.0 * n ** 3,
        variants={"tf32": lambda o, a, b: o.matmul(a, b),
                  "improved32": lambda o, a, b: o.improved_matmul32(a, b),
                  "improved64": lambda o, a, b: o.improved_matmul64(a, b),
                  "tc_split": lambda o, a, b: o.matmul_tc_split(a, b)},
        ref=lambda a, b: cp.matmul(a, b))


def _spec_batched_matmul():
    import cupy as cp

    shapes = [(f"8x{n}^3", (8, n)) for n in (16, 64, 128, 256, 512, 1024, 2048)]
    return dict(
        title="Batched matrix multiply (batch 8)", xlabel="batch x n^3",
        shapes=shapes,
        make=lambda p: (_mat(cp.random.default_rng(0), (p[0], p[1], p[1]), "C"), _mat(cp.random.default_rng(1), (p[0], p[1], p[1]), "C")),
        flops=lambda p: 2.0 * p[0] * p[1] ** 3,
        variants={"tf32": lambda o, a, b: o.batched_matmul(a, b),
                  "tc_split": lambda o, a, b: o.batched_matmul_tc_split(a, b),
                  "fp64": lambda o, a, b: o.batched_matmul_fp64(a, b)},
        ref=lambda a, b: cp.matmul(a, b))


def _spec_batched_bias_relu():
    import cupy as cp

    shapes = [(f"8x{n}^3", (8, n, n, n)) for n in (16, 64, 256, 1024)] + [
        ("fc1 512x2048x128", (1, 512, 2048, 128)), ("fc2 256x512x128", (1, 256, 512, 128)), ("fc3 10x256x128", (1, 10, 256, 128))]

    def make(p):
        b, m, k, n = p
        rng = cp.random.default_rng(0)
        return (_mat(rng, (b, m, k), "C", k), _mat(rng, (b, k, n), "C", k), rng.standard_normal(m, dtype=cp.float64))

    return dict(
        title="Batched matmul + bias + ReLU (fused epilogue)", xlabel="shape",
        shapes=shapes, make=make,
        flops=lambda p: 2.0 * p[0] * p[1] * p[2] * p[3],
        variants={"fused": lambda o, a, b, bias: o.batched_matmul_bias_relu(a, b, bias),
                  "unfused": lambda o, a, b, bias: cp.maximum(o.batched_matmul(a, b) + bias[:, None], 0.0)},
        ref=lambda a, b, bias: cp.maximum(cp.matmul(a, b) + bias[:, None], 0.0))


def _spec_vector_matrix():
    import cupy as cp

    shapes = [(f"{n}", n) for n in (16, 64, 256, 1024, 2048, 4096)]
    return dict(
        title="Vector-matrix  v^T A", xlabel="n", shapes=shapes,
        make=lambda n: (_mat(cp.random.default_rng(0), (n,), "C", n), _mat(cp.random.default_rng(1), (n, n))),
        flops=lambda n: 2.0 * n * n,
        variants={"engine": lambda o, v, a: o.vector_matmul(v, a)},
        ref=lambda v, a: cp.matmul(v, a))


def _spec_matrix_vector():
    import cupy as cp

    shapes = [(f"{n}", n) for n in (16, 64, 256, 1024, 2048, 4096)]
    return dict(
        title="Matrix-vector  A v", xlabel="n", shapes=shapes,
        make=lambda n: (_mat(cp.random.default_rng(1), (n, n)), _mat(cp.random.default_rng(0), (n,), "C", n)),
        flops=lambda n: 2.0 * n * n,
        variants={"engine": lambda o, a, v: o.matmul_vector(a, v)},
        ref=lambda a, v: cp.matmul(a, v))


def _spec_batched_vector():
    import cupy as cp

    shapes = [(f"{n}, batch {b}", (n, b)) for n, b in ((16, 10), (64, 10), (256, 4), (1024, 4), (2048, 2))]

    def ref(v, a):
        return cp.stack([cp.matmul(a, v[:, i]) for i in range(v.shape[1])])

    return dict(
        title="Batched vectors  A v_i", xlabel="n, batch", shapes=shapes,
        make=lambda p: (_mat(cp.random.default_rng(0), (p[0], p[1]), "F", p[0]), _mat(cp.random.default_rng(1), (p[0], p[0]))),
        flops=lambda p: 2.0 * p[0] * p[0] * p[1],
        variants={"engine": lambda o, v, a: o.batched_vector_matmul(v, a)}, ref=ref)


def _spec_strided_batch():
    import cupy as cp

    shapes = [(f"8x{n}^3", (8, n)) for n in (16, 64, 256, 512, 1024, 2048)]
    return dict(
        title="Strided batch matmul", xlabel="batch x n^3", shapes=shapes,
        make=lambda p: (_mat(cp.random.default_rng(0), (p[0], p[1], p[1]), "C"), _mat(cp.random.default_rng(1), (p[0], p[1], p[1]), "C")),
        flops=lambda p: 2.0 * p[0] * p[1] ** 3,
        variants={"engine": lambda o, a, b: o.strided_batch_matmul(a.shape[1], a.shape[2], b.shape[2], a.shape[0], a, b)},
        ref=lambda a, b: cp.matmul(a, b))


def _spec_tensor4d():
    import cupy as cp

    shapes = [(f"{b}x{b}x{n}^2", (b, n)) for b, n in ((2, 16), (4, 32), (8, 64), (8, 128), (8, 256), (8, 512))]
    return dict(
        title="4-D tensor matmul", xlabel="b1 x b2 x n^2", shapes=shapes,
        make=lambda p: (_mat(cp.random.default_rng(0), (p[0], p[0], p[1], p[1]), "C"), _mat(cp.random.default_rng(1), (p[0], p[0], p[1], p[1]), "C")),
        flops=lambda p: 2.0 * p[0] * p[0] * p[1] ** 3,
        variants={"engine": lambda o, a, b: o.tensor_4d_matmul(a, b)}, ref=lambda a, b: cp.matmul(a, b))


def _spec_tensor5d():
    import cupy as cp

    shapes = [(f"4x4x4x{n}^2", (4, n)) for n in (16, 32, 128, 256, 512)]
    return dict(
        title="5-D tensor matmul", xlabel="4x4x4 x n^2", shapes=shapes,
        make=lambda p: (_mat(cp.random.default_rng(0), (p[0],) * 3 + (p[1], p[1]), "C"), _mat(cp.random.default_rng(1), (p[0],) * 3 + (p[1], p[1]), "C")),
        flops=lambda p: 2.0 * p[0] ** 3 * p[1] ** 3,
        variants={"engine": lambda o, a, b: o.tensor_5d_matmul(a, b)}, ref=lambda a, b: cp.matmul(a, b))


# ---- v5.3: CRT (Ozaki-II) tier
def _spec_crt_dial():
    """Accuracy dial: relative error vs number of moduli, on a Gaussian product and on a cancelling product (|C| << |A||B|)."""
    import cupy as cp

    n = 512
    shapes = [(f"N={m}", m) for m in range(2, 17)]

    def make(_):
        rng = cp.random.default_rng(3)
        X = rng.standard_normal((n, n), dtype=cp.float64)
        Y = rng.standard_normal((n, n), dtype=cp.float64)
        D = 1e-8 * rng.standard_normal((n, n), dtype=cp.float64)
        A = cp.ascontiguousarray(cp.concatenate([X, X], axis=1))
        B = cp.ascontiguousarray(cp.concatenate([Y, -Y + D], axis=0))
        return X, Y, A, B, D

    return dict(title="CRT accuracy dial (n=512)", xlabel="number of moduli N", shapes=shapes, make=make, custom="crt_dial", n=n)


def _spec_crt_perf():
    import cupy as cp

    shapes = [(f"{n}", n) for n in (256, 512, 1024, 2048, 4096)]
    var = {"tf32": lambda o, a, b: o.matmul(a, b),
           "tc_split": lambda o, a, b: o.matmul_tc_split(a, b)}
    for m in (7, 10, 14):
        var[f"crt{m}"] = (lambda mm: lambda o, a, b: o.matmul_crt(a, b, mm))(m)
    return dict(
        title="CRT tier vs tc_split vs FP64", xlabel="n (n x n x n)", shapes=shapes,
        make=lambda n: (_mat(cp.random.default_rng(1), (n, n)), _mat(cp.random.default_rng(2), (n, n))),
        flops=lambda n: 2.0 * n ** 3, variants=var, ref=lambda a, b: cp.matmul(a, b), rust_extra="crt_cublas")


def _spec_crt_batched():
    import cupy as cp

    shapes = [(f"{b}x{n}^3", (b, n)) for b, n in ((64, 32), (64, 64), (16, 128), (16, 256), (8, 512), (8, 1024))]
    return dict(
        title="Batched CRT vs batched tc_split / FP64", xlabel="batch x n^3", shapes=shapes,
        make=lambda p: (_mat(cp.random.default_rng(0), (p[0], p[1], p[1]), "C"), _mat(cp.random.default_rng(1), (p[0], p[1], p[1]), "C")),
        flops=lambda p: 2.0 * p[0] * p[1] ** 3,
        variants={"tc_split": lambda o, a, b: o.batched_matmul_tc_split(a, b),
                  "crt10": lambda o, a, b: o.batched_matmul_crt(a, b, 10),
                  "crt14": lambda o, a, b: o.batched_matmul_crt(a, b, 14),
                  "fp64": lambda o, a, b: o.batched_matmul_fp64(a, b)},
        ref=lambda a, b: cp.matmul(a, b))


OPS = {
    "matrix_power": _spec_matrix_power, "matmul": _spec_matmul, "batched_matmul": _spec_batched_matmul,
    "batched_bias_relu": _spec_batched_bias_relu, "vector_matrix": _spec_vector_matrix, "matrix_vector": _spec_matrix_vector,
    "batched_vector": _spec_batched_vector, "strided_batch": _spec_strided_batch, "tensor_4d": _spec_tensor4d, "tensor_5d": _spec_tensor5d,
    "crt_dial": _spec_crt_dial, "crt_perf": _spec_crt_perf, "crt_batched": _spec_crt_batched, "crt_robust": None,
}
CORE_OPS = ["matrix_power", "matmul", "batched_matmul", "batched_bias_relu", "vector_matrix", "matrix_vector", "batched_vector",
            "strided_batch", "tensor_4d", "tensor_5d"]
CRT_OPS = ["crt_dial", "crt_perf", "crt_batched", "crt_robust"]


def _emit(fh, row):
    fh.write(json.dumps(row) + "\n")
    fh.flush()


def _worker_standard(engine, op, spec, fh):
    import cupy as cp

    ops = make_engine(engine)
    base = dict(engine=engine, op=op)
    variants = dict(spec["variants"])
    if spec.get("rust_extra") == "crt_cublas" and engine == "rust":
        for m in (10,):
            variants[f"crt{m}_cublas"] = (lambda mm: lambda o, a, b: (o.crt_use_own_gemm(False), o.matmul_crt(a, b, mm), o.crt_use_own_gemm(True))[1])(m)
    for label, params in spec["shapes"]:
        row0 = dict(base, shape=label)
        try:
            inputs = spec["make"](params)
            flops = spec["flops"](params)
            ms_ref, ref = time_ms(lambda: spec["ref"](*inputs), flops)
            _emit(fh, dict(row0, variant="cupy_fp64", ms=ms_ref, gflops=flops / (ms_ref * 1e6), rel_err=0.0))
            for name, fn in variants.items():
                try:
                    ms, res = time_ms(lambda: fn(ops, *inputs), flops)
                    _emit(fh, dict(row0, variant=name, ms=ms, gflops=flops / (ms * 1e6), rel_err=rel_err(res, ref)))
                except Exception as e:  # one failing variant/shape must not stop the sweep
                    _emit(fh, dict(row0, variant=name, error=f"{type(e).__name__}: {str(e)[:160]}"))
                _free()
            del inputs, ref
        except Exception as e:
            _emit(fh, dict(row0, variant="*", error=f"{type(e).__name__}: {str(e)[:160]}"))
        _free()


def _worker_crt_dial(engine, op, spec, fh):
    import cupy as cp

    ops = make_engine(engine)
    X, Y, A, B, D = spec["make"](None)
    cases = {"gaussian": (X, Y, X @ Y), "cancelling": (A, B, X @ D)}
    for case, (a, b, ref) in cases.items():
        for label, m in spec["shapes"]:
            res = ops.matmul_crt(a, b, m)
            _emit(fh, dict(engine=engine, op=op, shape=label, variant="crt", case=case, nmod=m, rel_err=rel_err(res, ref)))
        for name, fn in (("tf32", lambda o, a, b: o.matmul(a, b)), ("improved32", lambda o, a, b: o.improved_matmul32(a, b)),
                         ("tc_split", lambda o, a, b: o.matmul_tc_split(a, b)), ("improved64", lambda o, a, b: o.improved_matmul64(a, b))):
            res = fn(ops, cp.asfortranarray(a), cp.asfortranarray(b))
            _emit(fh, dict(engine=engine, op=op, shape="ref", variant=name, case=case, nmod=None, rel_err=rel_err(res, ref)))
        res = cp.matmul(a, b)
        _emit(fh, dict(engine=engine, op=op, shape="ref", variant="cupy_fp64", case=case, nmod=None, rel_err=rel_err(res, ref)))
        _free()


def _worker_crt_robust(engine, op, fh):
    """Edge cases the tier has to survive. ok = result matches the FP64 reference to within `tol` (relative to max|C|)."""
    import cupy as cp
    import numpy as np

    ops = make_engine(engine)
    rng = cp.random.default_rng(5)

    def row(case, ok, err, note=""):
        _emit(fh, dict(engine=engine, op=op, shape=case, variant=case, ok=bool(ok), rel_err=float(err), note=note))

    for (m, k, n) in ((1, 8, 1), (5, 7, 3), (36, 36, 36), (40, 4, 40), (100, 37, 53), (257, 130, 5), (1000, 1000, 1000)):
        A = rng.standard_normal((m, k), dtype=cp.float64)
        B = rng.standard_normal((k, n), dtype=cp.float64)
        e = rel_err(ops.matmul_crt(A, B, 10), A @ B)
        row(f"shape {m}x{k}x{n}", e < 1e-9, e)
    A = rng.standard_normal((70, 90), dtype=cp.float64)
    B = rng.standard_normal((90, 40), dtype=cp.float64)
    A[3, :] = float("nan")
    B[:, 5] = float("inf")
    C = cp.asnumpy(ops.matmul_crt(A, B, 10))
    good = np.delete(np.delete(C, 3, 0), 5, 1)
    row("NaN row / Inf column", np.isnan(C[3]).all() and np.isnan(C[:, 5]).all() and np.isfinite(good).all(), 0.0,
        "poisoned row/column -> NaN, everything else finite")
    for s_a, s_b in ((1e200, 1e-200), (1e-150, 1e150), (1e300, 1e-300)):
        A = rng.standard_normal((50, 50), dtype=cp.float64) * s_a
        B = rng.standard_normal((50, 50), dtype=cp.float64) * s_b
        e = rel_err(ops.matmul_crt(A, B, 10), A @ B)
        row(f"scales {s_a:g} x {s_b:g}", e < 1e-9, e, "per-row/column power-of-two scaling: no range limit")
    A = rng.standard_normal((64, 64), dtype=cp.float64)
    A[:, 10] = 0
    A[20, :] = 0
    B = rng.standard_normal((64, 64), dtype=cp.float64)
    e = rel_err(ops.matmul_crt(A, B, 10), A @ B)
    row("zero row and column", e < 1e-9, e)
    A = rng.standard_normal((300, 300), dtype=cp.float64)
    B = rng.standard_normal((300, 300), dtype=cp.float64)
    e = rel_err(ops.matmul_crt(A, B, 10, budget=40_000) if engine == "rust" else ops.matmul_crt(A, B, 10), A @ B)
    row("workspace-budget chunking" if engine == "rust" else "large (chunking path)", e < 1e-9, e)
    A = rng.standard_normal((3, 2, 20, 16), dtype=cp.float64)
    B = rng.standard_normal((3, 2, 16, 12), dtype=cp.float64)
    e = rel_err(ops.batched_matmul_crt(A, B, 10), cp.matmul(A, B))
    row("batched, 2 leading dims", e < 1e-9, e)
    for nmod in (15, 16):
        A = rng.standard_normal((200, 200), dtype=cp.float64)
        B = rng.standard_normal((200, 200), dtype=cp.float64)
        e = rel_err(ops.matmul_crt(A, B, nmod), A @ B)
        row(f"N={nmod} (maximum moduli)", e < 1e-13, e)


def worker(engine, op, out):
    _bootstrap()
    with open(out, "w") as fh:
        if op == "crt_robust":
            _worker_crt_robust(engine, op, fh)
        else:
            spec = OPS[op]()
            if spec.get("custom") == "crt_dial":
                _worker_crt_dial(engine, op, spec, fh)
            else:
                _worker_standard(engine, op, spec, fh)


# --------------------------------------------------------------------------------------------- notebook side
def run(tag, engines=("fortran", "rust"), ops=None, force=False, timeout=1800, verbose=True):
    """Run every (engine, op) in its own subprocess; reuse results/<tag>/<engine>__<op>.jsonl unless force or it holds a failed row. Returns a status dict."""
    ops = ops or CORE_OPS
    outdir = os.path.join(RESULTS, tag)
    os.makedirs(outdir, exist_ok=True)
    meta = os.path.join(outdir, "meta.json")
    if not os.path.exists(meta) or force:
        json.dump(machine_info(), open(meta, "w"), indent=1)
    status = {}
    for op in ops:
        for engine in engines:
            out = os.path.join(outdir, f"{engine}__{op}.jsonl")
            key = (engine, op)
            if os.path.exists(out) and not force and os.path.getsize(out) > 0 and '"error": ' not in open(out).read():  # a crash or an out-of-memory row is measured again
                status[key] = "cached"
                continue
            t0 = time.time()
            try:
                p = subprocess.run([PY, os.path.join(HERE, "bench_suite.py"), "worker", engine, op, out], cwd=HERE,
                                   capture_output=True, text=True, timeout=timeout)
                code = p.returncode
                tail = (p.stderr or "")[-400:]
            except subprocess.TimeoutExpired:
                code, tail = -9, "timeout"
            rows = sum(1 for _ in open(out)) if os.path.exists(out) else 0
            status[key] = "ok" if code == 0 else f"CRASHED (exit {code}) after {rows} rows"
            if code != 0:
                with open(out, "a") as fh:
                    _emit(fh, dict(engine=engine, op=op, variant="*", shape="*", error=f"CRASHED exit {code}: {tail.strip()[-160:]}"))
            if verbose:
                print(f"{op:18s} {engine:8s} {status[key]:34s} {time.time() - t0:6.1f} s")
    return status


def machine_info():
    import platform

    info = dict(date=time.strftime("%Y-%m-%d %H:%M"), python=platform.python_version(), host=platform.node())
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm", "--format=csv,noheader"],
                           capture_output=True, text=True).stdout.strip()
        info["gpu"] = q
    except Exception:
        pass
    return info


def load(tag, ops=None):
    import pandas as pd

    rows = []
    d = os.path.join(RESULTS, tag)
    for f in sorted(os.listdir(d)):
        if f.endswith(".jsonl"):
            for line in open(os.path.join(d, f)):
                if line.strip():
                    rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    if ops is not None and len(df):
        df = df[df.op.isin(ops)]
    return df


# --------------------------------------------------------------------------------------------- plotting
# Categorical slots of the reference palette, assigned by ENTITY (fixed order, never cycled); the FP64 reference is neutral ink.
COLORS = {
    "tf32": "#257de0", "tc_split": "#f47230", "improved32": "#00b894", "improved64": "#f2a600", "fp64": "#666666",
    "cupy_fp64": "#666666", "fused": "#257de0", "unfused": "#f47230", "engine": "#257de0",
    "crt": "#6a4ce2", "crt7": "#6a4ce2", "crt10": "#008a17", "crt14": "#ec4647", "crt10_cublas": "#ee7fac",
}
ENGINE_STYLE = {"fortran": dict(ls="-", marker="o", label="CUDA Fortran"), "rust": dict(ls="--", marker="s", label="Rust (cuda-oxide)")}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "lines.linewidth": 2.0, "lines.markersize": 6, "figure.dpi": 110, "legend.frameon": False,
        "axes.titlesize": 12, "axes.titleweight": "bold",
    })


VLABEL = {"cupy_fp64": "FP64 (CuPy / cuBLAS)"}


def _legend(ax, variants, engines, loc="best"):
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color=COLORS.get(v, INK2), lw=2.5, label=VLABEL.get(v, v)) for v in variants]
    if len(engines) > 1:
        h += [Line2D([], [], color=INK2, lw=1.8, ls=ENGINE_STYLE[e]["ls"], marker=ENGINE_STYLE[e]["marker"], label=ENGINE_STYLE[e]["label"]) for e in engines]
    ax.legend(handles=h, loc=loc, fontsize=8, ncol=1)


XLABEL = {"matmul": "matrix size n  (n x n x n)", "matrix_power": "matrix size n", "batched_matmul": "batch x n x n x n", "tensor_4d": "tensor shape", "tensor_5d": "tensor shape"}


def plot_op(df, op, title=None, metrics=("gflops", "rel_err")):
    """GFLOPS (left) and relative error (right) per shape; colour = variant, line style = engine."""
    import matplotlib.pyplot as plt

    _style()
    d = df[df.op == op]
    if "error" in d:
        d = d[d["error"].isna()]
    if d.empty:
        print(f"{op}: no data")
        return
    shapes = list(dict.fromkeys(d["shape"]))
    pos = {s: i for i, s in enumerate(shapes)}
    engines = [e for e in ("fortran", "rust") if e in set(d.engine)]
    variants = list(dict.fromkeys(d.variant))
    fig, axes = plt.subplots(1, len(metrics), figsize=(6.4 * len(metrics), 4.3))
    axes = [axes] if len(metrics) == 1 else list(axes)
    for ax, metric in zip(axes, metrics):
        for v in variants:
            if metric == "rel_err" and v == "cupy_fp64":
                continue
            for e in engines:
                s = d[(d.variant == v) & (d.engine == e)].sort_values("shape", key=lambda c: c.map(pos))
                if s.empty or s[metric].isna().all():
                    continue
                st = ENGINE_STYLE[e]
                ax.plot([pos[x] for x in s["shape"]], s[metric].clip(lower=1e-17) if metric == "rel_err" else s[metric], color=COLORS.get(v, INK2), ls=st["ls"], marker=st["marker"], mfc="white" if e == "rust" else COLORS.get(v, INK2), mew=1.6)
        ax.set_xticks(range(len(shapes)))
        ax.set_xticklabels(shapes, rotation=40, ha="right", fontsize=8)
        ax.set_yscale("log")
        ax.set_xlabel(XLABEL.get(op, "problem shape"))
        ax.set_ylabel("GFLOPS (nominal FLOPs / wall time)" if metric == "gflops" else "relative error  max|x - ref| / max|ref|")
        ax.set_title((title or op) + ("  -  throughput" if metric == "gflops" else "  -  accuracy"))
    _legend(axes[0], [v for v in variants], engines, loc="upper left")
    plt.tight_layout()
    plt.show()


def table(df, op, metric="gflops"):
    """pivot: rows = shape, columns = (engine, variant)."""
    d = df[(df.op == op)]
    if "error" in d:
        d = d[d["error"].isna()]
    shapes = list(dict.fromkeys(d["shape"]))
    p = d.pivot_table(index="shape", columns=["engine", "variant"], values=metric, aggfunc="min").reindex(shapes)
    return p


def failures(df):
    if "error" not in df:
        return df.iloc[0:0]
    return df[df["error"].notna()][["engine", "op", "variant", "shape", "error"]]


def plot_ratio(df, ops, title="Rust / Fortran throughput (>1: Rust faster)"):
    """Heatmap of Rust GFLOPS / Fortran GFLOPS per op x shape for the engine's own variants (not the cupy reference)."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    _style()
    d = df[df.op.isin(ops) & (df.variant != "cupy_fp64")]
    if "error" in d:
        d = d[d["error"].isna()]
    p = d.pivot_table(index=["op", "variant", "shape"], columns="engine", values="gflops", aggfunc="min")
    if not {"fortran", "rust"} <= set(p.columns):
        print("need both engines")
        return
    r = (p["rust"] / p["fortran"]).dropna()
    rows = list(dict.fromkeys((o, v) for o, v, _ in r.index))
    cols = list(dict.fromkeys(s for _, _, s in r.index))
    M = np.full((len(rows), len(cols)), np.nan)
    for (o, v, s), val in r.items():
        M[rows.index((o, v)), cols.index(s)] = val
    cmap = LinearSegmentedColormap.from_list("div", ["#f47230", "#f2f2f2", "#257de0"])
    fig, ax = plt.subplots(figsize=(max(7, 0.62 * len(cols)), 0.34 * len(rows) + 1.6))
    im = ax.imshow(np.log2(M), cmap=cmap, norm=TwoSlopeNorm(vcenter=0, vmin=-2, vmax=2), aspect="auto")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{o} / {v}" for o, v in rows], fontsize=8)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=60, ha="right", fontsize=7)
    ax.grid(False)
    for i in range(len(rows)):
        for j in range(len(cols)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color=INK)
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, ticks=[-2, -1, 0, 1, 2], shrink=0.7, pad=0.02)
    cb.ax.set_yticklabels(["0.25x", "0.5x", "1x", "2x", "4x (capped)"])
    plt.tight_layout()
    plt.show()


def plot_dial(df):
    """CRT accuracy dial: relative error vs number of moduli for two problems; horizontal lines = other precision tiers."""
    import matplotlib.pyplot as plt

    _style()
    d = df[df.op == "crt_dial"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    tiers = ["tf32", "improved32", "tc_split", "improved64", "cupy_fp64"]
    names = {"cupy_fp64": "FP64"}
    for ax, case, ttl in zip(axes, ("gaussian", "cancelling"), ("Gaussian A, B", "Cancelling product  (|C| ~ 1e-8 |A||B|)")):
        dc = d[d.case == case]
        for e in ("fortran", "rust"):
            s = dc[(dc.variant == "crt") & (dc.engine == e)].sort_values("nmod")
            if s.empty:
                continue
            st = ENGINE_STYLE[e]
            ax.plot(s.nmod, s.rel_err.clip(lower=1e-17), color=COLORS["crt"], ls=st["ls"], marker=st["marker"], mfc="white" if e == "rust" else COLORS["crt"], mew=1.6,
                    label=f"CRT  ({st['label']})")
        ref = dc[(dc["shape"] == "ref") & (dc.engine == "fortran")]
        import math
        lv = []
        for t in tiers:
            r = ref[ref.variant == t]
            if len(r):
                y = max(float(r.rel_err.iloc[0]), 1e-17)
                ax.axhline(y, color=COLORS.get(t, INK2), lw=1.4, ls=":")
                lv.append((y, names.get(t, t)))
        groups = []
        for y, n in sorted(lv):
            if groups and abs(math.log10(y) - math.log10(groups[-1][0])) < 0.35:
                groups[-1][1].append(n)
            else:
                groups.append([y, [n]])
        for y, ns in groups:
            ax.text(16.4, y, " / ".join(ns), va="bottom", fontsize=8, color=INK)
        ax.set_yscale("log")
        ax.set_xlim(1.5, 23)
        ax.set_xticks(range(2, 17, 2))
        ax.set_xlabel("number of moduli N")
        ax.set_title(ttl)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=9, frameon=False)
    axes[0].set_ylabel("relative error  max|x - ref| / max|C_ref|")
    fig.suptitle("CRT tier: each pair of moduli buys ~2 more decimal digits (n = 512); dotted lines are the other tiers", fontsize=11, y=1.02)
    plt.tight_layout(rect=(0, 0.07, 1, 1))
    plt.show()


def speedup_table(df, op, base="cupy_fp64"):
    """x-faster-than-`base` per shape, columns (engine, variant)."""
    t = table(df, op, "ms")
    out = {}
    for (e, v) in t.columns:
        if v == base:
            continue
        out[(e, v)] = t[(e, base)] / t[(e, v)] if (e, base) in t.columns else None
    import pandas as pd

    return pd.DataFrame(out)


def plot_own_vs_cublas(df):
    """Rust engine: CRT N=10 with the own INT8 GEMM kernel vs the cuBLAS strided-batched INT8 GEMM."""
    import matplotlib.pyplot as plt

    _style()
    d = df[(df.op == "crt_perf") & (df.engine == "rust")]
    own = d[d.variant == "crt10"].set_index("shape")["ms"]
    cub = d[d.variant == "crt10_cublas"].set_index("shape")["ms"]
    shapes = [s for s in own.index if s in cub.index]
    if not shapes:
        print("no data")
        return
    fig, ax = plt.subplots(figsize=(6.8, 4))
    x = range(len(shapes))
    ax.bar([i - 0.2 for i in x], [cub[s] for s in shapes], 0.38, color=COLORS["crt10_cublas"], label="cuBLAS INT8 (strided batched)", edgecolor="white", linewidth=2)
    ax.bar([i + 0.2 for i in x], [own[s] for s in shapes], 0.38, color=COLORS["crt10"], label="own cuda-oxide INT8 kernel + fused residue epilogue", edgecolor="white", linewidth=2)
    for i, s in enumerate(shapes):
        ax.text(i, max(own[s], cub[s]) * 1.04, f"{cub[s] / own[s]:.2f}x", ha="center", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(shapes)
    ax.set_yscale("log")
    ax.set_xlabel("n")
    ax.set_ylabel("ms per call (lower is better)")
    ax.set_title("Rust CRT N=10: own INT8 GEMM vs cuBLAS  (label = cuBLAS time / own time)")
    ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "worker":
        worker(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        print(__doc__)


# ---------------------------------------------------------------------------
# Old-style per-operation presentation: printed table + grouped bars (throughput) + accuracy lines
# ---------------------------------------------------------------------------
VNAME = {"tf32": "TF32", "tc_split": "tc_split", "improved32": "improved32", "improved64": "improved64", "fp64": "FP64 (engine)",
         "cupy_fp64": "FP64 (CuPy ref)", "engine": "Tensor-core engine", "fused": "Fused (cuBLASLt epilogue)", "unfused": "Unfused (GEMM + CuPy)",
         "crt7": "CRT N=7", "crt10": "CRT N=10", "crt14": "CRT N=14", "crt10_cublas": "CRT N=10 (cuBLAS INT8)"}


def _op_frame(df, op, engine):
    d = df[(df.op == op) & (df.engine == engine)]
    if "error" in d:
        d = d[d["error"].isna()]
    return d


def op_table(df, op, engine):
    """Printed table like the old notebook: GFLOPS per variant, speedup vs the CuPy FP64 reference, relative error."""
    d = _op_frame(df, op, engine)
    if d.empty:
        print(f"{op} [{engine}]: no data")
        return None
    shapes = list(dict.fromkeys(d["shape"]))
    order = list(dict.fromkeys(d.variant))
    g = d.pivot_table(index="shape", columns="variant", values="gflops", aggfunc="min").reindex(shapes)[order]
    e = d.pivot_table(index="shape", columns="variant", values="rel_err", aggfunc="min").reindex(shapes)[order]
    ref = g.get("cupy_fp64")
    out = {}
    for v in g.columns:
        if v == "cupy_fp64":
            continue
        out[(VNAME.get(v, v), "GFLOPS")] = g[v]
    out[("FP64 CuPy", "GFLOPS")] = ref
    for v in g.columns:
        if v != "cupy_fp64" and ref is not None:
            out[(VNAME.get(v, v), "x vs FP64")] = g[v] / ref
    for v in e.columns:
        if v != "cupy_fp64":
            out[(VNAME.get(v, v), "rel err")] = e[v]
    t = pd_concat(out)
    return t


def pd_concat(out):
    import pandas as pd

    t = pd.DataFrame(out)
    t.columns = pd.MultiIndex.from_tuples(t.columns)
    t.index.name = "shape"
    return t


def _bars(ax, d, shapes, variants, ylabel="GFLOPS"):
    import numpy as np

    w = 0.8 / max(len(variants), 1)
    x = np.arange(len(shapes))
    for k, v in enumerate(variants):
        s = d[d.variant == v].set_index("shape")["gflops"].reindex(shapes)
        ax.bar(x + (k - (len(variants) - 1) / 2) * w, s.fillna(0), w, color=COLORS.get(v, INK2), label=VNAME.get(v, v))
    ax.set_xticks(x)
    ax.set_xticklabels(shapes, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)


def show_op(df, op, engine, title, xlabel="shape", split=None):
    """One operation on one engine, the way the old notebook showed it: table, then throughput bars (left) and accuracy (right).
    split: optional function shape->group name; each group gets its own throughput panel (e.g. square vs fc shapes)."""
    import matplotlib.pyplot as plt
    from IPython.display import display

    _style()
    t = op_table(df, op, engine)
    if t is None:
        return
    display(style_table(t))
    d = _op_frame(df, op, engine)
    shapes = list(dict.fromkeys(d["shape"]))
    variants = [v for v in dict.fromkeys(d.variant)]
    groups = {"": shapes}
    if split:
        groups = {}
        for s in shapes:
            groups.setdefault(split(s), []).append(s)
    n = len(groups)
    fig, axes = plt.subplots(1, n + 1, figsize=(5.6 * (n + 1), 4.3), gridspec_kw=dict(width_ratios=[1] * n + [1]))
    axes = list(axes)
    for ax, (gname, gs) in zip(axes[:n], groups.items()):
        _bars(ax, d[d["shape"].isin(gs)], gs, variants)
        ax.set_title("Throughput" + (f" - {gname}" if gname else ""))
        ax.set_xlabel(xlabel)
    ax = axes[-1]
    pos = {s: i for i, s in enumerate(shapes)}
    for v in variants:
        if v == "cupy_fp64":
            continue
        s = d[d.variant == v].sort_values("shape", key=lambda c: c.map(pos))
        if s.rel_err.isna().all():
            continue
        ax.plot([pos[x] for x in s["shape"]], s.rel_err.clip(lower=1e-17), color=COLORS.get(v, INK2), marker="o", label=VNAME.get(v, v))
    ax.set_yscale("log")
    ax.set_xticks(range(len(shapes)))
    ax.set_xticklabels(shapes, rotation=35, ha="right", fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("relative error vs FP64  (0 plotted at 1e-17)")
    ax.set_title("Accuracy")
    ax.legend(fontsize=8)
    fig.suptitle(f"{title}  -  {ENGINE_STYLE[engine]['label']}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show()


def style_table(t):
    """Full numbers (no e+04): GFLOPS with thousands separators, speed-ups as 12.34x, errors in scientific notation."""
    fmt = {}
    for c in t.columns:
        kind = c[-1]
        fmt[c] = ("{:,.1f}" if kind == "GFLOPS" else "{:,.2f}x" if kind.startswith("x ") else "{:.2e}" if kind == "rel err" else "{:,.4g}")
    return t.style.format(fmt, na_rep="-")


def show_dial(df, engine):
    """CRT accuracy dial for one engine: table (N x case) and the error-vs-N chart with the other tiers as dotted lines."""
    import math
    import matplotlib.pyplot as plt
    from IPython.display import display

    _style()
    d = df[(df.op == "crt_dial") & (df.engine == engine)]
    crt = d[d.variant == "crt"]
    t = crt.pivot_table(index="nmod", columns="case", values="rel_err", aggfunc="min")
    t.index = [f"N={int(i)}" for i in t.index]
    t.index.name = "moduli"
    t.columns = [{"gaussian": "Gaussian rel err", "cancelling": "Cancelling rel err"}.get(c, c) for c in t.columns]
    display(t.style.format("{:.2e}"))
    ref = d[d["shape"] == "ref"]
    rt = ref.pivot_table(index="variant", columns="case", values="rel_err", aggfunc="min")
    rt.index = [VNAME.get(v, v) for v in rt.index]
    rt.index.name = "other tiers (same inputs)"
    display(rt.style.format("{:.2e}"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    tiers = ["tf32", "improved32", "tc_split", "improved64", "cupy_fp64"]
    for ax, case, ttl in zip(axes, ("gaussian", "cancelling"), ("Gaussian A, B", "Cancelling product (|C| ~ 1e-8 |A||B|)")):
        s = crt[crt.case == case].sort_values("nmod")
        ax.plot(s.nmod, s.rel_err.clip(lower=1e-17), color=COLORS["crt"], marker="o", label="CRT (N moduli)")
        lv = []
        for tname in tiers:
            r = ref[(ref.variant == tname) & (ref.case == case)]
            if len(r):
                y = max(float(r.rel_err.iloc[0]), 1e-17)
                ax.axhline(y, color=COLORS.get(tname, INK2), lw=1.4, ls=":")
                lv.append((y, "FP64" if tname == "cupy_fp64" else tname))
        groups = []
        for y, n in sorted(lv):
            if groups and abs(math.log10(y) - math.log10(groups[-1][0])) < 0.35:
                groups[-1][1].append(n)
            else:
                groups.append([y, [n]])
        for y, ns in groups:
            ax.text(16.4, y, " / ".join(ns), va="bottom", fontsize=8, color=INK)
        ax.set_yscale("log")
        ax.set_xlim(1.5, 23)
        ax.set_xticks(range(2, 17, 2))
        ax.set_xlabel("number of moduli N")
        ax.set_title(ttl)
    axes[0].set_ylabel("relative error  max|x - ref| / max|C_ref|")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"CRT accuracy dial (n = 512)  -  {ENGINE_STYLE[engine]['label']}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show()


def show_robust(df, engine):
    """Robustness cases for one engine: pass/fail and error."""
    from IPython.display import display

    r = df[(df.op == "crt_robust") & (df.engine == engine)].set_index("shape")[["ok", "rel_err"]]
    r.index.name = "case"
    r.columns = ["passed", "rel err"]
    display(r.style.format({"rel err": "{:.2e}"}).map(lambda v: "background-color:#cfeacf" if v is True else ("background-color:#f6c7c7" if v is False else ""), subset=["passed"]))
