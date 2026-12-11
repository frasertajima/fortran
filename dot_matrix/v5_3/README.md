# tensor_core: up-to-date tensor core engine (v5.3 lab)

This is the live location. `fortran/.../tensor_core_engine_v5` (incl. `tensor_core_engine_rust`) and `MPDOK` are historic.

- `engine/` v5.2 sources plus the new Ozaki-II tier: `make` builds `cuda_matlib.so`, `make crt_gemm_kernels.so` the CRT kernels.
  `TensorMatrixOps.matmul_crt(a, b, nmod=10)` / `batched_matmul_crt` (see `engine/crt_gemm.py`).
- `tests/test_crt.py` run with `LD_PRELOAD=/usr/local/cuda/lib64/libcublasLt.so.13:/usr/local/cuda/lib64/libcublas.so.13:/usr/local/cuda/lib64/libcusolver.so.12`
  and `~/miniconda3/envs/py314/bin/python` (nvfortran must be on PATH to build).
- `lab/` probes and `RESULTS.md`; `LAB_PLAN.md` the arms; `docs/` the v5.2 notes.

## Benchmarks
Run from `engine/` (kernel py314): `benchmark_v5_3_core_ops.ipynb` (all matrix ops, Fortran vs Rust) and `benchmark_v5_3_crt_tier.ipynb` (CRT tier). Harness: `bench_suite.py`; cached results in `engine/results/`. The previous notebook is in `engine/archive/`.
