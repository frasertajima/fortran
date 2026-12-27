# Tensor Core Engine v5.4 (torch-free)
Plan: PLAN_v5.4.md. Start from the v5.3 crate copy in `rust_matlib/` (built with cuda-oxide in the `fedora43-oxide` distrobox, see ../fortran/.../tensor_core_engine_v5/tensor_core_engine_rust/BUILDING.md); model crate goes in `embed_engine_rs/`.
cuDNN 9.29 (CUDA 13): `export CUDNN_HOME=$HOME/cudnn-linux-x86_64-9.29.0.40_cuda13-archive` (lib/, include/); add `$CUDNN_HOME/lib` to LD_LIBRARY_PATH.

## What is here
| | source | binary (prebuilt) | Python |
|---|---|---|---|
| Rust engine | `rust_matlib/` | `librust_matlib.so` | `rust_matrix_ops.py` (`RustMatrixOps`) |
| CUDA Fortran engine | `fortran_matlib/` | `cuda_matlib.so` | `tensor_matrix_ops.py` (`TensorMatrixOps`) |
| CRT (near-FP64) tier, Fortran | `fortran_matlib/crt_gemm.cuf` | `crt_gemm_kernels.so` | `crt_gemm.py` (`matmul_crt`), `tensor_expm.py` |
| Rust embedder | `embed_engine_rs/` | `embed` | - |

Import `tensor_matrix_ops` or `rust_matrix_ops` before cupy. The Rust CRT tier of v5.3 is not part of the v5.4 Rust engine.

**Binaries:** `./collect_binaries.sh` rebuilds the Fortran ones, copies this machine's Rust ones (from `./build_embedder.sh`) and writes `SHA256SUMS`. The Fortran ones hold code for sm_86 and sm_89; the Rust ones should be collected on the ThinkPad (sm_86 code also runs on sm_89, not the other way round). They need CUDA 13 and, for Fortran, the NVIDIA HPC SDK 26.11 run-time libraries; on another machine put those on `LD_LIBRARY_PATH`. `embed` looks for its library in `~/.cache/v54-matlib`, else `LD_LIBRARY_PATH=$PWD ./embed ...`.
`rust_matrix_ops` prefers the library built on the machine (`~/.cache/v54-matlib`) to the prebuilt one.

**Tests** (conda env py314, each with `./run_with_system_cublas.sh python3 ...`): `test_limits.py`, `test_stage0-4.py` (Rust), `test_f1_range.py`, `test_crt.py` (Fortran), `test_embedder.py`.
**Benchmarks:** `benchmark_v5_4_core_ops.ipynb` (Fortran vs Rust; set `TAG` per machine), `benchmark_v5_4_RTX4060.ipynb` (Fortran).
