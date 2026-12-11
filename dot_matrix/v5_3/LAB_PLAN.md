# tensor_core: the up-to-date tensor core engine (v5.3 lab)

Started 2026-12-11. This folder is the live location. The older trees
(`fortran/examples/collected_examples/matrix_dot/tensor13/tensor_core_engine_v5`, incl. `tensor_core_engine_rust`,
`MPDOK`) stay as historic record and are not edited any more.

Layout: `engine/` v5.2 sources copied as the baseline (builds here: `make`; needs nvfortran on PATH),
`docs/` the v5.2 notes (V52_CHANGES, ENGINE_DIFFERENCES, MATMUL_TC_SPLIT, PLAN_V5, code review),
`lab/probes/` one script per question, `lab/RESULTS.md` what each probe found.
Run probes with the GPU env in the memory note (miniconda py314 + cuBLAS LD_PRELOAD).

## Question
v5.2 has tiers up to ~1e-6 (tc_split: FP32 + two TF32/FP16 corrections) and then stock FP64 (0.11 TFLOP/s on the 4060).
gp_fit's Ozaki-II work (INT8 GEMMs modulo small primes, CRT rebuild) is a possible tier in between.
Can it become a general GEMM tier, and from what size does it win?

## Arms
- P0 baseline tiers on this card (`p0_gemm_tiers.py`, copied from factor_lab).
- P1 general CRT GEMM prototype in CuPy: error against moduli count, time split. DONE, see RESULTS.
- P2 fused kernels: DONE (engine/crt_gemm.cuf). P5a INT8 GEMM: TN layout, 27 -> 109 TOPS, DONE.
  Target: convert + rebuild cost no more than the INT8 phase. Reuse `k_slice`/`k_resid`/`k_accum_crt` ideas from
  `gp_engine/factor_lab/ozaki_potrf.cuf`.
- P3 crossover and accuracy sweep: DONE, see RESULTS (two kernel bugs fixed: overflow in the norms, NaN dropped).
- P4 expose as a tier: DONE (matmul_crt, batched_matmul_crt), see RESULTS. Notebooks not re-run.
  replaced by per-row scaling; re-run the v5.2 benchmark notebooks.
- P5 carry over small things: DONE by measurement (INT8 TN layout adopted; arena and hi/lo matvec not needed, see RESULTS).
- P6 tuning: DONE (non-GEMM 9.6 -> 7.6 ms at n=4096; stream pipelining tried, no gain). NEXT: Rust-engine port decision (copy sources only, not build dirs of `tensor_core_engine_rust`).
- P7 Rust engine on cuda-oxide 0.5.0: DONE (see RESULTS).
- P8 Rust CRT port (`rs_crt_matmul`, `RustMatrixOps.matmul_crt`): DONE, bit-identical to the Fortran tier, ~10% slower (see RESULTS). 
- P9/P10 own INT8 GEMM (`rust/int8_gemm`, `crt_gemm_s8`) + fused residue epilogue + multiply-high mod: DONE, on par with cuBLAS-based CRT (see RESULTS). NEXT options: close the last 10% of the GEMM (needs Nsight counters), fuse residue generation into the loader, port the same kernels to the Fortran engine for comparison.

## Rules
Measure before building; every probe prints its numbers and gets a RESULTS entry, including negative ones.
