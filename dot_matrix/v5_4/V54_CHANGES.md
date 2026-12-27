# v5.4 changes

## Stage 0 (2026-12-18) — truth in naming (no behaviour change)
- Tier names, now honest. `TENSOR_OP_MATH` + `COMPUTE_32F` is `COMPUTE_32F_FAST_16F`: **FP16 tensor cores, FP32 accumulate** — not TF32.

| entry point | math | accuracy (randn, K=1024..4096) | range | measured TFLOPS (A1000) |
|---|---|---|---|---|
| `rs_gemm_f32_fp16tc` (was `rs_cublas_tf32_gemm`, alias kept, Python wrapper warns) | FP16 TC | ~3e-4 max-norm | FP16: >65504 -> NaN; <6e-5 subnormal (1.6e-2 err at 1e-6) | 17.3 @2048, 16.8 @4096 |
| `rs_gemm_f32_tf32` (new) | true TF32 | ~3e-4 max-norm (same mantissa) | full FP32 | 11.2 @2048, 11.3 @4096 |
| `rs_tf32_gemm` | own mma.sync TF32 kernel | unchanged | full FP32 | ~2.8 |
- Finding: on in-range data FP16-TC and TF32 have the SAME error (both 10-bit mantissa); the real difference is **range** (3e5-scale operands: FP16 tier NaN, TF32 3.5e-4). The earlier "FP16-class 1e-4 vs TF32-class 3e-5" figures (FIT note) came from end-to-end cosines, not the GEMM, and should not be quoted as a GEMM property.
- `rs_version()` 4 -> 5. All other tiers bit-identical to v5.3 (`test_regression_v53.py`, 11 ops incl. FP64/tc_split/bias+ReLU/own kernel/range-guard path).
- Docs: ENGINE_DIFFERENCES.md headings "still OPEN" -> resolved pointer (v5.3 dir). Constants/comments in lib.rs corrected.
- Tests: `test_stage0.py`, `test_regression_v53.py`; run with `./run_with_system_cublas.sh python3 <test>`. (cupy holds buffers and acts as FP64 oracle; no torch.)
- Build: `distrobox enter fedora43-oxide -- bash -lc 'source oxide-env.sh; cd rust_matlib; cargo oxide build --materialize-cubin --arch sm_86'` (38 s warm).

## Stage 1 (2026-12-18) — FP16/BF16 in/out GEMM, cuBLASLt epilogues, workspace sizing
New C entry points (all take dtype codes 0 f32, 1 f16, 2 bf16; flags 1 = A buffer holds A^T, 2 = B buffer holds B^T i.e. an (out,in) weight, 16 = no sync):
- `rs_gemm_ex(a,b,c,m,k,n,dt_in,dt_out,flags)` — cublasGemmEx, FP32 accumulate, tensor cores.
- `rs_gemm_ex_batched(..., batch, ..., sa,sb,sc)` — strided batched, strides in elements (0 = broadcast; the shared KV head).
- `rs_lt_gemm(a,b,c,bias,m,k,n,dt_in,dt_out,epilogue,flags,ws_mb)` — cuBLASLt, row-major result written directly (D is the column-major C^T), epilogues 0 none / 1 bias / 2 gelu / 3 gelu+bias; plan cache (64), grow-only workspace (default 32 MiB cap), `rs_lt_release()` frees both. Python: `gemm_ex`, `gemm_ex_batched`, `lt_gemm`, `lt_release`.
Results (A1000, test_stage1.py; cupy only as buffers/timer, numpy FP64 oracle):
- Correctness: all 6 model GEMM shapes x {f16->f16, bf16->bf16, f16->f32} pass; f16 out 3.5-4.1e-4 max-norm (= output rounding), bf16 3-4.2e-3, f32 out 1-3e-6; a_trans/b_trans, bias, gelu_bias, batched with stride-0 broadcast all pass.
- **cuBLASLt GELU is the TANH form** (gelu_pytorch_tanh, what embeddinggemma uses): 1.6e-6 vs tanh, 9.4e-5 vs erf-GELU at f32 out. So a GELU epilogue is usable for the gate GEMM.
- Throughput FP16 in/out (TFLOPS) — engine gemm_ex / lt_gemm / torch reference (earlier run, same GPU): 2048^3 24.6 / 23.8 / 24.1; 4096^3 22.6 / 22.4 / 22.7; 8192^3 21.8 / 21.8 / 21.3; map-join 8192x768x16384 20.8 / 20.5 / 21.6 (-4%, inside the 5% goal). Old FP32-interface engine path: 14-17. **Stage-1 goal met.**
- Workspace cap on the join shape: 1 MiB 19.9, 4 MiB 20.2, 32 MiB 20.3, 128 MiB 20.2 TFLOPS — no effect here; default 32 MiB, and it is a cap (the plan only allocates what the chosen algo asks for).
- v5.3 tiers still bit-identical (test_regression_v53.py), Stage-0 tests pass.

## Stage 2 (2026-12-18) — v5.3's open items: layer chaining + batched F-order
- **`rs_mlp_chain_f32` / `mlp_chain(x, weights, biases, relus)`**: a whole dense stack in ONE call. Activations stay on the device in (batch, features) row-major (= the F-order (features x batch) block of the v5.3 F-order path), ping-pong between two pool slots, one cuBLASLt GEMM+bias(+ReLU) per layer writing straight into the next layer's input; no transposes, copies or syncs between layers. Reuses the v5.3 plan cache, so numerics are **bit-identical** to chaining the per-layer F-order calls (tested at batch 1/7/64/1000).
- **Batched F-order**: `batched_matmul_bias(_relu)` now accepts a (batch, k, n) block whose every slice is column-major and whose slices are stacked contiguously (a C-contiguous (batch, n, k) buffer viewed via `.transpose(0, 2, 1)`) and returns the result in the same convention, so batched layers chain with no copy. The engine's layouts already carried the batch stride; only the Python wrapper restriction (batch == 1) was lifted.
- Results (A1000, test_stage2.py; trained 64-1024-1024-10 digits MLP, notebook protocol: min of 20, synced):
  - accuracy: rel logit error 5.0e-7 vs FP64, **0/450 prediction flips**, test acc 0.9800 (same as the FP64 reference).
  - exact-FP32 tier, GFLOPS (chain / cupy FP32 same tier, no casts, batch-major / v5.3 per-layer F-order): batch 64: 1086 / 1034 / 947; 256: 2507 / 2373 / 2302; 1024: 2817 / 2842 / 2865; 4096: 2870 / 2875 / 2835; 16384: 2814 / 2829 / 2832. **Ahead at small batches (+5-6%), level (0.99-1.00x) at large ones, where the FP32 CUDA cores (~3 TFLOPS) are the limit on both.** Goal (">= cupy at every batch") met within 1%.
  - TF32 tier (`TME_EPILOGUE_TF32=1`, cupy `CUPY_TF32=1`): chain 2370 / 6550 / 8049 / 8047 / 9023 vs cupy 1884 / 4794 / 5180 / 5242 / 5477 = **1.26x-1.65x** (v5.3 per-layer F-order: 1770 / 5295 / 7524 / 7885 / 8471). (The test's FP32-tolerance checks intentionally fail in that mode; TF32 error is ~1e-3.)
  - Note on absolute numbers: the 5.6-5.7 TFLOPS "cupy FP32" in the v5.3 notebook were measured when the tiers ran on TF32/FP16 tensor cores; the exact-FP32 default (D10) is CUDA-core bound at ~2.8-2.9 TFLOPS on this laptop GPU.
- v5.3 tiers still bit-identical, Stage 0/1 tests pass.
- Still open (not needed by anything yet): per-layer activation functions other than ReLU/none in the FP32 chain (the FP16 path has GELU via `rs_lt_gemm`, Stage 1); chaining for the FP16/BF16 entry points belongs to the Stage 6 model code.

## Stage 3 (2026-12-18) — memory behaviour on a 4 GB card
Baseline (probe_mem.py, fresh process, a 1500 MiB cupy "hog" standing in for a resident model): with the hog, 4 of the 5 large FP64-interface cases FAILED (8192^2 plain tier; tc_split and plain at 4096x768x32768; tc_split at 8192x768x16384); the process held 1.9-2.8 GiB.
- **Pool policy (Rust, `ensure`)**: size by need — a slot is reallocated when too small, or when >= 4x too large and >= 16 MiB (and not yet used in the current op, so live data is safe); a growing slot frees its old slab first (no old+new peak); on a real driver OOM the slabs not used by this op are freed and the allocation retried once.
- **Cap**: `RUST_MATLIB_MAX_POOL_MB` / `rs_pool_set_cap_mb` bounds the engine's own device memory (f32 pool + f64 scratch + max-abs partials + cuBLASLt workspaces). An over-cap request fails early with code 7 (`MemoryError` in Python) instead of an opaque driver OOM mid-call, and the engine stays usable.
- **Stats/release**: `rs_pool_stats` (f32 pool, f64 scratch, cuBLASLt workspaces, max-abs, cap, peak), `rs_pool_reset_peak`, `rs_pool_release` (frees everything optional; the old `rs_workspace_cleanup` left max-abs and the Stage-1 workspace). Python: `pool_stats()`, `set_pool_cap_mb()`, `pool_release()`, `pool_reset_peak()`.
- **Row-chunking of the FP64-interface tiers** (`matmul`, `matmul_tc_split(mode="cublas")`): rows of A are processed in chunks sized from the budget (`mem_budget_mb`, default 85% of free GPU memory + CuPy's free pool; and the engine cap); an f32 C-order A is widened to FP64 one chunk at a time (an 8192^2 widening alone is 512 MiB). Chunked == unchunked to 7e-7 relative (cuBLAS may pick another kernel for a smaller M). If even 256 rows cannot fit, a `MemoryError` says how much B alone needs.
- Results (test_stage3.py): with the 1500 MiB hog all 5 cases now run (errors 2.6e-4 plain / 1.1e-6 tc_split, as before); 8192^2 plain still runs with a 1500 MiB hog but fails honestly (MemoryError, 173 MiB budget) at 1800 MiB. Pool stats exact (128 MiB for the 4096x2048x4096 plain tier = a+b+c slots); a small op after a big one shrinks the pool 128 -> 0 MiB; `pool_release` returns it to zero; a 64 MiB cap makes the 128 MiB case run chunked at a 60 MiB peak (err 2.4e-4); a 100 MiB cap refuses the unchunked library call with code 7; lifting the cap makes the same call succeed.
- The FP32-/FP16-interface entry points (v5.3 `gemm_f32_*`, Stage 1 `gemm_ex`/`lt_gemm`, Stage 2 `mlp_chain` beyond its two ping-pong slots) use no pool or only a capped workspace, so they were never the problem: the 8192^2 / 32768-wide tiles run there without any pool.
- **Deferred to Stage 6**: the "model forward pass peaks <= 2.5 GB at 8k-token batches" goal can only be measured once the model exists; the engine side is ready (no pool on the FP16 path; activations are the caller's).
- v5.3 tiers still bit-identical; Stage 0-2 tests pass. (test_stage2.py timing now interleaves the three backends in rounds: with sequential timing the laptop GPU's clock drift made batch 1024 read 0.89x once; interleaved it is 1.02x best / 1.04x median.)

## Stage 4 (2026-12-18) — stream contract (torch shim dropped: torch-free is a hard requirement)
- `rs_gemm_ex`, `rs_gemm_ex_batched`, `rs_lt_gemm`, `rs_mlp_chain_f32` take a raw `CUstream` (0 = the context's default stream, the old behaviour; the first three grew a trailing `stream` argument, the chain got `flags, stream`). Python: `stream=` (a cupy Stream, an int, or None) on `gemm_ex`, `gemm_ex_batched`, `lt_gemm`, `mlp_chain`; `mlp_chain(out=...)` takes a caller buffer.
- The call only **enqueues** on that stream; `sync=False` returns without waiting. The cuBLAS handle is bound to the stream for the call and handed back to the default stream afterwards — also after a FAILED call — so every other entry point behaves exactly as before. Sync, when asked for, is `cuStreamSynchronize` on that stream.
- Caveats (documented in the code): inputs must be ordered onto the stream by the caller; the cuBLASLt workspace and the chain's ping-pong activations are shared engine state, so calls on DIFFERENT streams must not overlap in time without an event/stream wait; for CUDA-graph capture do one warm-up call outside the capture (plans, workspace and pool slabs are created there). `mlp_chain(sync=False)` refuses inputs it would have to copy (the temporary could be recycled before the GPU reads it).
- Results (A1000, test_stage4.py, cupy streams/graphs only): all four entry points correct on a non-blocking stream with `sync=False`; the chain is bit-identical to its default-stream result; 12 dependent GEMMs enqueued back-to-back with one sync at the end equal the sync-after-every-call result; a plain default-stream call after stream calls (and after a failed one) is correct.
  - Per-call cost of a tiny GEMM (128x256x256 FP16): sync every call 15.8 us, enqueue only 8.4 us (1.9x) — that is the forced-sync tax the plan wanted gone.
  - CUDA graph: capturing 8 chained `lt_gemm` calls (256x512x512 FP16) works and replays to the same result; replay 106 us vs eager enqueue 111 us per chain — the same, because each GEMM is GPU-bound (~13 us), not launch-bound. Graphs will pay off only for chains of much smaller kernels (the Stage 6 elementwise kernels).
- Not done / out of scope: the FP64-interface tiers still use the default stream and sync on exit (they are solver-facing, not on the embedding path); the f32 F-order bias path likewise.
- All earlier tests re-run clean: v5.3 regression bit-identical, Stages 0-3 pass.

## Stage 5 — attention spike (banded cuBLAS route): GATE PASSED for L >= 178

Prototype: `stage5/t5_banded.py` (torch used only as buffers/oracle; GEMMs = plain cuBLAS bmm, i.e. what `rs_gemm_ex_batched` calls).
Method: 256-token query blocks (3 heads folded = 768 rows), keys = blocks {i-1,i,i+1} (768 cols), one fused
mask+softmax kernel (warp per row, band |i-j|<=256 + key padding), then P·V. L<=512 uses a single dense block (T=L padded to 8).
Reference = torch SDPA with bool mask (today's path). fp16, hd256, 3q/1kv, B*L ~ 8k tokens:

| B x L | masked SDPA | banded | speedup | max err |
|---|---|---|---|---|
| 160 x 51 | 0.59 ms | 0.80 | 0.73x | 1.9e-3 |
| 46 x 178 | 1.13 | 0.86 | 1.32x | 1.5e-3 |
| 32 x 256 | 1.23 | 0.74 | 1.66x | 1.9e-3 |
| 16 x 512 | 2.26 | 1.15 | 1.97x | 9.8e-4 |
| 10 x 800 | 3.60 | 2.40 | 1.50x | 9.8e-4 |
| 8 x 1013 | 4.57 | 2.00 | 2.28x | 9.8e-4 |
| 4 x 2048 | 8.59 | 1.96 | 4.38x | 9.8e-4 |

Lessons: first softmax (block/row) cost 0.46 ms and sank short lengths; warp-per-row cut it ~2x. Errors are ~1 fp16 ulp of the output.
Open: L<~100 still loses (softmax/launch bound) -> keep masked-SDPA-equivalent fallback or tune; cuDNN SDPA route not tried (not needed to pass the gate; revisit for short L);
next: port the softmax to cuda-oxide (Stage 6) and check end-to-end recall@10 + chunks/s.

## Stage 6a — `embed_engine_rs`: GGUF reader + tokenizer (std only, zero deps)  — DONE 2026-12-18
`embed_engine_rs/src/{gguf,tok}.rs` (ports of gguf_peek.py and engine.Tok; leftmost-longest user-defined/control tokens, heap-BPE with identical tie-breaking).
Parity (`gen_tokpar.py` → Python oracle, `bin/tokcheck`): 20,000 random real chunks + 16 edge cases (empty, space runs, `<eos>`/`<bos>`/`<pad>` in text, CRLF/tabs, emoji, ZWSP/BOM, 600 x é, 3000 words, `▁`, DEL/0x80) = **0 mismatches over 5.13 M tokens**.
Speed: 1,856 texts/s single thread (≫ the 317 chunks/s the GPU consumes; threads later if needed).

## Stage 6b/6c — pure-Rust embedder `embed_engine_rs` (fp16 GEMMs via the engine + own kernels) — WORKS 2026-12-18
Pipeline per layer: lt_gemm(qkv) → qk_rope_scatter (head RMSNorm + RoPE + scatter to the attention layout) → batched GEMM S=QK^T → attn_softmax → batched GEMM PV → (compact_o only when blocks don't tile the sequence) → lt_gemm(wo) → add_postnorm2 (residual + post-norm + next pre-norm in ONE kernel) → lt_gemm(gate|up) → geglu → lt_gemm(down) → add_postnorm2. Embedding gather on the GPU (bf16 table resident, 403 MB). Residual stream f32, everything else fp16 (the Python `fp16mix` recipe). Lm padded to a multiple of 8.
Global layers use dense attention (all 4 of 24); local layers (window ±256) banded above 512 tokens. Both validated end to end.

Results (4000-row valset, 715,223 tokens, 4 GB RTX A1000):
| | chunks/s | vs torch.compile (317) |
|---|---|---|
| first working version | 283–286 | 90% |
| + compact_o skipped, + GPU embedding gather (no per-batch host work/sync gap) | **315** (2 runs: 315.8, 314.6) | 99% |
- Accuracy vs the **fp32** engine on the valset: median 1-cos 5.4e-7, p99 5.5e-6, max 1.3e-4 (Python fp16mix: ~1e-4 level).
- vs the Python-engine rebuild (`vecs_f32.bin`, 20k random real chunks, 17,954 comparable rows): median 1-cos 7.2e-7, p99 5.5e-6; 81 rows <0.99999, 7 <0.9999, 2 <0.999. Checked the worst rows against a real fp32 forward: on the two worst (cos 0.984/0.983 vs Python fp16) **Rust agrees with fp32 to 1.00000, the Python fp16 engine is the one that is off** (it loses accuracy on those chunks; Rust fp16 keeps it). On two others Rust is 0.9996–0.9999 from fp32.
- Peak GPU memory 0.9 GB (valset) / 1.57 GB (20k real chunks incl. long ones) total used — goal ≤2.5 GB met.
- Tokenizer: Rust ids identical to Python (Stage 6a). Full text path: 20,016 chunks (5.1 M tokens) in 97 s = 205 chunks/s, 52.7k tok/s (those chunks are longer than the valset's).
- The 896-chunk join sample (229k tokens, heavier than average) took 4.55 s embed + 1.3 s model load + 0.2 s warm-up = 7.2 s wall as a cold process; the goal "5.8 s → ≤4 s" is NOT yet shown on the real join chunks (needs the real pending texts; model load 1.3 s is paid per process unless kept resident).
Profile (nsys, before the last two fixes): GEMMs ~65% of GPU time at ~17.5 TFLOPS effective (cuBLAS ceiling ~21–25), add_postnorm2 12.7% (already at memory bandwidth), geglu 6.6%, softmax 5.2%, compact 5.2%, scatter 5.0%.
Open: batch-size sweep is noise-level (±5% laptop clock drift); not wired into anything (join still uses the Python engine); desktop RTX 4060 not run.

## Stage 7 — fused map-join kernels (`rs_map_tile`) — DONE 2026-12-18
Real merge (627,964-row store, last H rows as the "new" ones, read-only on the real caches; `stage7/bench_merge.py` = torch reference, `stage7/check_fused.py` = exactness check):
| new rows | torch `merge_lists` x2 (both list files) | fused `merge_both` | speedup |
|---|---|---|---|
| 4096 | 4.2 s (2.43 + 1.76) | **1.07 s** | 3.9x |
| 896 | 2.5 s | **0.63 s** | 4.0x |
What was slow (torch profile, one list file, 2.17 s GPU): topk 47%, H2D copy of store tiles 20%, TF32 GEMM 17%, masked_fill/index 11%.
Done: (1) `map_rowtop` — one warp per query row: mask on the fly, ballot-compact candidates above the running 32nd value, bitonic merge in shared memory; (2) `map_revtop` — one thread per old query column scans the new rows, insertion into that list; (3) both list files share ONE pass (one H2D, one GEMM per tile); (4) store tiles prefetched on a copy stream through pinned buffers, kernels enqueue without sync.
Exact: list values identical (max |diff| 0.0) and "old lists changed" counts identical (21,588 / 1,205) to the torch merge at H=4096; index sets differ only on tied values.
`corpus_map/merge_fused.py` is the ctypes driver (a copy of `stage7/merge_fused.py`); the engine .so path defaults to this directory's rust_matlib build (`RUST_MATLIB_SO`).
Also: cuBLASLt plan cache 64 -> 512 (it was cleared wholesale when full). Row-count rounding to 128 for the model GEMMs gave no speed change (kept, harmless).

## Wiring: `corpus_map join` now uses the Rust embedder + fused merge — 2026-12-18
`corpus_map/join.py`: `embed()` -> `embed_rust()` (subprocess of `~/.cache/embed-rs-target/release/embed text`, falls back to the torch engine on any failure; `CORPUS_MAP_EMBED=python` forces torch, `CORPUS_MAP_EMBED_BIN` overrides the binary); the two `merge_lists` calls -> one `merge_fused.merge_both` (fallback to torch; `CORPUS_MAP_MERGE=python` forces it).
Rehearsal on a scratch copy of the pre-join caches (the 14:05 backup, `CORPUS_MAP_STORE/CACHE` overrides; deleted afterwards), same 896 pending chunks as the real join, compared with the real (Python-engine) result:
- canary 24 old rows vs stored vectors: median cos 0.9999942 (min 0.99944), passes the gate;
- the 896 new vectors vs the Python-engine join: median 1-cos 8.3e-7, min cos 0.99990, none below 0.9999;
- nn_tf32 lists overlap@32 0.99999, nn_other 1.00000 vs the real files; `q` arrays identical; old vectors byte-identical;
- wall time `join --apply`: **21.5 s -> 13.5 s**; embed step 5.8 s -> 4.6 s wall (3.8 s of it GPU; goal 4 s NOT quite met: process start + 0.74 s model load + tokenise); merge ~4 s -> ~1 s.
Embedder start-up work done on the way: weight conversion on 16 threads, tokenisation on 8 threads concurrently with the model load (1.75 s -> 0.74 s), warm-up only with EMBED_WARMUP=1.
The real store/caches were NOT touched by the rehearsal; the next real `join --apply` will use the new path.
Not done: desktop (Vengeance) needs its own embed binary build + .so; NVHPC/Ollama untouched.

## Notebook + survey — 2026-12-18
`tensor_core_v5_4_whats_new.ipynb` (+ .html, executed on the A1000): one section per addition with call examples and a short benchmark (fp16tc 16.4 / tf32 11.6 TFLOPS vs cupy fp32 3.6; gemm_ex fp16 23.2 vs cupy fp16 20.7; mlp_chain ~1.0x cupy; cap-64 MiB chunking; stream chain 433 -> 307 us; Rust embedder similarity demo; fused merge 0.34 -> 0.18 s on a synthetic 100k corpus). `EMBED_USERS.md` = who else could use the embedder.

## TO-DO (2026-12-18): make `corpus_map join` torch-free
`join.py` still does `import torch` in `run()`, and `merge_fused.py` uses torch only as a GPU-buffer holder (as_tensor/.to(dev)/full) for the rs_map_tile call.
The embedder is already torch-free (embed_engine_rs). Remaining: (1) dry run (find_pending, no GPU) must not import torch; (2) merge_fused -> plain
device buffers (cupy or raw cuda via rust_matlib) instead of torch tensors; (3) canary/other torch uses; (4) keep torch merge_lists/embed_torch as opt-in fallbacks.
Why: the GUI Corpus Map (rune_lab/gui/corpus_map) runs the CLI with the anaconda python (no torch), so it cannot check for or apply pending chunks.
Then: GUI gets an orange "N new chunks" hint + Refresh button like stash_gui/rss_gui (status gains a torch-free pending count).

## GUI Corpus Map refresh button — 2026-12-19
rune_lab/gui/corpus_map/src/lib.rs: header shows a background `join --json` dry-run result ("N new chunks not in the map", orange) and a "Refresh map"
button -> confirm -> `join --apply --json` (CLI does the backup; rollback = `join --rollback DIR`). The check lives in the GUI, not `status`: the pending
count needs cupy + the whole ragstash index (dry run ~62 s), so both calls use CORPUS_MAP_JOIN_PY (default anaconda3/envs/py314). Searching is paused while applying.
Open: the ~1 min check runs on every window start (no cache); real button never clicked on the real store; hub reinstall (desktop/install.sh) not run; desktop untested.

## join: GPU-memory guard — 2026-12-19
Fraser's first Refresh on the ThinkPad "ran out of memory". Reproduced on a scratch copy (real store untouched; no backup dir was created by his attempt):
with ~1.3 GB of the A1000's 4 GB free (another GPU program), the Rust embedder died at the default 8192-token batch, then the torch fallback (needs MORE) died
with torch.OutOfMemoryError, which the GUI showed. Host RAM was never the problem (join peaks ~6 GB of 78; GPU peak 1.7 GB when alone).
join.py now: before the minutes of work, `join --apply` checks nvidia-smi free memory (< 1100 MiB -> one-line "GPU has only N MiB free; held by <processes>; ollama stop <model>"),
embeds with a 2048-token batch when 1100-2600 MiB is free (works at 1.3 GB), and does not fall back to torch when the GPU is short. Backup: join.py.bak_gpupreflight.

## build_embedder.sh — per-machine embedder build, 2026-12-19
`tensor_core_engine_v5_4/build_embedder.sh` builds librust_matlib.so + `embed` for this machine's GPU (arch from nvidia-smi: 4060 = sm_89, A1000 = sm_86),
from a local copy of the crates (the cuda-oxide build writes .ll files into the crate folder: not in the synced tree), in the fedora43-oxide distrobox
(or on the host if there is no such box), installs ~/.cache/v54-matlib/librust_matlib.so (merge_fused.py now prefers it) and ~/.cache/embed-rs-target/release/embed,
then smoke-tests with the real blob. `--check` only verifies. Tested on the ThinkPad into scratch dirs: ~90 s, smoke OK, min cos 0.9999998 vs the production build, rs_init 0.
Not run on the desktop (sm_89 untested).

## join waits for a transient GPU holder; GUI shows the whole failure — 2026-12-19
Fraser's ThinkPad Refresh stopped at the new GPU guard: 778 MiB free, held by llama-server (Ollama's runner; it let go within minutes). join.py now waits up to
CORPUS_MAP_GPU_WAIT (default 180) s for >= 1100 MiB before failing. The GUI shows the failure on its own wrapped line (it was cut off in the header) and keeps the full
run in ~/.cache/corpus_map/join_last.log. Tested: holder released after 7 s -> wait returned in 3 s. Real Refresh not re-run since.

## Torch-free join: PLAN written — 2026-12-19
See `PLAN_torch_free_join.md` (stages S0-S7 with pass checks, low-memory path, fallback, both-machine test, risks, 4 choices for Fraser). (Superseded by the section below.)

## Torch-free join: BUILT on the ThinkPad — 2026-12-19 (not yet run for real; desktop pending)
`corpus_map join` no longer needs torch. Default `CORPUS_MAP_MERGE=auto`: cupy merge (`merge_cuda.py`) -> torch fused (`merge_fused.py`) -> torch `merge_lists`; `cupy|torch|python` force one.
- **merge_cuda.py** (new): cupy buffers/streams + engine `rs_gemm_ex(FLAG_TF32=32)` + `rs_map_tile`. Compute MUST run on the legacy default stream (the engine launches its map kernels on its own blocking stream; a non-blocking cupy stream raced and gave wrong lists). Checks `rs_features()` (new export, bit0 = TF32 flag) and refuses an older .so, so `auto` falls back to torch.
- **Low-memory path:** `CORPUS_MAP_MERGE_MB` (default 650 MiB of buffers, capped at 80% of free GPU memory); tile shrinks, and if the new rows alone are too many they are merged in blocks (earlier blocks act as old rows; equals a single pass, verified). Merge GPU peak 749 MiB (torch 1063) for 7,826 rows; synthetic 100k new rows x 635k corpus: 961 MiB.
- **gpu_ops.dups:** CPU numpy by default (`CORPUS_MAP_DUPS=gpu` restores cupy). pairs.tsv bar RELAXED by Fraser: same pair set, same clusters, scores within 1e-4 (CPU float32 sum order; 81 of 214,791 scores differ at the 4th decimal, ties reorder).
- **join.py:** `cupy` is stubbed if it cannot import (rag_query imports it only for retrieve()); torch imported lazily.
- **rust_matlib:** `FLAG_TF32` in `rs_gemm_ex`, `rs_features()`. Rebuilt on the ThinkPad with `build_embedder.sh` (production `~/.cache/v54-matlib`). **Desktop: run `./build_embedder.sh` before the next join** (else auto falls back to torch).
- **py314 cuBLAS clash:** cupy 14 loads pip `libcublasLt` 13.1 on import; the engine pulls system cuBLAS 13.10 -> "undefined symbol cublasLtZZZ...". Fixed on the ThinkPad by `pip install -U nvidia-cublas` (13.1.1.3 -> 13.11.0.59; revert: `pip install nvidia-cublas==13.1.1.3`; `pip check` now notes torch's pin). Desktop py314 (cupy 13.6.0) untested.
- **Results (scratch copy of the pre-join state, 7,826 PDF chunks, ThinkPad A1000):** lists/values/store/meta identical to the torch run in both py314 and the base python, torch never imported; wall 74.6 s vs 75.3 s; merge 2.5 s vs 2.4 s (about 1.05-1.15x at small sizes). With 2.4 GB held by another process the join completes (embedder small-batch mode; its vectors differ ~1e-3 cos from full-batch so lists differ slightly - embedder batch effect, not the merge).
- Test harness: `tf_join/runner.py` + `tf_join/compare.py` (scratch copies only; never touches real caches).

### Library state behind the torch-free join (recorded 2026-12-19, Fraser's request)
Status: built and checked on scratch copies only; **not yet tested on real new material** (Fraser will ingest more first, then click Refresh map on each machine).
- **ThinkPad py314:** `nvidia-cublas` 13.1.1.3 -> **13.11.0.59** (pip, 2026-12-19). torch 2.14.1 pins `cuda-toolkit==13.0.3` -> `nvidia-cublas==13.1.1.3`, so `pip check` now reports that pin as violated; torch's matmul still ran fine. **Revert:** `~/anaconda3/envs/py314/bin/python -m pip install nvidia-cublas==13.1.1.3` (pre-upgrade `pip freeze` was kept in /tmp only; the one pinned version is all that changed). cupy 14.2.0 (pip nvidia libs 13.x), system CUDA 13.5 (cuBLAS 13.10.0.20) via LD_LIBRARY_PATH/CUDA_HOME. Base anaconda python: cupy 13.6.0 on the system libs, no torch; works as-is.
- **The clash:** cupy 14 loads its pip `libcublasLt.so.13` (13.1) at import; `librust_matlib.so` links the system `libcublas.so.13` (13.10), which needs a matching Lt. Same soname -> the already-loaded old Lt wins -> `undefined symbol cublasLtZZZMatmulAlgoGetHeuristicForStream`. Any python mixing a pip-nvidia cupy with the engine can hit it; the fix is matching versions (or loading cupy's cuBLAS first, which also worked: engine TF32 GEMM error 0.0).
- **`rs_features()`** (rust_matlib, bit0 = TF32 flag): an older `librust_matlib.so` ignores flag 32 and would silently use the FP16 tensor-op path, so `merge_cuda` refuses it and `auto` falls back to torch. ThinkPad production lib rebuilt (features=1). **Desktop: `cd ~/machine_learning/tensor_core_engine_v5_4 && ./build_embedder.sh` still to run**; also check there that cupy (13.6.0 in py314) loads together with the engine.
- **Dropping torch from other paths (likely upgrades; not tested):** in corpus_map only `join.py` imports torch now, and only in the fallbacks (`embed_torch`, torch merge) - those can simply be deleted once the real joins have run clean for a while. Elsewhere, any torch use that needs cuBLAS alongside the engine will want the pip `nvidia-cublas` at or above the system cuBLAS (13.10+) or a cupy built against the same CUDA 13.x; and torch itself pins 13.1.1.3, so torch + new cuBLAS in one env stays a pin violation until a torch release moves its `cuda-toolkit` pin. The desktop (RTX 4060, sm_89) may need the same cublas bump if its py314 cupy is 14.x.
- **2026-12-19 21:03 UTC:** Fraser ran `build_embedder.sh` on the desktop. Only waiting for new material to ingest, then the real button click on each machine. (Desktop cupy/engine load-order check still unconfirmed until its first join.)

## tok.rs: `max_len == 0` guard — 2026-12-20 (found by the Rattle trial, see ~/machine_learning/rattle_lab/README.md)
`Tok::enc(text, max_len)` did `ids.truncate(max_len - 1)` on a usize: `max_len == 0` panicked in a debug build and wrapped in a release build (no truncation, EOS appended: an over-long list). Rattle's proof of the subtraction failed on exactly that goal. **Not a live bug:** every caller (embed `text` mode, tokcheck, join via the engine) passes 2048.
Fix (embed_engine_rs/src/tok.rs; backup `tok.rs.bak_maxlen0`): `max_len == 0` returns an empty list; `max_len == 1` returns only EOS (as before). 5 `#[test]`s added (0, 1, 2, never-longer-than-max_len for 0..39, 2048 unchanged); they read the Ollama GGUF blob (or `TOK_TEST_GGUF`) and say SKIPPED if it is missing. They run on the ThinkPad through the lab crate `rattle_lab/rs_ref` (`cargo test --release`; it includes the production tok.rs through `#[path]`), because the crate itself needs the cuda-oxide box to build.
Checks on the ThinkPad: 5/5 tests pass; tokenizer parity vs the Python oracle 3,016 texts (3,000 real chunks + 16 edge cases: `<eos>`/`<bos>`/`<pad>`, space runs, CRLF, emoji) 0 mismatches; `build_embedder.sh` rebuilt `embed` (smoke test OK; the previous binary is in /tmp/claude-1000/embed.before_maxlen until reboot).
**Desktop:** no rebuild needed for correctness (it passes 2048, so behaviour is identical); the new tok.rs arrives with Drive and is picked up by the next `./build_embedder.sh` whenever you run it.

## Range, size and stream fixes — 2026-12-27 (audit F1-F9, Kani survey S1-S17, re-run V1-V28 in ~/machine_learning/rust_verification_automation)
Backups: `*.bak_tcefix_20261227`. In-range inputs give bit-identical results (`test_regression_v53.py`); speed unchanged except `improved_matmul32`, which now measures its inputs first (+0.016 ms at 64, +7% at 512, +1% at 2048).
- **`rust_matlib/src/checks.rs` (new, no CUDA):** all size and scale arithmetic, so `rustc --test checks.rs` and Kani run on the real file. `embed_engine_rs/src/plan.rs` and `input.rs` do the same for the embedder.
- **Operand range (F1, V2, V16, S14):** f64 operands below 2^-100 or above f32's range are measured in f64, scaled, multiplied and scaled back. They used to give NaN, Inf or zeros with status 0 (first bad value: maximum < 2^-114). Exception: `batched_matmul_bias(_relu)` converts to f32 in Python and has no such guard.
- **Sizes (F6, F7, S9-S12, S15-S17, V17):** every entry point refuses null pointers, sizes above 2^31 - 1, products that wrap, k = 0 and overlapping results with code 4 before anything runs. A panic inside a call returns the new code 8 instead of ending the process.
- **Python wrapper (F2, F3):** inner sizes, `out=` (shape, type, layout), types, strides against buffer sizes, `power` < 2^31. `_default_lib` now prefers `$RUST_MATLIB_SO`, then this machine's `~/.cache/v54-matlib`, then the tree's build.
- **Streams:** `rs_map_tile` orders the caller's stream and the engine's own (F5: 4 of 4 runs on a busy non-blocking stream gave wrong lists). New engine buffers are cleared *before* use on another stream (N1, found while fixing: 11 of 24 first uses of `mlp_chain(stream=...)` gave wrong results). Workspaces are freed only when the GPU is idle (F4; `cuMemFree` waits by itself today, so no failure could be shown).
- **Memory cap (F9, V9, V10):** covers every engine buffer. `cublasSetMathMode` failures are reported (V15).
- **Embedder:** damaged or unsuitable model and input files end in one line and exit code 1 (S2-S8, V26-V28); three of them used to write wrong vectors with exit code 0. Batches are planned on padded lengths (S1), so grouping changes: vectors differ from the previous binary by less than two batch sizes of the old one differed (min cos 0.99995 vs 0.99991; one text per batch: identical).
- **Tests:** `test_limits.py` (15 cases; 13 fail on the old library; `range_special_values` and `workspace_growth` pass on both), `test_embedder.py [EMBED [OLD]]` (18 of its 21 checks fail on the old binary), `cargo test`-able unit tests in checks/plan/input/gguf/tok.
- `rs_features()` = 3 (bit 1 = these checks); `rs_version()` stays 5.
- **Desktop: run `./build_embedder.sh`.** Until then it works as before: the new wrapper runs with the old library.
- **Second round, same day** (automated survey of the fixed code, `reviews/tce54_fixed_2026-12-27/`, W1-W18): the bias functions compared only the total size of `b` (shape (3,4,6) passed for batch 2, k 6: silent wrong numbers), now every size; after a failure both streams are waited for; an unreadable `RUST_MATLIB_MAX_POOL_MB` ("4GB") says that no cap is set; `rs_lt_gemm` refuses flag 32; empty matrices and negative caps give a clear error; `build_embedder.sh` exits 1 (smoke test failed) or 2 (could not run).
- Kani on the real `checks.rs`, `plan.rs`, `input.rs`, `gguf.rs`: 34 properties proved.
- **Range inside one matrix** (seen when Vengeance ran the tests): the FP16 tiers scale by the largest element, so elements below about 1e-7 of it round to 0. Whether that shows in a small matrix depends on the GPU, because cuBLAS uses FP32 kernels for tiny sizes (A1000: up to 64; the 4060 already lost it at 4). Same before the fixes; use `tc_split` when small elements matter. `test_limits.py` no longer assumes one GPU's kernel or workspace choices; it needs a python with cupy (py314).
- **CUDA Fortran engine added:** source in `fortran_matlib/` (with the F1 range fix, see `F1_RANGE_FIX.md` there), `cuda_matlib.so`, `crt_gemm_kernels.so` and a prebuilt `librust_matlib.so` and `embed` in this folder, made by `./collect_binaries.sh`. `tensor_matrix_ops.py` is the Fortran wrapper; import it before cupy.
- **Benchmark results of 2026-12-27 14:03 in `results/v5.3_RTX4060` are void for Fortran:** for some hours `tensor_matrix_ops.py` was an adapter to the Rust engine, so both columns measured Rust. `benchmark_v5_4_core_ops.ipynb` now writes to `results/v5.4_RTX4060`.
