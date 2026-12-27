#!/usr/bin/env bash
# Wrapper for running any script that uses cuda_matlib.so alongside CuPy.
#
# Root cause: the py314 conda env bundles its own libcublasLt.so.13 (v13.1.0.3,
# from an nvidia-cu13 pip wheel) under ~/anaconda3/envs/py314/lib/. It's older
# than the system CUDA 13.4 toolkit's libcublasLt.so.13 (v13.8.0.4) and is
# missing symbols (e.g. cublasLtZZZMatmulAlgoGetHeuristicForStream) that the
# system libcublas.so.13 needs. `import cupy` loads the old one first with
# global visibility, so it silently shadows the newer system one for every
# later dlopen sharing that SONAME — including cuda_matlib.so's own
# dependency chain — causing an "undefined symbol" load failure.
#
# Fix: force the correct (system, newer) libcublas/libcublasLt to be the
# first ones loaded, via LD_PRELOAD, regardless of import order.
#
# Usage:
#   ./run_with_system_cublas.sh python3 smoke_test_v51.py
#   ./run_with_system_cublas.sh python3 -m pytest test/

# Not hardcoded: when running inside the `fedora` distrobox the container's own
# /usr/local has only CUDA 12.9 and the host toolkit is mounted read-only under
# /run/host. Pick the newest CUDA 13 lib64 that actually has libcublasLt.so.13,
# preferring the direct path over the /run/host view of the same files.
CUDA_LIB="${RUST_MATLIB_CUBLAS_DIR:-}"
if [[ -z "$CUDA_LIB" ]]; then
  for d in $(ls -d /usr/local/cuda-13.*/lib64 /run/host/usr/local/cuda-13.*/lib64 \
             2>/dev/null | sort -t- -k2 -Vr); do
    if [[ -e "$d/libcublasLt.so.13" ]]; then CUDA_LIB="$d"; break; fi
  done
fi
if [[ -z "$CUDA_LIB" ]]; then
  echo "run_with_system_cublas.sh: no CUDA 13 lib64 with libcublasLt.so.13 found" >&2
  echo "  set RUST_MATLIB_CUBLAS_DIR to the lib64 holding it" >&2
  exit 1
fi
export LD_PRELOAD="${CUDA_LIB}/libcublasLt.so.13:${CUDA_LIB}/libcublas.so.13${LD_PRELOAD:+:$LD_PRELOAD}"
exec "$@"
