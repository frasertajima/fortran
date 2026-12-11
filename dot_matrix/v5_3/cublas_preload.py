"""Preload the system CUDA 13 cuBLAS/cuBLASLt before CuPy imports its own.

Root cause (see tensor_core_engine_rust/RESULTS.md): the py314 conda env bundles
an older libcublasLt.so.13 (v13.1.0.3, from an nvidia-cu13 pip wheel). `import
cupy` loads it first with global visibility, so it shadows the newer system one
for every later dlopen sharing that SONAME -- including cuda_matlib.so's and
librust_matlib.so's dependency chains -- which then fail to load with
"undefined symbol: cublasLtZZZMatmulAlgoGetHeuristicForStream".

Fix: dlopen the newer system libraries with RTLD_GLOBAL *before* importing cupy.

The directory is resolved, not hardcoded. When VS Code (and so a notebook
kernel it starts) runs inside the `fedora` distrobox, the container's own
/usr/local carries only CUDA 12.9 and the host toolkit is passed through
read-only at /run/host/usr/local -- so a hardcoded /usr/local/cuda-13.4 dies
there with "cannot open shared object file" even though the host has it.
"""
import ctypes
import glob
import os

_PREFIXES = ("", "/run/host")
_SONAMES = ("libcublasLt.so.13", "libcublas.so.13")


def find_cublas_dir():
    """Return the newest CUDA 13 lib64 that actually contains libcublasLt.so.13.

    $RUST_MATLIB_CUBLAS_DIR overrides the search entirely.
    """
    override = os.environ.get("RUST_MATLIB_CUBLAS_DIR")
    if override:
        return override

    cands = []
    for prefix in _PREFIXES:
        cands += glob.glob(f"{prefix}/usr/local/cuda-13.*/lib64")
    cands = [d for d in cands if os.path.exists(os.path.join(d, _SONAMES[0]))]
    if not cands:
        raise RuntimeError(
            "no CUDA 13 lib64 containing libcublasLt.so.13 found under "
            "/usr/local or /run/host/usr/local -- set RUST_MATLIB_CUBLAS_DIR "
            "to the lib64 holding it"
        )

    def _rank(d):
        ver = tuple(int(x) for x in d.split("cuda-")[1].split("/")[0].split("."))
        # On the host both /usr/local and /run/host/usr/local resolve to the
        # same ostree files; prefer the direct path so the printed dir matches
        # what the user sees. Inside the container only /run/host exists.
        return (ver, 0 if d.startswith("/run/host") else 1)

    return sorted(cands, key=_rank)[-1]


def preload_system_cublas(quiet=False):
    """dlopen system cuBLAS/cuBLASLt RTLD_GLOBAL. Returns the directory used.

    Must run before `import cupy` to have any effect; harmless afterwards.
    """
    lib_dir = find_cublas_dir()
    for soname in _SONAMES:
        ctypes.CDLL(os.path.join(lib_dir, soname), mode=ctypes.RTLD_GLOBAL)
    # Let rust_matrix_ops (and any subprocess) reuse the same resolution.
    os.environ["RUST_MATLIB_CUBLAS_DIR"] = lib_dir
    if not quiet:
        print(f"preloaded system cuBLAS from {lib_dir}")
    return lib_dir
