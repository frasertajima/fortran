# Tensor Core Engine v5.4 (torch-free)
Plan: PLAN_v5.4.md. Start from the v5.3 crate copy in `rust_matlib/` (built with cuda-oxide in the `fedora43-oxide` distrobox, see ../fortran/.../tensor_core_engine_v5/tensor_core_engine_rust/BUILDING.md); model crate goes in `embed_engine_rs/`.
cuDNN 9.29 (CUDA 13): `export CUDNN_HOME=$HOME/cudnn-linux-x86_64-9.29.0.40_cuda13-archive` (lib/, include/); add `$CUDNN_HOME/lib` to LD_LIBRARY_PATH.

Import `tensor_matrix_ops` or `rust_matrix_ops` before cupy. The Rust CRT tier of v5.3 is not part of the v5.4 Rust engine.


