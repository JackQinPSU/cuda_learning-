# CUDA learning

Learning CUDA by writing SGEMM (`C = alpha * A * B + beta * C`), starting from a naive kernel and speeding it up one step at a time.

GPU: NVIDIA GeForce RTX 4060 Laptop GPU

## Build and run (WSL)

```
mkdir -p bin
nvcc gemm/01_naive.cu -o bin/01_naive -lcublas
./bin/01_naive
```

Each program checks its result against a CPU version and prints `PASS` or `FAIL`, with GFLOPS for the kernel and for cuBLAS on the same inputs.

If it fails with `no CUDA-capable device is detected` under WSL, run `export LD_LIBRARY_PATH=/usr/lib/wsl/lib` first, so the WSL copy of `libcuda` is used instead of the Linux one.

## Results

Square matrices (M = N = K), averaged over 10 runs.

| Version | Idea | GFLOPS (512) | GFLOPS (2048) | % of cuBLAS (2048) |
|---|---|---|---|---|
| cuBLAS | NVIDIA's library | 6054 | 9588 | 100% |
| 01_naive | one thread per element of C | 760 | 415 | 4% |

## Roadmap

- [x] `vector_add.cu`: first kernel
- [x] `01_naive`: one thread per element of C
- [x] cuBLAS comparison, built into each version
- [ ] `02_tiled`: shared memory tiling
- [ ] `03_1d_register`: each thread computes several elements
- [ ] `04_2d_register`: each thread computes a small square of C
- [ ] `05_vectorized`: `float4` loads
- [ ] `06_warp_tiling`
