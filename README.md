# CUDA learning

Learning CUDA by writing SGEMM (`C = alpha * A * B + beta * C`), starting from a naive kernel and speeding it up one step at a time.

GPU: NVIDIA GeForce RTX 4060 Laptop GPU

## Build and run (WSL)

```
mkdir -p bin
nvcc gemm/01_naive.cu -o bin/01_naive
./bin/01_naive
```

Each program checks its result against a CPU version and prints `PASS` or `FAIL`, with the time and GFLOPS for each test.

## Results

Measured at M = N = K = 512, averaged over 10 runs.

| Version | Idea | Time (ms) | GFLOPS | % of cuBLAS |
|---|---|---|---|---|
| 01_naive | one thread per element of C | | | |

## Roadmap

- [x] `vector_add.cu`: first kernel
- [x] `01_naive`: one thread per element of C
- [ ] `00_cublas`: NVIDIA's library, the target to beat
- [ ] `02_tiled`: shared memory tiling
- [ ] `03_1d_register`: each thread computes several elements
- [ ] `04_2d_register`: each thread computes a small square of C
- [ ] `05_vectorized`: `float4` loads
- [ ] `06_warp_tiling`
