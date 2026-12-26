# CUDA learning

Learning CUDA by writing SGEMM (`C = alpha * A * B + beta * C`), starting from a naive kernel and speeding it up one step at a time.

GPU: NVIDIA GeForce RTX 4060 Laptop GPU

![GFLOPS vs matrix size, each version vs cuBLAS](results/gflops.png)

## Run the benchmark (WSL)

```
./bench.sh              # build, test and time every version, then redraw the chart
./bench.sh 02_tiled     # only the versions named
```

For each version this:

1. checks small, awkward sizes (tiny, not multiples of the tile size, alpha/beta) against a CPU reference
2. runs square sizes from 128 to 4096, checks each result against cuBLAS, and times both
3. saves `results/<version>.csv` and `results/cublas.csv`
4. redraws `results/gflops.png` from every CSV, and prints a summary at the largest size

`bench.sh` sets `LD_LIBRARY_PATH=/usr/lib/wsl/lib`. Without it, programs linked with cuBLAS fail under WSL with `no CUDA-capable device is detected`, because they load the Linux copy of `libcuda` instead of the WSL one.

## How the comparison with cuBLAS works

All of it is in `gemm/common.cuh`.

**Calling cuBLAS from row-major code.** cuBLAS expects column-major matrices, and this repo uses row-major. A row-major M x N matrix is the same memory as a column-major N x M matrix (its transpose), so row-major `C = A * B` is column-major `C^T = B^T * A^T`. `gemmCublas` swaps A with B and M with N:

```
cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N);
```

No transposes or copies are needed, and C comes out row-major.

**Same conditions for both.**

- both go through the same `GemmFn` signature and the same timing function
- same inputs, already on the GPU, with alpha = 1 and beta = 0
- only the kernel is timed, not copies between host and GPU
- CUDA events measure GPU time. One warm-up call runs right before each measurement (it absorbs lazy loading, cuBLAS setup and clock ramp-up), then the result is the average over about 200 ms of back-to-back runs (5 to 1000 runs)
- both are FP32: `cublasSgemm` in its default math mode does not use TF32 tensor cores
- GFLOPS = 2·M·N·K / time

**Correctness, in two layers.**

1. Small, awkward sizes are checked against a CPU reference, with tolerance 1e-4.
2. Every benchmark size is checked against cuBLAS, because the CPU would take minutes at 4096. The relative tolerance is 1e-3, because cuBLAS adds the terms in a different order. A size that fails is not timed.

C starts filled with NaN, so a skipped element, or reading C when beta = 0, fails the check. The kernel has already passed the CPU checks, so when it agrees with cuBLAS, that also confirms the cuBLAS call itself (the A/B swap and the leading dimensions).

**Limits.** Square sizes only, alpha = 1 and beta = 0 only, one laptop GPU whose clock moves with temperature and power, and each size runs my kernel first and cuBLAS second.

## Adding a version

Copy the last version, for example `gemm/01_naive.cu` to `gemm/02_tiled.cu`, then change three things:

1. the kernel
2. the launch function (grid, block, kernel launch, nothing else)
3. `main`: `return runAll("02_tiled", launchTiled);`

Testing, timing and saving results live in `gemm/common.cuh`, so every version is measured the same way. Run `./bench.sh 02_tiled` and its line appears on the chart.

## Results

GFLOPS for square matrices (M = N = K).

| Version | Idea | 1024 | 4096 | % of cuBLAS (4096) |
|---|---|---|---|---|
| cuBLAS | NVIDIA's library | 8,519 | 8,092 | 100% |
| 01_naive | one thread per element of C | 990 | 857 | 11% |
| 02_tiled | copy tiles of A and B to shared memory | 1,252 | 1,147 | 14% |

- At 128, every version takes about 11 to 18 µs, so launch overhead dominates, not math. Small sizes say little about a kernel.
- From 512 up, naive stays near 1,000 GFLOPS while cuBLAS reaches about 8,000. Naive reads a whole row of A and column of B from global memory for every element of C, and gets reuse only from the L1/L2 caches. cuBLAS uses shared memory tiling, register blocking and vectorized loads, which are the steps in the roadmap.
- Tiling is about 1.3x faster than naive from 1024 up. Every multiply-add still needs 2 loads from shared memory, which likely limits it now. Register tiling reduces those loads.

## Roadmap

- [x] `vector_add.cu`: first kernel
- [x] `01_naive`: one thread per element of C
- [x] benchmark harness, cuBLAS comparison and chart
- [x] `02_tiled`: shared memory tiling
- [ ] `03_1d_register`: each thread computes several elements
- [ ] `04_2d_register`: each thread computes a small square of C
- [ ] `05_vectorized`: `float4` loads
- [ ] `06_warp_tiling`
