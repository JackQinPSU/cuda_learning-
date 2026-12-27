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

## Compare versions over several rounds (WSL)

```
./compare.sh 04_2d_register 05_padding              # 5 rounds, the first version is the baseline
ROUNDS=10 ./compare.sh 04_2d_register 05_padding    # more rounds
```

`bench.sh` runs each program once, so it cannot tell a 2% gain from noise. `compare.sh` runs the programs in turns, flips the order every round so heat and clock drift hit them equally, and reports mean, standard deviation and the speedup within each round. `(unclear)` means the rounds disagree on which version is faster. It does not touch `results/`.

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
| cuBLAS | NVIDIA's library | 8,182 | 8,485 | 100% |
| 01_naive | one thread per element of C | 990 | 857 | 10% |
| 02_tiled | copy tiles of A and B to shared memory | 1,252 | 1,147 | 14% |
| 03_1d_register | each thread computes several elements of C | 2,492 | 2,341 | 28% |
| 04_2d_register | each thread computes an 8 x 8 square of C | 3,159 | 3,468 | 41% |
| 05_padding | pad shared memory to avoid bank conflicts | 3,483 | 3,528 | 42% |

- At 128, 01 and 02 take about 12 µs, mostly launch overhead. 03 to 05 take about 50 µs: one block covers 128 x 128 of C, so the whole matrix is a single block on a single SM and the rest of the GPU sits idle. Small sizes say little about a kernel.
- From 512 up, naive stays near 1,000 GFLOPS while cuBLAS reaches about 8,000. Naive reads a whole row of A and column of B from global memory for every element of C, and gets reuse only from the L1/L2 caches.
- Tiling is about 1.3x faster than naive from 1024 up, but every multiply-add still needs 2 loads from shared memory.
- Register tiling cuts those loads. With an 8 x 8 square per thread, 16 loads feed 64 multiply-adds. At 4096, 04 is 3.0x faster than 02.
- Padding removes the bank conflicts, but gains only about 2% at 4096 (details below).

### Bank conflicts (05_padding)

Shared memory has 32 banks, each 4 bytes wide: `bank = word address % 32`. When threads of one warp read different addresses in the same bank, the reads are serialized. Reading the same address is a broadcast and costs nothing extra.

In 04, one warp is 2 rows x 16 columns of threads:

| Array | Conflict in 04 | Why | Fix in 05 |
|---|---|---|---|
| `As[128][8]` | 2-way | the two thread rows are 8 * 8 = 64 words apart | `As[BM][BK + 1]` |
| `Bs[8][128]` | 4-way | 16 addresses, 8 words apart, land on only 4 banks | one empty slot every 32 floats: `col + col / 32` |

Padding only the end of each row of B would not help, because the conflict is inside a single row.

By this count, the shared memory reads per warp for each k drop from 8 * 2 + 8 * 4 = 48 passes to 8 + 8 = 16. Measured with `compare.sh`, 5 rounds (GFLOPS, mean and standard deviation):

| Size | 04_2d_register | 05_padding | Speedup |
|---|---|---|---|
| 1024 | 3,140 ± 1.0% | 3,548 ± 0.3% | +13.0% |
| 1536 | 4,559 ± 0.5% | 4,615 ± 0.4% | +1.2% (unclear) |
| 2048 | 3,930 ± 0.2% | 3,982 ± 0.1% | +1.3% |
| 3072 | 3,403 ± 0.1% | 3,459 ± 0.2% | +1.6% |
| 4096 | 3,459 ± 0.1% | 3,534 ± 0.1% | +2.1% |

- The gain is real but small at large sizes, so shared memory reads are probably not the main limit there. The next suspect is loading A and B from global memory one float at a time, which `06_vectorized` will test.
- Why 1024 gains so much more is still unknown.
- Below 1024 the noise is larger than the difference.

## Roadmap

- [x] `vector_add.cu`: first kernel
- [x] `01_naive`: one thread per element of C
- [x] benchmark harness, cuBLAS comparison and chart
- [x] `02_tiled`: shared memory tiling
- [x] `03_1d_register`: each thread computes several elements
- [x] `04_2d_register`: each thread computes a small square of C
- [x] `05_padding`: pad shared memory to avoid bank conflicts
- [x] `compare.sh`: repeated runs with mean and spread
- [ ] `06_vectorized`: `float4` loads
- [ ] `07_warp_tiling`: a squarer block of C per warp, so it needs less distinct data
