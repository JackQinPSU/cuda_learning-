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
| cuBLAS | NVIDIA's library | 8,321 | 8,165 | 100% |
| 01_naive | one thread per element of C | 990 | 857 | 10% |
| 02_tiled | copy tiles of A and B to shared memory | 1,252 | 1,147 | 14% |
| 03_1d_register | each thread computes several elements of C | 2,492 | 2,341 | 29% |
| 04_2d_register | each thread computes an 8 x 8 square of C | 3,159 | 3,468 | 42% |
| 05_padding | pad shared memory to avoid bank conflicts | 3,483 | 3,528 | 43% |
| 06_float4 | read shared memory 4 floats at a time | 3,583 | 3,659 | 45% |
| 07_warp_tiling | each warp computes a 32 x 64 block of C | 3,722 | 3,768 | 46% |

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

- The gain is real but small at large sizes, so shared memory reads are probably not the main limit there. The next suspect is loading A and B from global memory one float at a time, which is still untested (see [What limits it now](#what-limits-it-now)).
- Why 1024 gains so much more is still unknown.
- Below 1024 the noise is larger than the difference.

### Vectorized shared memory reads (06_float4)

Each thread reads `a_frag` and `b_frag` with `float4` loads, so 16 loads per k become 4. This needs two layout changes:

- `As` is transposed to `As[BK][BM]`, so the 8 values of `a_frag` are contiguous. It no longer needs padding.
- `float4` needs 16-byte alignment, so the padding of `Bs` grows from 1 to 4 floats every 32: `col + col / 32 * 4`.

Global memory is still read one float at a time: a row starts at `r * K`, which is not 16-byte aligned when K is not a multiple of 4.

Measured with `compare.sh`, 5 rounds (GFLOPS, mean and standard deviation):

| Size | 05_padding | 06_float4 | Speedup |
|---|---|---|---|
| 512 | 1,739 ± 5.7% | 2,063 ± 0.0% | +18.9% |
| 1024 | 3,553 ± 0.4% | 3,575 ± 0.7% | +0.6% (unclear) |
| 1536 | 4,603 ± 0.3% | 5,287 ± 0.2% | +14.9% |
| 2048 | 3,967 ± 0.3% | 4,320 ± 0.7% | +8.9% |
| 3072 | 3,457 ± 0.1% | 3,646 ± 0.1% | +5.5% |
| 4096 | 3,538 ± 0.1% | 3,700 ± 0.1% | +4.6% |

Why 1024 gains almost nothing is still unknown.

### Warp tiling (07_warp_tiling)

Only the mapping from thread to position in C changes. The loading, the outer product and the write back are the same as in 06.

| | Threads in a warp | C area per warp | Different floats per k |
|---|---|---|---|
| 06 | 2 x 16 | 16 x 128 | 16 + 128 = 144 |
| 07 | 4 x 8 | 32 x 64 | 32 + 64 = 96 |

`thread_row` and `thread_col` are now the start of the warp in the block plus the position of the thread in the warp:

```
thread_row = (warp / (BN / WN)) * WM + (lane / (WN / TN)) * TM
thread_col = (warp % (BN / WN)) * WN + (lane % (WN / TN)) * TN
```

Measured with `compare.sh`, 5 rounds (GFLOPS, mean and standard deviation):

| Size | 06_float4 | 07_warp_tiling | Speedup |
|---|---|---|---|
| 512 | 2,047 ± 1.7% | 2,083 ± 0.1% | +1.8% |
| 1024 | 3,560 ± 1.8% | 3,680 ± 1.3% | +3.4% |
| 1536 | 5,300 ± 0.2% | 5,446 ± 0.1% | +2.8% |
| 2048 | 4,366 ± 0.4% | 4,349 ± 0.8% | -0.4% (unclear) |
| 3072 | 3,665 ± 0.1% | 3,721 ± 0.1% | +1.5% |
| 4096 | 3,682 ± 0.9% | 3,768 ± 0.0% | +2.4% |

- A third less distinct data per k gains only 1.5% to 2.4% at 3072 and 4096.
- At 1024 the speedup ranged from +0.1% to +7.0% between rounds, so its size is uncertain.

### What limits it now

07 reaches 60% of cuBLAS at 1536, but only 46% at 4096. These explanations come from counting operations in the code, not from a profiler:

- **Global memory, at large sizes.** For every 8 values of k, a block reads 8 KB of A and B and does about 262K floating point operations, or 32 FLOP per byte. At 256 GB/s of memory bandwidth that caps the kernel near 8,200 GFLOPS if nothing hits the L2 cache. The drop after 1536 fits this, since larger matrices no longer fit in the cache.
- **Loading and computing take turns.** Every 8 values of k, all threads load, wait at `__syncthreads()`, compute, and wait again. Little is computed while data is loading.
- **Shared memory reads, probably not the main limit at large sizes.** 05 cut the read passes to a third and 07 cut the distinct data by a third, and each gained only about 2% at 4096.
- **Idle SMs, at small sizes.** A 512 matrix is only 16 blocks, and this GPU has 24 SMs.

## Roadmap

- [x] `vector_add.cu`: first kernel
- [x] `01_naive`: one thread per element of C
- [x] benchmark harness, cuBLAS comparison and chart
- [x] `02_tiled`: shared memory tiling
- [x] `03_1d_register`: each thread computes several elements
- [x] `04_2d_register`: each thread computes a small square of C
- [x] `05_padding`: pad shared memory to avoid bank conflicts
- [x] `compare.sh`: repeated runs with mean and spread
- [x] `06_float4`: `float4` reads from shared memory
- [x] `07_warp_tiling`: a squarer block of C per warp, so it needs less distinct data
- [ ] larger `BK`: fewer syncs per multiply-add
- [ ] double buffering: load the next tiles while computing on the current ones
- [ ] `float4` loads from global memory, with a fallback when K or N is not a multiple of 4
- [ ] profile with Nsight Compute to check the explanations above
