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

Timing uses CUDA events, with a warm-up right before each measurement, averaged over about 200 ms of repeated runs.

`bench.sh` sets `LD_LIBRARY_PATH=/usr/lib/wsl/lib`. Without it, programs linked with cuBLAS fail under WSL with `no CUDA-capable device is detected`, because they load the Linux copy of `libcuda` instead of the WSL one.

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
| cuBLAS | NVIDIA's library | 8,647 | 8,042 | 100% |
| 01_naive | one thread per element of C | 990 | 857 | 11% |

## Roadmap

- [x] `vector_add.cu`: first kernel
- [x] `01_naive`: one thread per element of C
- [x] benchmark harness, cuBLAS comparison and chart
- [ ] `02_tiled`: shared memory tiling
- [ ] `03_1d_register`: each thread computes several elements
- [ ] `04_2d_register`: each thread computes a small square of C
- [ ] `05_vectorized`: `float4` loads
- [ ] `06_warp_tiling`
