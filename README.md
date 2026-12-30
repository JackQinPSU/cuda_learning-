# CUDA learning

Matrix multiply (SGEMM) in CUDA, from a naive kernel towards cuBLAS, one idea at a time. GPU: RTX 4060 Laptop.

![GFLOPS vs matrix size, each version vs cuBLAS](results/gflops.png)

## Results at 4096 x 4096

| Version | Idea | GFLOPS | Gain over previous | % of cuBLAS |
|---|---|---|---|---|
| 01_naive | one thread per element of C | 857 | | 11% |
| 02_tiled | copy tiles to shared memory | 1,147 | +34% | 14% |
| 03_1d_register | each thread computes several elements | 2,341 | +104% | 29% |
| 04_2d_register | each thread computes an 8 x 8 square | 3,468 | +48% | 43% |
| 05_padding | pad shared memory against bank conflicts | 3,528 | +2.1% | 44% |
| 06_float4 | read shared memory 4 floats at a time | 3,659 | +4.6% | 45% |
| 07_warp_tiling | squarer block of C per warp | 3,768 | +2.4% | 47% |
| 08_bk16 | `BK` 8 -> 16, half the syncs | 3,835 | +2.2% | 48% |
| cuBLAS | NVIDIA's library | 8,058 | | 100% |

Gains from 05 on are 5-round averages from `compare.sh`. The rest are single runs.

## Why it is still at half of cuBLAS

Nsight Compute on 08 at 4096:

![GPU utilization and warp states](results/profile.png)

- **The limit is latency, not bandwidth.** Half of a warp's time goes to waiting for A and B.
- **That is why 05 to 08 gained little.** They improved shared memory and syncs, which are only 7% and 3% of the time.
- **Few warps can fill the gaps.** At 107 registers per thread, only 2 blocks fit on an SM.
- **Larger matrices wait longer.** The L2 hit rate drops from 93% at 1536 to 65% at 4096.

## Next

- [ ] **Double buffering**: load the next tiles while computing the current ones
- [ ] **Pad `As`**: writing it has a 16-way bank conflict, 37% of all shared memory passes are extra
- [ ] **`float4` loads from global memory**

## Warp tiling in one picture

![Area of C covered by one warp in 06 and 07](results/warp_tiling.png)

## Run it (WSL)

```
./bench.sh                               # test and time every version, redraw the chart
./bench.sh 08_bk16                       # only one version
./compare.sh 07_warp_tiling 08_bk16      # 5 alternating rounds, for small differences
python3 plot_readme.py                   # redraw the other two figures
```

Every result is checked against a CPU reference (small sizes) and cuBLAS (benchmark sizes). Only GPU kernel time is measured.

To add a version, copy the last `gemm/*.cu`, then change the kernel and the name in `runAll("...")`.

If you see `no CUDA-capable device is detected`: `export LD_LIBRARY_PATH=/usr/lib/wsl/lib`. The scripts already do this.
