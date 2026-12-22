#!/usr/bin/env bash
# Build and benchmark GEMM versions, then redraw the chart.
#   ./bench.sh               every gemm/*.cu
#   ./bench.sh 02_tiled      only the versions named
set -e
cd "$(dirname "$0")"

# under WSL, use the WSL libcuda, not the Linux driver one (see README)
if [ -d /usr/lib/wsl/lib ]; then
    export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi

mkdir -p bin results

if [ $# -gt 0 ]; then
    names="$*"
else
    names=$(for f in gemm/*.cu; do basename "$f" .cu; done)
fi

for name in $names; do
    echo "=================== $name"
    # sm_89 = Ada (RTX 40 series); change it if you move to another GPU
    nvcc -O3 -arch=sm_89 "gemm/$name.cu" -o "bin/$name" -lcublas
    "./bin/$name"
    echo
done

python3 plot.py
