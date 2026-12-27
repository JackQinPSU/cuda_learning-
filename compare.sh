#!/usr/bin/env bash
# Run versions several times, taking turns, and report mean, spread and speedup.
#   ./compare.sh 04_2d_register 05_padding        5 rounds
#   ROUNDS=10 ./compare.sh 04_2d_register 05_padding
# The first version is the baseline. Files in results/ are not touched.
set -e
cd "$(dirname "$0")"
root=$PWD
rounds=${ROUNDS:-5}
[ $# -ge 2 ] || { echo "usage: [ROUNDS=5] $0 baseline version..."; exit 1; }

if [ -d /usr/lib/wsl/lib ]; then
    export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi

# build in parallel, but only ever run one program on the GPU at a time
mkdir -p bin
pids=()
for v in "$@"; do
    nvcc -O3 -arch=sm_89 "gemm/$v.cu" -o "bin/$v" -lcublas & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

tmp=$(mktemp -d)          # the programs write results/*.csv here instead
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"

fwd=("$@"); rev=()
for v in "$@"; do rev=("$v" "${rev[@]}"); done

for ((r = 1; r <= rounds; r++)); do
    # flip the order every round, so heat and clock drift hit all versions equally
    if ((r % 2)); then order=("${fwd[@]}"); else order=("${rev[@]}"); fi
    echo "round $r/$rounds: ${order[*]}"
    for v in "${order[@]}"; do
        "$root/bin/$v" > log.txt || { cat log.txt; exit 1; }
        tail -n +2 "results/$v.csv" | sed "s/^/$r,/" >> all.csv
    done
done

python3 - "$@" <<'PY'
import csv, statistics as st, sys
base, *others = sys.argv[1:]
d = {}
for r, v, n, ms, g in csv.reader(open("all.csv")):
    d.setdefault((v, int(n)), {})[r] = float(g)
sizes = sorted({n for _, n in d})

def cell(v, n):
    x = list(d[v, n].values())
    sd = st.stdev(x) if len(x) > 1 else 0
    return f"{st.mean(x):8.0f} +-{100 * sd / st.mean(x):4.1f}%"

print(f"\nGFLOPS: mean +- standard deviation, baseline {base}")
for v in others:
    print(f"\n{v} vs {base}")
    print(f"{'size':>6}{'baseline':>18}{'new':>18}{'speedup':>10}   per-round range")
    for n in sizes:
        # compare within each round, then average
        p = [100 * (d[v, n][r] / d[base, n][r] - 1) for r in d[base, n]]
        same = min(p) > 0 or max(p) < 0
        print(f"{n:>6}{cell(base, n):>18}{cell(v, n):>18}{st.mean(p):>+9.1f}%"
              f"   {min(p):+.1f}% .. {max(p):+.1f}%{'' if same else '  (unclear)'}")
PY
