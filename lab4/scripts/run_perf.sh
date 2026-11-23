#!/usr/bin/env bash
# Collects Top-down (toplev.py) and wall-clock data for matmul (Lab 1, naive)
# and matmul_thread. Must run inside a Slurm job on the ece5755 node with 8
# cores (perf counters are not available on the login node), e.g.:
#   srun -p ece5755 -n 1 -c 8 --mem=2g --time=00:05:00 ./scripts/run_perf.sh toplev
#   srun -p ece5755 -n 1 -c 8 --mem=2g --time=00:05:00 ./scripts/run_perf.sh time
# TRIAL (default 1) numbers the repeated measurement; output files are
# perf_results/{toplev,time}_<variant>_size<N>_t<TRIAL>.txt.
#
# Core selection: Slurm gives this job 8 CPUs whose ids are not contiguous
# (e.g. 0,2,4,...,14) and whose core ids are scattered (cpu2 = S0-C10, ...).
# For a run that uses T threads the program is pinned with taskset to the
# first T allocated CPUs, and toplev's --core mask is built from sysfs so that
# it counts exactly those cores and nothing else.
set -u
cd "$(dirname "$0")/.."
MODE="$1"
TRIAL="${TRIAL:-1}"
LEVEL="${LEVEL:-2}"
OPT="${OPT:--O0}"
OUT=perf_results
BIN=bin
TOPLEV=/classes/ece5755/pmu-tools/toplev.py
mkdir -p "$OUT" "$BIN"

# CPUs this job is allowed to run on, as an array
IFS=, read -r -a CPUS <<< "$(taskset -pc $$ | sed 's/.*: //' | python3 -c '
import sys
out = []
for part in sys.stdin.read().strip().split(","):
    a, _, b = part.partition("-")
    out += range(int(a), int(b or a) + 1)
print(",".join(map(str, out)))')"

# cpu_list N  -> "c0,c1,..." (first N allocated CPUs)
cpu_list() { local IFS=,; echo "${CPUS[*]:0:$1}"; }
# core_mask N -> "S0-C0,S0-C10,..." toplev --core mask for the first N CPUs
core_mask() {
  local m="" c
  for c in "${CPUS[@]:0:$1}"; do
    m+="S$(cat /sys/devices/system/cpu/cpu$c/topology/physical_package_id)-C$(cat /sys/devices/system/cpu/cpu$c/topology/core_id),"
  done
  echo "${m%,}"
}

# Binaries are built once (BUILD=1, or when missing) and then reused by every
# job. Rebuilding between jobs is avoided on purpose: any edit to a driver's
# main() shifts the hot loops' code alignment, which can change performance
# (seen in Lab 2), so all trials must run the exact same binaries. Their
# checksums are logged so this can be verified.
FLAGS="-I. -lpthread $OPT"
if [ "${BUILD:-0}" = 1 ] || [ ! -x $BIN/naive ] || [ ! -x $BIN/thread8 ]; then
  gcc -o $BIN/naive    perf/matmul_naive.c  kernel/matrix_ops.c $FLAGS
  for t in 1 2 4 8; do
    gcc -o $BIN/thread$t perf/matmul_thread.c kernel/matrix_ops.c $FLAGS -DMATMUL_NUM_THREADS=$t
  done
  echo "built binaries"
fi
md5sum $BIN/naive $BIN/thread{1,2,4,8} | sed 's/^/md5 /'

# Repetitions per size so that the matmul calls dominate the program runtime.
# Both variants use the same reps so they do identical work.
reps_for() { case "$1" in 256) echo 100 ;; 512) echo 20 ;; 1024) echo 3 ;; *) echo 1 ;; esac; }

# variant:threads:sizes
RUNS=(
  "naive:1:${SIZES:-256 1024 2048}"
  "thread8:8:${SIZES:-256 1024 2048}"
  "thread1:1:${SWEEP_SIZES:-1024}"
  "thread2:2:${SWEEP_SIZES:-1024}"
  "thread4:4:${SWEEP_SIZES:-1024}"
)

echo "allocated cpus: $(cpu_list ${#CPUS[@]}) -> $(core_mask ${#CPUS[@]})"
for r in "${RUNS[@]}"; do
  IFS=: read -r name nthr sizes <<< "$r"
  cpus=$(cpu_list "$nthr"); mask=$(core_mask "$nthr")
  for size in $sizes; do
    reps=$(reps_for "$size")
    tag="${name}_size${size}_t${TRIAL}"
    if [ "$MODE" = toplev ]; then
      python3 "$TOPLEV" --core "$mask" -l"$LEVEL" -v --no-desc --force-cpu spr \
          taskset -c "$cpus" "$BIN/$name" "$size" "$reps" > "$OUT/toplev_${tag}.txt" 2>&1
      echo "toplev $tag cpus=$cpus core=$mask reps=$reps"
    else
      { /usr/bin/time -f "real %e user %U sys %S" taskset -c "$cpus" "$BIN/$name" "$size" "$reps" >/dev/null; } \
          2> "$OUT/time_${tag}.txt"
      echo "time $tag cpus=$cpus reps=$reps $(cat "$OUT/time_${tag}.txt")"
    fi
  done
done
