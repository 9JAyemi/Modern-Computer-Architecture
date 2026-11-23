#!/usr/bin/env bash
# False-sharing side experiment (perf/false_sharing.c): row-block vs.
# column-cyclic partitioning of C, 8 threads on the 8 allocated cores.
#   srun -p ece5755 -n 1 -c 8 --mem=2g --time=00:05:00 ./scripts/run_false_sharing.sh
set -u
cd "$(dirname "$0")/.."
OUT=perf_results; mkdir -p "$OUT" bin
TRIAL="${TRIAL:-1}"; SIZE="${SIZE:-1024}"
TOPLEV=/classes/ece5755/pmu-tools/toplev.py
CPUS=$(taskset -pc $$ | sed 's/.*: //')
MASK=$(for c in $(echo "$CPUS" | tr , ' '); do
  printf 'S%s-C%s,' "$(cat /sys/devices/system/cpu/cpu$c/topology/physical_package_id)" \
                    "$(cat /sys/devices/system/cpu/cpu$c/topology/core_id)"; done | sed 's/,$//')
gcc -O0 -o bin/false_sharing perf/false_sharing.c -lpthread
for mode in 0 1; do
  name=$([ $mode = 0 ] && echo rowblock || echo colcyclic)
  tag="fs_${name}_size${SIZE}_t${TRIAL}"
  { /usr/bin/time -f "real %e user %U sys %S" taskset -c "$CPUS" bin/false_sharing "$SIZE" $mode 8 >/dev/null; } 2> "$OUT/time_$tag.txt"
  echo "time $tag $(cat "$OUT/time_$tag.txt")"
  python3 "$TOPLEV" --core "$MASK" -l3 -v --no-desc --force-cpu spr \
      taskset -c "$CPUS" bin/false_sharing "$SIZE" $mode 8 > "$OUT/toplev_$tag.txt" 2>&1
  echo "toplev $tag"
done
