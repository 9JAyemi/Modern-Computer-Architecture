#!/usr/bin/env bash
# Times every variant TRIALS times (default 5) and writes results/bench.csv:
#   variant,threads,trial,token,init,forward,free,total
# Each binary prints "Predicted next token ID: N" and a TIMING line; both are
# recorded so the CSV also shows that every variant still predicts 25135.
set -eu
cd "$(dirname "$0")/.."
TRIALS="${TRIALS:-5}"
OUT=results/bench.csv
mkdir -p results
echo "variant,threads,trial,token,init,forward,free,total" > "$OUT"

run() {  # run <variant> <threads>
  local v="$1" t="$2" i out tok
  for i in $(seq 1 "$TRIALS"); do
    out="$(OMP_NUM_THREADS=$t ./bin/$v)"
    tok="$(sed -n 's/^Predicted next token ID: //p' <<< "$out")"
    sed -n 's/^TIMING init=\([^ ]*\) forward=\([^ ]*\) free=\([^ ]*\) total=\([^ ]*\).*/\1,\2,\3,\4/p' <<< "$out" |
      sed "s/^/$v,$t,$i,$tok,/" >> "$OUT"
  done
  echo "done: $v threads=$t"
}

run gpt2_base 1
run base_O3 1
for v in opt_layout opt_batch opt_simd opt_rng gpt2_opt; do run "$v" 1; done
for t in 2 4 8; do run gpt2_opt "$t"; done
for v in loo_batch loo_simd loo_rng loo_huge; do run "$v" 8; done
echo "wrote $OUT"
