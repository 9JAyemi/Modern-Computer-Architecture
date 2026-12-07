#!/usr/bin/env bash
# Profiles the baseline and the optimized build. Hardware PMU counters are not
# available on ecelinux (perf_event_paranoid=2, no PMU in the VM), so this uses
#   gprof       time per function (sampling, -pg instrumentation)
#   gcov        call / line execution counts
#   cachegrind  simulated L1/LL cache behaviour
#   perf        software cpu-clock sampling (works without PMU access)
# Outputs go to results/.
set -eu
cd "$(dirname "$0")/.."
R=results
P=bin/prof
mkdir -p "$R" "$P"
OPT="-O3 -march=native -fopenmp -ffp-contract=off"

echo "== gprof"
gcc -pg gpt2.c -o $P/base_pg -lm
(cd $P && ./base_pg > /dev/null && gprof -b base_pg gmon.out > ../../$R/gprof_base.txt)
gcc -pg $OPT gpt2_opt.c -o $P/opt_pg -lm
(cd $P && OMP_NUM_THREADS=1 ./opt_pg > /dev/null && gprof -b opt_pg gmon.out > ../../$R/gprof_opt.txt)

echo "== gcov"
rm -rf $P/gcov && mkdir -p $P/gcov && cp gpt2.c $P/gcov/
(cd $P/gcov && gcc --coverage gpt2.c -o base_cov -lm && ./base_cov > /dev/null &&
  gcov -f gpt2.c > ../../../$R/gcov_base_summary.txt && cp gpt2.c.gcov ../../../$R/gcov_base.gcov)

echo "== cachegrind (baseline, takes a few minutes)"
# -O0 baseline, exactly as timed. Slow, so reuse an earlier run unless FORCE=1.
if [ "${FORCE:-0}" = 1 ] || [ ! -s $P/cg_base.out ]; then
  valgrind --tool=cachegrind --cache-sim=yes --cachegrind-out-file=$P/cg_base.out \
    bin/gpt2_base > /dev/null 2> $R/cachegrind_base_summary.txt
fi
cg_annotate $P/cg_base.out > $R/cachegrind_base.txt
# Valgrind 3.22 cannot decode AVX-512, so the optimized dataflow is profiled
# with the portable kernel (-DSCALAR) built for AVX2 (-march=haswell; GCC 8 has no x86-64-v3); its memory access pattern
# (batched tokens, contiguous weights) is the same as the AVX-512 build.
gcc -O3 -march=haswell -fopenmp -ffp-contract=off -DSCALAR gpt2_opt.c -o $P/opt_cg -lm
OMP_NUM_THREADS=1 valgrind --tool=cachegrind --cache-sim=yes --cachegrind-out-file=$P/cg_opt.out \
  $P/opt_cg > /dev/null 2> $R/cachegrind_opt_summary.txt
cg_annotate $P/cg_opt.out > $R/cachegrind_opt.txt

echo "== perf (cpu-clock sampling)"
perf record -q -e cpu-clock:u -F 4999 -o $P/perf_base.data bin/gpt2_base > /dev/null 2>&1
perf report -i $P/perf_base.data --stdio --sort symbol 2>/dev/null | grep -v '^$' | head -30 > $R/perf_base.txt
OMP_NUM_THREADS=8 perf record -q -e cpu-clock:u -F 4999 -o $P/perf_opt.data bin/gpt2_opt > /dev/null 2>&1
perf report -i $P/perf_opt.data --stdio --sort symbol 2>/dev/null | grep -v '^$' | head -30 > $R/perf_opt.txt
perf report -i $P/perf_opt.data --stdio --sort dso 2>/dev/null | grep "%" > $R/perf_opt_dso.txt

echo "== init bit-exactness"
bin/gpt2_verify | grep -E 'Predicted|VERIFY' > $R/verify_init.txt

echo "== logits vs baseline"
bin/gpt2_base $P/base_logits.bin > /dev/null
bin/gpt2_opt $P/opt_logits.bin > /dev/null
python3 - $P/base_logits.bin $P/opt_logits.bin > $R/logits_compare.txt <<'EOF'
import struct, sys
a = struct.unpack('50257f', open(sys.argv[1], 'rb').read())
b = struct.unpack('50257f', open(sys.argv[2], 'rb').read())
d = max(abs(x - y) for x, y in zip(a, b))
top = lambda v: sorted(range(len(v)), key=lambda i: -v[i])[:5]
print("max_abs_diff %.3e" % d)
print("max_abs_logit %.3e" % max(abs(x) for x in a))
print("top5_base", top(a))
print("top5_opt ", top(b))
EOF
cat $R/logits_compare.txt
echo "profiles written to $R/"
