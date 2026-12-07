# Lab 5: GPT-2

| File | What it is |
|---|---|
| `gpt2.c` | Handout code with both TODOs completed (multi-head attention, two-layer MLP), a leak fix, and timers. Baseline: `gcc gpt2.c -lm`. |
| `gpt2_opt.c` | Optimized version: same model, bit-identical weights, same prediction. |
| `Makefile` | Builds, benchmarks, profiles, report, zip. |
| `scripts/run_bench.sh` | Times every variant (median of `TRIALS`, default 5) into `results/bench.csv`. |
| `scripts/run_profile.sh` | gprof, gcov, cachegrind, perf, init bit-exactness check, logits comparison. |
| `scripts/make_charts.py` | Figures and LaTeX tables for the report (needs `python3.12` with matplotlib). |
| `results/` | Raw benchmark and profiler output. |
| `lab5_report.pdf` | Report. |

```
make run        # both programs print "Predicted next token ID: 25135" and a TIMING line
make bench      # all ablation variants
make profile    # profilers
make report     # charts + PDF (tectonic)
```

Results (ecelinux-11, Xeon Platinum 8358, 8 vCPUs, median of 5):

| | init | forward | total |
|---|---|---|---|
| `gcc gpt2.c` (baseline) | 1444 ms | 1272 ms | 2728 ms |
| `gpt2_opt`, 8 threads | 42.5 ms | 13.3 ms | 56.6 ms |
| speedup | 34x | **95.7x** | **48.2x** |

`gpt2_opt.c` ablation switches: `-DLIBC_RAND`, `-DNO_HUGEPAGE`, `-DNO_BATCH`, `-DSCALAR`, and `-DVERIFY_INIT` (compares all weights against glibc `rand()`).
