"""Builds the figures and LaTeX tables for the Lab 5 report.

Reads results/bench.csv (scripts/run_bench.sh) and the gprof outputs
(scripts/run_profile.sh); writes report/*.pdf and report/*.tex.
Usage: python3.12 scripts/make_charts.py
"""
import csv
import os
import re
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "report")
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE = "#2a78d6", "#eb6834"          # categorical slots 1, 2
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.bbox": "tight",
})

# ---------------------------------------------------------------- bench data
runs = defaultdict(list)  # (variant, threads) -> list of dicts
with open(os.path.join(RES, "bench.csv")) as f:
    for r in csv.DictReader(f):
        runs[(r["variant"], int(r["threads"]))].append(r)


def stat(v, t, key):
    xs = [float(r[key]) for r in runs[(v, t)]]
    return statistics.median(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def tokens(v, t):
    return sorted({r["token"] for r in runs[(v, t)]})


STAGES = [  # cumulative ablation, in order
    ("gpt2_base", 1, "Baseline (gcc, -O0)"),
    ("base_O3", 1, "Baseline, -O3 -march=native"),
    ("opt_layout", 1, "+ contiguous weights, scratch buffers"),
    ("opt_batch", 1, "+ batch tokens per weight row"),
    ("opt_simd", 1, "+ AVX-512 FMA kernel"),
    ("opt_rng", 1, "+ inlined rand() with jump-ahead"),
    ("gpt2_opt", 1, "+ huge pages (1 thread)"),
    ("gpt2_opt", 2, "+ OpenMP, 2 threads"),
    ("gpt2_opt", 4, "+ OpenMP, 4 threads"),
    ("gpt2_opt", 8, "+ OpenMP, 8 threads (final)"),
]
LOO = [
    ("gpt2_opt", 8, "Final (all optimizations)"),
    ("loo_batch", 8, "without token batching"),
    ("loo_simd", 8, "without AVX-512 kernel"),
    ("loo_rng", 8, "without inlined/parallel rand()"),
    ("loo_huge", 8, "without huge pages"),
]

base_total = stat("gpt2_base", 1, "total")[0]
base_fwd = stat("gpt2_base", 1, "forward")[0]
base_init = stat("gpt2_base", 1, "init")[0]


def ms(x):
    return f"{x * 1e3:.1f}" if x < 1 else f"{x * 1e3:.0f}"


# ------------------------------------------------------------- tables (tex)
def table(rows, path, caption_rows):
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Configuration & Init (ms) & Forward (ms) & Total (ms) & Fwd speedup & Total speedup \\",
             r"\midrule"]
    for v, t, label in rows:
        i, _ = stat(v, t, "init")
        fw, _ = stat(v, t, "forward")
        to, sd = stat(v, t, "total")
        tok = ",".join(tokens(v, t))
        assert tok == "25135", (v, t, tok)
        lines.append(f"{label} & {ms(i)} & {ms(fw)} & {ms(to)} $\\pm$ {ms(sd)} & "
                     f"{base_fwd / fw:.1f}$\\times$ & {base_total / to:.1f}$\\times$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, path), "w").write("\n".join(lines) + "\n")


table(STAGES, "ablation_table.tex", None)
table(LOO, "loo_table.tex", None)
ntrials = len(runs[("gpt2_base", 1)])
open(os.path.join(OUT, "bench_meta.tex"), "w").write(f"\\newcommand{{\\ntrials}}{{{ntrials}}}\n")

# ---------------------------------------- figure 1: ablation, init vs forward
fig, ax = plt.subplots(figsize=(6.6, 3.9))
labels = [s[2] for s in STAGES]
y = list(range(len(STAGES)))[::-1]
h = 0.38
init = [stat(v, t, "init")[0] * 1e3 for v, t, _ in STAGES]
fwd = [stat(v, t, "forward")[0] * 1e3 for v, t, _ in STAGES]
ax.barh([yy + h / 2 + 0.01 for yy in y], init, height=h, color=BLUE, label="Weight init")
ax.barh([yy - h / 2 - 0.01 for yy in y], fwd, height=h, color=ORANGE, label="Forward pass")
ax.set_xscale("log")
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.set_xlabel("Time (ms, log scale), median of runs")
ax.grid(axis="x", color=GRID, linewidth=0.6, which="both")
ax.set_axisbelow(True)
for yy, a, b in zip(y, init, fwd):
    ax.text(a * 1.08, yy + h / 2, f"{a:.0f}" if a >= 10 else f"{a:.1f}", va="center", fontsize=7, color=INK2)
    ax.text(b * 1.08, yy - h / 2, f"{b:.0f}" if b >= 10 else f"{b:.1f}", va="center", fontsize=7, color=INK2)
ax.set_xlim(5, 4000)
ax.legend(loc="lower right", frameon=False)
fig.savefig(os.path.join(OUT, "ablation.pdf"))
plt.close(fig)

# ---------------------------------------- figure 2: total speedup per stage
fig, ax = plt.subplots(figsize=(6.6, 3.4))
sp = [base_total / stat(v, t, "total")[0] for v, t, _ in STAGES]
ax.barh(y, sp, height=0.6, color=BLUE)
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.axvline(10, color=INK2, linestyle="--", linewidth=1)
ax.text(10.4, y[0] + 0.35, "10x target", fontsize=7, color=INK2, va="center")
for yy, s in zip(y, sp):
    ax.text(s + 0.6, yy, f"{s:.1f}x", va="center", fontsize=7, color=INK)
ax.set_xlabel("End-to-end speedup over gcc -O0 baseline (init + forward + free)")
ax.grid(axis="x", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
ax.set_xlim(0, max(sp) * 1.15)
fig.savefig(os.path.join(OUT, "speedup.pdf"))
plt.close(fig)

# ---------------------------------------- figure 3: thread scaling
fig, ax = plt.subplots(figsize=(4.6, 2.9))
T = [1, 2, 4, 8]
for key, col, name in [("init", BLUE, "Weight init"), ("forward", ORANGE, "Forward pass")]:
    vals = [stat("gpt2_opt", t, key)[0] * 1e3 for t in T]
    ax.plot(T, vals, color=col, linewidth=2, marker="o", markersize=5, label=name)
    ax.text(8.25, vals[-1], f"{vals[-1]:.1f} ms", fontsize=7, color=INK2, va="center")
    ax.text(0.92, vals[0], f"{vals[0]:.1f}", fontsize=7, color=INK2, va="center", ha="right")
ax.set_xscale("log", base=2)
ax.set_xticks(T)
ax.set_xticklabels([str(t) for t in T])
ax.set_xlim(0.7, 11)
ax.set_ylim(0, None)
ax.set_xlabel("OpenMP threads (4 cores x 2 hyperthreads)")
ax.set_ylabel("Time (ms)")
ax.grid(axis="y", color=GRID, linewidth=0.6)
ax.legend(frameon=False)
fig.savefig(os.path.join(OUT, "threads.pdf"))
plt.close(fig)


# ---------------------------------------- figure 4: baseline profile breakdown
def gprof_flat(path):
    rows = []
    for line in open(path):
        m = re.match(r"\s*([\d.]+)\s+[\d.]+\s+([\d.]+)\s+(?:\d+\s+[\d.]+\s+[\d.]+\s+)?(\S+)\s*$", line)
        if m and float(m.group(2)) > 0:
            rows.append((m.group(3), float(m.group(2))))
        if line.startswith("\f") or "Call graph" in line:
            break
    return rows


base_prof = gprof_flat(os.path.join(RES, "gprof_base.txt"))
# gprof cannot see time inside libc (rand), so use the wall-clock split for
# the init phase and gprof's self time for the functions it does see.
fwd_parts = {n: s for n, s in base_prof if n in ("linear", "scaled_dot_product_attention", "norm", "gelu", "matrix_add")}
fwd_sum = sum(fwd_parts.values()) or 1
items = [("weight init: rand() + float math", base_init * 1e3)]
items += [(f"forward: {n}()", base_fwd * 1e3 * s / fwd_sum) for n, s in sorted(fwd_parts.items(), key=lambda x: -x[1])]
other_fwd = base_fwd * 1e3 - sum(v for _, v in items[1:])
fig, ax = plt.subplots(figsize=(5.6, 1.9))
names = [n for n, _ in items]
vals = [v for _, v in items]
yy = list(range(len(items)))[::-1]
ax.barh(yy, vals, height=0.6, color=BLUE)
ax.set_yticks(yy)
ax.set_yticklabels(names)
for a, v in zip(yy, vals):
    ax.text(v + 15, a, f"{v:.0f} ms ({100 * v / base_total / 1e3:.0f}%)", va="center", fontsize=7, color=INK)
ax.set_xlabel("Baseline time (ms): wall clock for init, gprof self-time share for forward")
ax.set_xlim(0, max(vals) * 1.35)
ax.grid(axis="x", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
fig.savefig(os.path.join(OUT, "baseline_profile.pdf"))
plt.close(fig)

print("base total %.3f s, final total %.4f s (%.1fx), base fwd %.3f, final fwd %.4f (%.1fx)" % (
    base_total, stat("gpt2_opt", 8, "total")[0], base_total / stat("gpt2_opt", 8, "total")[0],
    base_fwd, stat("gpt2_opt", 8, "forward")[0], base_fwd / stat("gpt2_opt", 8, "forward")[0]))
print("wrote figures and tables to", OUT)
