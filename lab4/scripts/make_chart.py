"""Builds the Top-down bar chart and runtime table for the Lab 4 report.

Reads perf_results/{toplev,time}_<variant>_size<N>_t<trial>.txt (produced by
scripts/run_perf.sh), averages over all trials, and writes report/topdown.pdf,
report/runtime_table.tex and report/trial_stats.tex.
Usage: python3 scripts/make_chart.py
"""
import glob
import os
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "perf_results")
OUT = os.path.join(ROOT, "report")
os.makedirs(OUT, exist_ok=True)

REPS = {256: 100, 512: 20, 1024: 3, 2048: 1}
LABELS = {
    "naive": "matmul (Lab 1)",
    "thread1": "matmul_thread, 1 thread",
    "thread2": "matmul_thread, 2 threads",
    "thread4": "matmul_thread, 4 threads",
    "thread8": "matmul_thread, 8 threads",
}
THREADS = {"naive": 1, "thread1": 1, "thread2": 2, "thread4": 4, "thread8": 8}
# (size, variants) in display order
GROUPS = [
    (256, ["naive", "thread1", "thread2", "thread4", "thread8"]),
    (1024, ["naive", "thread1", "thread2", "thread4", "thread8"]),
    (2048, ["naive", "thread1", "thread2", "thread4", "thread8"]),
]

# Segment order follows the Top-down hierarchy; colors are the first five
# categorical slots of the reference palette, in fixed order.
SEGMENTS = [
    ("Frontend_Bound", "Frontend bound", "#2a78d6"),
    ("Bad_Speculation", "Bad speculation", "#eb6834"),
    ("Backend_Bound.Memory_Bound", "Backend: memory bound", "#1baf7a"),
    ("Backend_Bound.Core_Bound", "Backend: core bound", "#eda100"),
    ("Retiring", "Retiring", "#e87ba4"),
]


def parse_toplev(path):
    vals = {}
    for line in open(path):
        m = re.match(r"^\S+\s+(\S+)\s+% Slots\s+(-?[\d.]+)", line)
        if m:
            vals[m.group(1)] = max(0.0, float(m.group(2)))
    # Normalize the five plotted segments to 100% (toplev rounding/multiplexing
    # leaves sums of ~99-101%)
    seg = [vals.get(k, 0.0) for k, _, _ in SEGMENTS]
    total = sum(seg)
    if total == 0:
        return None  # run failed
    return [100 * v / total for v in seg]


def trials(kind, name, size):
    return sorted(glob.glob(os.path.join(RES, f"{kind}_{name}_size{size}_t[1-9]*.txt")))


def read_toplev(name, size):
    runs = [r for r in map(parse_toplev, trials("toplev", name, size)) if r]
    if not runs:
        return None
    mean = [statistics.mean(c) for c in zip(*runs)]
    sd = [statistics.stdev(c) if len(runs) > 1 else 0.0 for c in zip(*runs)]
    return mean, sd, len(runs)


def read_time(name, size):
    """(mean real, sd real, mean user, n) over all trials."""
    real, user = [], []
    for p in trials("time", name, size):
        m = re.search(r"real ([\d.]+) user ([\d.]+)", open(p).read())
        if m:
            real.append(float(m.group(1)))
            user.append(float(m.group(2)))
    if not real:
        return None
    sd = statistics.stdev(real) if len(real) > 1 else 0.0
    return statistics.mean(real), sd, statistics.mean(user), len(real)


def chart(fname):
    rows, stats, ntrials = [], [], []
    for size, names in GROUPS:
        for name in names:
            r = read_toplev(name, size)
            if r:
                rows.append((f"{size}$^2$  {LABELS[name]}", r[0]))
                stats.append(max(r[1]))
                ntrials.append(r[2])
        rows.append(None)
    rows = rows[:-1]

    fig, ax = plt.subplots(figsize=(7.2, 0.19 * len(rows) + 0.85))
    y = 0
    yticks, ylabels = [], []
    for row in rows:
        if row is None:
            y += 0.6
            continue
        label, seg = row
        left = 0.0
        for v, (_, _, color) in zip(seg, SEGMENTS):
            ax.barh(y, v, left=left, color=color, height=0.78,
                    edgecolor="white", linewidth=0.6)
            if v >= 6:
                ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center",
                        fontsize=6.3, color="white")
            left += v
        yticks.append(y)
        ylabels.append(label)
        y += 1
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of pipeline slots", fontsize=7.5)
    ax.tick_params(axis="x", labelsize=7)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#b5b4ad")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in SEGMENTS]
    ax.legend(handles, [n for _, n, _ in SEGMENTS], ncol=5, fontsize=6.3,
              loc="lower center", bbox_to_anchor=(0.35, 1.0), frameon=False,
              handlelength=1.0, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname))
    fig.savefig(os.path.join(OUT, fname.replace(".pdf", ".png")), dpi=160)
    with open(os.path.join(OUT, "trial_stats.tex"), "w") as f:
        f.write(f"\\newcommand{{\\toplevTrials}}{{{min(ntrials)}}}\n")
        f.write(f"\\newcommand{{\\toplevMaxSd}}{{{max(stats):.1f}}}\n")
        f.write(f"\\newcommand{{\\toplevMedSd}}{{{statistics.median(stats):.1f}}}\n")


def runtime_table():
    lines = []
    for size, names in GROUPS:
        base = read_time("naive", size)
        one = read_time("thread1", size)
        for name in names:
            r = read_time(name, size)
            if r is None:
                continue
            t, sd, user, _ = r
            sp = base[0] / t
            # Parallel efficiency: speedup over the 1-thread matmul_thread / T
            eff = f"{100 * one[0] / t / THREADS[name]:.0f}\\%" if one and name != "naive" else "--"
            label = LABELS[name].replace("_", "\\_")
            lines.append(f"{size} & {label} & {t:.2f} $\\pm$ {sd:.2f} & "
                         f"{t / REPS[size]:.3f} & {user / t:.2f} & {sp:.2f}$\\times$ & {eff} \\\\")
        lines.append(r"\midrule")
    open(os.path.join(OUT, "runtime_table.tex"), "w").write("\n".join(lines[:-1]) + "\n")


if __name__ == "__main__":
    chart("topdown.pdf")
    runtime_table()
    print(open(os.path.join(OUT, "runtime_table.tex")).read())
    for size, names in GROUPS:
        for n in names:
            r = read_toplev(n, size)
            if r:
                print(size, n, " ".join(f"{v:5.1f}" for v in r[0]), "sd", f"{max(r[1]):.1f}")
