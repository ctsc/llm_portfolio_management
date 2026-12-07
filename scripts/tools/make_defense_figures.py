"""Draw the defense figures from the study's own output files.

Reads the evaluation report (`portstudy eval`), the solver benchmarks
(`scripts/tools/benchmark_pipeline.py`) and the test suite, and writes PNGs to docs/figures/.
Every number in a figure comes from those files; nothing is typed in by hand.

Usage:
    python scripts/tools/make_defense_figures.py [--report-dir DIR] [--bench-dir DIR] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from portstudy.llm.providers.stub import DEFAULT_NOISE  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BLUE, LBLUE, ORANGE, GRAY = "#4472C4", "#CFE2F3", "#FFB06F", "#B7B7B7"
STRATEGY_NAMES = {
    "mvo": "MVO",
    "cvar": "Mean-CVaR",
    "robust": "Robust\nMVO",
    "resampled": "Resampled\nMVO",
    "topk": "Top-K",
    "HRP": "HRP",
    "EW": "Equal weight",
}
HYP_NAMES = {"H1": "H1\nLLM vs\nbaseline", "H2": "H2\nportfolio\ntilt", "H3": "H3\nskills vs\nbare",
             "H5": "H5\nskills vs\nplacebo"}

plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 13,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "black",
    "axes.linewidth": 1, "legend.frameon": False,
})


def save(fig: plt.Figure, out: Path, name: str) -> None:
    fig.savefig(out / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / name}")


def solver_scaling(bench_dir: Path, out: Path) -> None:
    """Mean solve time per strategy at every universe size found under bench_dir."""
    frames = [pd.read_csv(p) for p in sorted(bench_dir.rglob("*.csv"))]
    if not frames:
        print(f"skip solver_scaling: no CSV under {bench_dir}")
        return
    d = pd.concat(frames).drop_duplicates(["n_stocks", "strategy"], keep="last")
    d = d[d["strategy"].isin(["mvo", "cvar", "robust", "resampled", "topk"])]
    d.to_csv(out / "solver_scaling.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    styles = {"cvar": ("o", BLUE), "resampled": ("s", ORANGE), "robust": ("^", "black"),
              "mvo": ("D", GRAY), "topk": ("v", "#7F7F7F")}
    for strat_key, g in d.groupby("strategy"):
        strat = str(strat_key)
        g = g.sort_values("n_stocks")
        mk, c = styles[strat]
        slope = np.polyfit(np.log(g["n_stocks"]), np.log(g["mean_solve_s"]), 1)[0]
        ax.plot(g["n_stocks"], g["mean_solve_s"], marker=mk, color=c, lw=2,
                label=f"{STRATEGY_NAMES[strat].replace(chr(10), ' ')}: grows ~n^{slope:.1f}")
    ax.set_xscale("log"), ax.set_yscale("log")
    ns = sorted(d["n_stocks"].unique())
    ax.set_xticks(ns), ax.set_xticklabels([str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("Stocks in the universe"), ax.set_ylabel("Mean solve time (s, log)")
    ax.legend(fontsize=10, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, out, "fig_solver_scaling.png")


def view_sensitivity(report: Path, out: Path) -> None:
    """How far LLM views move each strategy away from its no-LLM baseline (G13 table)."""
    d = pd.read_csv(report / "view_sensitivity.csv").set_index("strategy")
    d = d.sort_values("median_expected_te", ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    vals = d["median_expected_te"] * 100
    bars = ax.bar([STRATEGY_NAMES[s] for s in d.index], vals, color=LBLUE, edgecolor="black")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}%", ha="center", fontsize=11)
    ax.set_ylabel("Median expected tracking error\nvs no-LLM baseline (% per week)")
    save(fig, out, "fig_view_sensitivity.png")


def strategy_ranking(report: Path, out: Path) -> None:
    """H4: mean weekly return gap of steered portfolios over their own Q0, per strategy."""
    d = pd.read_csv(report / "h4_strategy_ranking.csv").sort_values("rank")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(d))
    m = d["mean_gap"] * 100
    err = np.vstack([m - d["ci_low"] * 100, d["ci_high"] * 100 - m])
    ax.bar(x, m, color=LBLUE, edgecolor="black", yerr=err, capsize=5)
    for i, (v, hi, w, n) in enumerate(zip(m, d["ci_high"] * 100, d["wins"], d["n_weeks"])):
        ax.text(
            i,
            hi + 0.02,
            f"{v:.2f}%\nbeat baseline\n{w} of {n} weeks",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, (d["ci_high"] * 100).max() * 1.35)
    ax.set_xticks(x), ax.set_xticklabels([STRATEGY_NAMES[s] for s in d["strategy"]])
    ax.set_ylabel("Mean weekly return gain over\nno-LLM baseline (%), 95% CI")
    ax.axhline(0, color="black", lw=1)
    save(fig, out, "fig_strategy_ranking.png")


def main_results(report: Path, out: Path) -> None:
    """The four preregistered comparisons: estimate, CI and minimum detectable effect."""
    d = pd.read_csv(report / "main_results.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(d))
    sig = d["p_holm"] < 0.05
    ax.bar(x, d["estimate"], 0.55, color=[BLUE if s else LBLUE for s in sig], edgecolor="black",
           yerr=np.vstack([d["estimate"] - d["ci_low"], d["ci_high"] - d["estimate"]]), capsize=5,
           label="Measured effect, 95% CI")
    ax.scatter(x, d["min_detectable_effect"], marker="_", s=1400, color=ORANGE, linewidths=3,
               zorder=3, label="Smallest effect 10 weeks can detect")
    for i, p in enumerate(d["p_holm"]):
        ax.text(i, d["ci_high"].iloc[i] + 0.01, f"Holm p = {p:.3f}", ha="center", fontsize=10)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [HYP_NAMES.get(h, h) for h in d["hypothesis"]], fontsize=11
    )
    ax.set_ylabel("Gap in weekly rank IC")
    ax.legend(fontsize=10, loc="upper right")
    save(fig, out, "fig_main_results.png")


def ic_by_prompt(report: Path, out: Path) -> None:
    """Mean weekly rank IC per prompt type next to the noise the stub planted for it."""
    d = pd.read_csv(report / "weekly_ic_long.csv")
    base = d[d["signal"] == "baseline"]["rank_ic"].mean()
    d = d[d["signal"] == "llm_raw"].copy()
    d["prompt"] = d["portfolio"].str.split("__").str[-1]
    g = d.groupby("prompt")["rank_ic"].mean()
    g["baseline"] = base
    order = ["baseline"] + sorted([p for p in g.index if p != "baseline"],
                                  key=lambda p: (-DEFAULT_NOISE.get(p, 0), p))
    g = g.reindex(order)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    cols = [
        GRAY if p == "baseline" else (LBLUE if DEFAULT_NOISE.get(p, 0) >= 3 else BLUE)
        for p in g.index
    ]
    bars = ax.bar(g.index, g.values, color=cols, edgecolor="black")
    for b, p, v in zip(bars, g.index, g.values):
        lab = "no LLM" if p == "baseline" else f"noise {DEFAULT_NOISE[p]:g}"
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.005,
            f"{v:.3f}\n{lab}",
            ha="center",
            fontsize=10,
        )
    ax.set_ylabel("Mean weekly rank IC")
    ax.set_ylim(0, max(g.values) * 1.3)
    save(fig, out, "fig_ic_by_prompt.png")


def tests_by_package(out: Path) -> None:
    """Number of collected tests that exercise each source package (a test file counts for
    every portstudy package it imports)."""
    res = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-m", ""],
                         cwd=ROOT, capture_output=True, text=True)
    per_file: Counter[str] = Counter()
    for line in res.stdout.splitlines():
        if "::" in line:
            per_file[line.split("::")[0]] += 1
        elif re.match(r"^tests/.*\.py: \d+$", line):
            f, n = line.rsplit(": ", 1)
            per_file[f] += int(n)
    pkgs = {
        p.name
        for p in (ROOT / "src" / "portstudy").iterdir()
        if p.is_dir() and not p.name.startswith("_")
    }
    counts: Counter[str] = Counter()
    for test_path, test_count in per_file.items():
        text = (ROOT / test_path).read_text(encoding="utf-8")
        hit = {m for m in re.findall(r"portstudy\.(\w+)", text) if m in pkgs}
        for m in hit or {"core"}:
            counts[m] += test_count
    total = sum(per_file.values())
    s = pd.Series(counts).sort_values()
    s.rename("tests").to_csv(out / "tests_by_package.csv")
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.barh(s.index, s.values, color=LBLUE, edgecolor="black")
    for i, v in enumerate(s.values):
        ax.text(v + 2, i, str(v), va="center", fontsize=10)
    ax.set_xlabel(f"Number of tests ({total} collected; a test can cover several packages)")
    save(fig, out, "fig_tests_by_package.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-dir", type=Path, default=ROOT / "data/outputs/report")
    ap.add_argument("--bench-dir", type=Path, default=ROOT / "data/benchmarks/sizes")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "docs/figures")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    solver_scaling(a.bench_dir, a.out_dir)
    for fn in (view_sensitivity, strategy_ranking, main_results, ic_by_prompt):
        fn(a.report_dir, a.out_dir)
    tests_by_package(a.out_dir)


if __name__ == "__main__":
    main()
