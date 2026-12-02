"""
Figures for the README / report.

    python -m aquarl.plots --runs runs --results results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .baselines import RuleBasedPI  # noqa: E402
from .evaluate import TEST_SEED0, SB3Controller, run_episode  # noqa: E402
from .scenarios import SCENARIOS  # noqa: E402

ORDER = ["fixed", "rule_pi", "ppo", "sac", "ppo-res", "sac-res"]
COLORS = {"fixed": "#9e9e9e", "rule_pi": "#5f6b7a", "ppo": "#e3a23b", "sac": "#d1495b",
          "ppo-res": "#66a182", "sac-res": "#2e6f95"}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130})


def learning_curves(runs: Path, out: Path):
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    groups = {}
    for d in sorted(runs.iterdir()):
        if not (d / "curve.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        curves = json.loads((d / "curve.json").read_text())
        # merge the parallel envs back into one sequence ordered by env steps
        pts = []
        for c in curves:
            steps = np.cumsum(c["lengths"]) * meta["n_envs"]
            pts += list(zip(steps, c["rewards"]))
        pts.sort()
        groups.setdefault(meta.get("name", meta["algo"]), []).append(np.array(pts))
    for name, arrs in groups.items():
        grid = np.linspace(0, min(a[-1, 0] for a in arrs), 60)
        ys = []
        for a in arrs:
            s = pd.Series(a[:, 1]).rolling(20, min_periods=1).mean().to_numpy()
            ys.append(np.interp(grid, a[:, 0], s))
        ys = np.array(ys)
        ax.plot(grid / 1e3, ys.mean(0), color=COLORS.get(name), label=name)
        ax.fill_between(grid / 1e3, ys.min(0), ys.max(0), color=COLORS.get(name), alpha=0.15)
    ax.set_xlabel("environment steps (thousands)")
    ax.set_ylabel("episode return (1 day)")
    ax.set_xscale("symlog", linthresh=50)
    ax.set_ylim(bottom=-1500)
    ax.legend(frameon=False, ncol=2)
    ax.set_title("Training curves (mean of 3 seeds, band = min/max)")
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png")
    plt.close(fig)


def bars(results: Path, out: Path):
    df = pd.read_csv(results / "eval_episodes.csv")
    per_seed = df.groupby(["controller", "train_seed", "scenario"]).mean(numeric_only=True)
    m = per_seed.groupby(["controller", "scenario"]).mean()
    s = per_seed.groupby(["controller", "scenario"]).std().fillna(0)
    ctrls = [c for c in ORDER if c in m.index.get_level_values(0)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, col, lab in zip(axes, ["compliance_pct", "cost_inr_per_m3", "mean_thm"],
                            ["steps fully compliant (%)", "chemicals + energy (INR/m³)",
                             "mean THM (µg/L)"]):
        w = 0.8 / len(ctrls)
        x = np.arange(len(SCENARIOS))
        for i, c in enumerate(ctrls):
            ax.bar(x + i * w, [m.loc[(c, sc), col] for sc in SCENARIOS], w,
                   yerr=[s.loc[(c, sc), col] for sc in SCENARIOS],
                   color=COLORS[c], label=c, capsize=1.5, linewidth=0)
        ax.set_xticks(x + w * (len(ctrls) - 1) / 2, SCENARIOS)
        ax.set_title(lab)
        if col == "compliance_pct":
            ax.set_ylim(40, 101)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=len(ctrls), loc="upper center", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "scenario_comparison.png")
    plt.close(fig)


def shock_day(runs: Path, out: Path, rl_name="sac-res", ep=3):
    rl_dir = next((d for d in sorted(runs.iterdir()) if d.name.startswith(rl_name + "_s")),
                  None)
    if rl_dir is None:
        return
    _, pi_tr = run_episode(RuleBasedPI(), "shock", TEST_SEED0 + ep, keep_trace=True)
    _, rl_tr = run_episode(SB3Controller(rl_dir), "shock", TEST_SEED0 + ep, keep_trace=True)
    a, b = pd.DataFrame(pi_tr), pd.DataFrame(rl_tr)
    hours = a["t"] * 5 / 60
    fig, axes = plt.subplots(4, 1, figsize=(7, 7), sharex=True)
    axes[0].plot(hours, a["raw_log_pathogen"], color="k", lw=1)
    axes[0].set_ylabel("raw pathogen\nlog10 /100 mL")
    axes[0].plot(hours, a["raw_turb"] / a["raw_turb"].max() * a["raw_log_pathogen"].max(),
                 color="#aaa", lw=0.8, label="raw turbidity (scaled)")
    axes[0].legend(frameon=False, fontsize=7)
    for df, name in [(a, "rule_pi"), (b, rl_name)]:
        axes[1].plot(hours, df["log_pathogen_out"], color=COLORS[name], label=name)
        axes[2].plot(hours, df["chlorine"], color=COLORS[name])
        axes[3].plot(hours, df["uv"], color=COLORS[name])
    axes[1].axhline(0, color="r", lw=0.8, ls="--")
    axes[1].set_ylabel("treated pathogen\nlog10 /100 mL")
    axes[1].legend(frameon=False, fontsize=7)
    axes[2].set_ylabel("Cl dose (mg/L)")
    axes[3].set_ylabel("UV power")
    axes[3].set_xlabel("hour of day")
    fig.suptitle("Contamination shock day (test seed %d)" % (TEST_SEED0 + ep), fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "shock_day.png")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)
    runs, res = Path(args.runs), Path(args.results)
    fig_dir = res / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    learning_curves(runs, fig_dir)
    bars(res, fig_dir)
    shock_day(runs, fig_dir)
    print("figures written to", fig_dir)


if __name__ == "__main__":
    main()
