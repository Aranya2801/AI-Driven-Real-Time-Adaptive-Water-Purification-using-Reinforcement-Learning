"""
Evaluate controllers on fixed test days.

    python -m aquarl.evaluate --runs runs --episodes 30 --out results

Test seeds start at 10_000 so they never overlap with the seeds used in training.
Every controller sees exactly the same raw water and sensor noise for a given
(scenario, episode) pair.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import FixedDose, RuleBasedPI
from .env import WaterTreatmentEnv
from .residual import ResidualWrapper, compose
from .scenarios import SCENARIOS

TEST_SEED0 = 10_000


class SB3Controller:
    """Wraps a saved SB3 model + its VecNormalize statistics."""

    def __init__(self, run_dir: Path):
        from stable_baselines3 import PPO, SAC, TD3
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        meta = json.loads((run_dir / "meta.json").read_text())
        cls = {"ppo": PPO, "sac": SAC, "td3": TD3}[meta["algo"]]
        self.model = cls.load(run_dir / "model", device="cpu")
        self.residual = bool(meta.get("residual", False))
        self.base = RuleBasedPI() if self.residual else None
        if self.residual:
            dummy = DummyVecEnv([lambda: ResidualWrapper(WaterTreatmentEnv())])
        else:
            dummy = DummyVecEnv([lambda: WaterTreatmentEnv()])
        self.vn = VecNormalize.load(str(run_dir / "vecnormalize.pkl"), dummy)
        self.vn.training = False
        self.name = meta.get("name", meta["algo"])
        self.seed = meta["seed"]

    def reset(self):
        if self.base is not None:
            self.base.reset()

    def act(self, obs):
        if self.residual:
            base = self.base.act(obs)
            o = np.concatenate([obs, base])
        o = self.vn.normalize_obs((o if self.residual else obs)[None, :])
        a, _ = self.model.predict(o, deterministic=True)
        return compose(base, a[0]) if self.residual else a[0]


def run_episode(ctrl, scenario: str, seed: int, keep_trace=False):
    env = WaterTreatmentEnv(scenario=scenario)
    obs, _ = env.reset(seed=seed)
    ctrl.reset()
    agg = defaultdict(float)
    viol_steps = defaultdict(int)
    trace = []
    n = 0
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(ctrl.act(obs))
        done = term or trunc
        n += 1
        agg["reward"] += r
        agg["cost_inr"] += info["cost_inr"]
        agg["energy_kwh"] += info["energy_kwh"]
        agg["produced_m3"] += info["produced_m3"]
        agg["compliant"] += info["compliant"]
        agg["thm"] += info["thm"]
        agg["max_thm"] = max(agg["max_thm"], info["thm"])
        agg["alum"] += info["action"][0]
        agg["chlorine"] += info["action"][2]
        agg["backwashes"] += float(info["action"][4] > 0.5 and not info["backwashing"])
        for k, v in info["violations"].items():
            viol_steps[k] += v > 0
        if keep_trace:
            trace.append({
                "t": n, "raw_turb": info["raw_turb"], "filtered_turb": info["filtered_turb"],
                "cl_residual": info["cl_residual"], "final_ph": info["final_ph"],
                "thm": info["thm"], "log_pathogen_out": info["log_pathogen_out"],
                "raw_log_pathogen": info["raw_log_pathogen"],
                "alum": info["action"][0], "naoh": info["action"][1],
                "chlorine": info["action"][2], "uv": info["action"][3],
                "backwashing": info["backwashing"],
            })
    row = {
        "scenario": scenario,
        "seed": seed,
        "reward": agg["reward"],
        "compliance_pct": 100.0 * agg["compliant"] / n,
        "cost_inr_per_m3": agg["cost_inr"] / max(agg["produced_m3"], 1.0),
        "uv_kwh_per_day": agg["energy_kwh"],
        "mean_thm": agg["thm"] / n,
        "max_thm": agg["max_thm"],
        "mean_alum": agg["alum"] / n,
        "mean_cl": agg["chlorine"] / n,
    }
    for k, v in viol_steps.items():
        row[f"viol_{k}_pct"] = 100.0 * v / n
    return row, trace


def load_controllers(runs: Path | None):
    ctrls = [FixedDose(), RuleBasedPI()]
    if runs and runs.exists():
        for d in sorted(runs.iterdir()):
            if (d / "model.zip").exists():
                ctrls.append(SB3Controller(d))
    return ctrls


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for ctrl in load_controllers(Path(args.runs)):
        seed_tag = getattr(ctrl, "seed", -1)
        for sc in SCENARIOS:
            for ep in range(args.episodes):
                row, _ = run_episode(ctrl, sc, TEST_SEED0 + ep)
                row.update(controller=ctrl.name, train_seed=seed_tag)
                rows.append(row)
        print(f"evaluated {ctrl.name} (train seed {seed_tag})")

    df = pd.DataFrame(rows).fillna(0.0)
    df.to_csv(out / "eval_episodes.csv", index=False)

    # average over test days first, then mean/std over training seeds
    per_seed = df.groupby(["controller", "train_seed", "scenario"]).mean(numeric_only=True)
    summary = per_seed.groupby(["controller", "scenario"]).agg(["mean", "std"])
    summary.to_csv(out / "summary_by_scenario.csv")
    overall = df.groupby(["controller", "train_seed"]).mean(numeric_only=True) \
                .groupby("controller").agg(["mean", "std"])
    overall.to_csv(out / "summary_overall.csv")

    cols = ["compliance_pct", "cost_inr_per_m3", "mean_thm", "reward"]
    print(per_seed.groupby(["controller", "scenario"])[cols].mean().round(2).to_string())


if __name__ == "__main__":
    main()
