"""
Train an SB3 agent on the plant.

    python -m aquarl.train --algo sac --steps 150000 --seed 0
    python -m aquarl.train --algo ppo --steps 600000 --seed 1

Training uses all four scenarios at random (domain randomisation). Models and the
VecNormalize stats go to runs/<algo>_s<seed>/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from .env import WaterTreatmentEnv
from .residual import ResidualWrapper

ALGOS = {"ppo": PPO, "sac": SAC, "td3": TD3}


def make_env(seed: int, scenario=None, residual=False):
    def _f():
        env = WaterTreatmentEnv(scenario=scenario)
        if residual:
            env = ResidualWrapper(env)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _f


def build_model(algo: str, venv, seed: int, residual: bool):
    common = dict(seed=seed, verbose=0, device="cpu", tensorboard_log=None)
    if algo == "ppo":
        # gamma 0.99 ~ 8 h horizon at 5 min steps, which is about one filter run
        return PPO("MlpPolicy", venv, n_steps=1152, batch_size=256, n_epochs=10,
                   learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, ent_coef=0.0,
                   clip_range=0.2,
                   # residual agents start close to zero correction, i.e. close to the PI loop
                   policy_kwargs=dict(net_arch=[128, 128],
                                      log_std_init=-1.5 if residual else 0.0),
                   **common)
    if algo == "sac":
        return SAC("MlpPolicy", venv, learning_rate=3e-4, buffer_size=200_000,
                   batch_size=256, gamma=0.99, tau=0.005, learning_starts=5_000,
                   train_freq=1, gradient_steps=1,
                   policy_kwargs=dict(net_arch=[256, 256]), **common)
    if algo == "td3":
        noise = NormalActionNoise(np.zeros(5), 0.15 * np.ones(5))
        return TD3("MlpPolicy", venv, learning_rate=3e-4, buffer_size=200_000,
                   batch_size=256, gamma=0.99, learning_starts=5_000,
                   action_noise=noise, policy_kwargs=dict(net_arch=[256, 256]), **common)
    raise ValueError(algo)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=sorted(ALGOS), default="sac")
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--residual", action="store_true",
                    help="learn a correction on top of the rule-based PI controller")
    ap.add_argument("--n-envs", type=int, default=None)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args(argv)

    torch.set_num_threads(1)
    n_envs = args.n_envs or (8 if args.algo == "ppo" else 1)
    tag = f"{args.algo}-res" if args.residual else args.algo
    run_dir = Path(args.out) / f"{tag}_s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    venv = DummyVecEnv([make_env(args.seed * 100 + i, residual=args.residual) for i in range(n_envs)])
    # normalise observations for everyone; rewards only for PPO (SAC/TD3 are fine as is)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=(args.algo == "ppo"),
                        clip_obs=10.0, gamma=0.99)

    model = build_model(args.algo, venv, args.seed, args.residual)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, progress_bar=False)
    elapsed = time.time() - t0

    model.save(run_dir / "model")
    venv.save(str(run_dir / "vecnormalize.pkl"))

    # learning curve from the Monitor wrappers
    curves = []
    for e in venv.venv.envs:
        curves.append({"rewards": [float(r) for r in e.get_episode_rewards()],
                       "lengths": [int(x) for x in e.get_episode_lengths()]})
    meta = {"algo": args.algo, "residual": args.residual, "name": tag, "seed": args.seed, "steps": args.steps, "n_envs": n_envs,
            "train_seconds": round(elapsed, 1)}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (run_dir / "curve.json").write_text(json.dumps(curves))
    print(f"[{tag} seed {args.seed}] done in {elapsed/60:.1f} min -> {run_dir}")


if __name__ == "__main__":
    main()
