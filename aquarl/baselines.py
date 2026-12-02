"""
Non-learning controllers we compare against.

FixedDose  - constant setpoints, backwash on headloss. Roughly what a small plant
             does when nobody touches the dosing pumps during a shift.
RuleBasedPI - what a careful operator / basic SCADA logic would do:
             alum from a jar-test curve on raw turbidity (feed-forward),
             PI loops on chlorine residual and outlet pH, UV scaled with
             filtered turbidity, backwash on headloss.

Both read the same (noisy) observation vector as the RL agent, so nobody gets
to see hidden variables.
"""

from __future__ import annotations

import math

import numpy as np

from .env import OBS_NAMES, unscale_action

IDX = {n: i for i, n in enumerate(OBS_NAMES)}


class FixedDose:
    name = "fixed"

    def __init__(self, alum=30.0, naoh=6.0, cl=2.2, uv=0.5, bw_headloss=2.0):
        self.u = np.array([alum, naoh, cl, uv, 0.0], dtype=np.float32)
        self.bw_headloss = bw_headloss

    def reset(self):
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        u = self.u.copy()
        u[4] = 1.0 if obs[IDX["headloss"]] > self.bw_headloss else 0.0
        return unscale_action(u)


class RuleBasedPI:
    name = "rule_pi"

    def __init__(self, cl_target=0.7, ph_target=7.3, kp_cl=1.2, ki_cl=0.08,
                 kp_ph=6.0, ki_ph=0.3, bw_headloss=2.0):
        self.cl_target, self.ph_target = cl_target, ph_target
        self.kp_cl, self.ki_cl = kp_cl, ki_cl
        self.kp_ph, self.ki_ph = kp_ph, ki_ph
        self.bw_headloss = bw_headloss
        self.reset()

    def reset(self):
        self.i_cl = 0.0
        self.i_ph = 0.0

    def act(self, obs: np.ndarray) -> np.ndarray:
        raw_turb = math.expm1(float(obs[IDX["raw_turb_log"]]))
        # jar-test style curve, a bit of a safety margin on top
        alum = 1.3 * (1.6 * max(raw_turb, 0.5) ** 0.55 + 3.0) + 4.0

        # chlorine: feed-forward on organics + PI on measured residual
        e_cl = self.cl_target - float(obs[IDX["cl_residual"]])
        self.i_cl = float(np.clip(self.i_cl + e_cl, -20, 40))
        uv254 = float(obs[IDX["raw_uv254"]]) / 10.0
        cl = 1.0 + 6.0 * uv254 + self.kp_cl * e_cl + self.ki_cl * self.i_cl

        # pH: PI on outlet pH (measured, so it inherits any probe drift)
        e_ph = self.ph_target - (float(obs[IDX["outlet_ph"]]) + 7.0)
        self.i_ph = float(np.clip(self.i_ph + e_ph, -30, 60))
        naoh = 0.25 * alum + self.kp_ph * e_ph + self.ki_ph * self.i_ph

        filt = math.expm1(float(obs[IDX["filtered_turb_log"]]))
        uv = 0.35 + 0.4 * min(1.0, filt / 0.8)

        bw = 1.0 if obs[IDX["headloss"]] > self.bw_headloss else 0.0
        u = np.array([alum, naoh, cl, uv, bw], dtype=np.float32)
        u = np.clip(u, [0, 0, 0, 0, 0], [80, 25, 6, 1, 1])
        return unscale_action(u)


class RandomPolicy:
    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def act(self, obs):
        return self.rng.uniform(-1, 1, size=5).astype(np.float32)
