"""Gymnasium environment wrapping the plant model."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .plant import STEPS_PER_DAY, PlantParams, StepResult, TreatmentPlant
from .scenarios import SCENARIOS, RawWaterGenerator

# Compliance limits. Turbidity, pH and residual follow IS 10500:2012 (acceptable limits),
# "pathogen" means no indicator organism in 100 mL. For THMs we use 80 ug/L (USEPA TTHM
# MCL) because IS 10500 only lists individual THMs.
LIMITS = {
    "turbidity": 1.0,
    "ph_low": 6.5,
    "ph_high": 8.5,
    "cl_low": 0.2,
    "cl_high": 2.0,
    "log_pathogen": 0.0,
    "thm": 80.0,
}

# action ranges: alum, naoh, chlorine [mg/L], uv power [0-1], backwash request
ACT_LOW = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
ACT_HIGH = np.array([80.0, 25.0, 6.0, 1.0, 1.0], dtype=np.float32)
ACTION_NAMES = ("alum", "naoh", "chlorine", "uv", "backwash")

OBS_NAMES = (
    "raw_turb_log", "raw_ph", "raw_temp", "raw_uv254", "settled_turb_log", "headloss",
    "filtered_turb_log", "outlet_ph", "cl_residual", "uvt", "backwashing",
    "tod_sin", "tod_cos",
    "prev_alum", "prev_naoh", "prev_cl", "prev_uv", "prev_bw",
)


def scale_action(a: np.ndarray) -> np.ndarray:
    """[-1, 1] -> physical units."""
    a = np.clip(np.asarray(a, dtype=np.float32), -1.0, 1.0)
    return ACT_LOW + (a + 1.0) * 0.5 * (ACT_HIGH - ACT_LOW)


def unscale_action(u: np.ndarray) -> np.ndarray:
    return 2.0 * (np.asarray(u, dtype=np.float32) - ACT_LOW) / (ACT_HIGH - ACT_LOW) - 1.0


def violations(res: StepResult) -> dict:
    """Size of each limit violation (0 if fine), normalised so 1.0 is 'clearly bad'."""
    L = LIMITS
    return {
        "turbidity": max(0.0, res.filtered_turb - L["turbidity"]) / L["turbidity"],
        "ph": max(0.0, L["ph_low"] - res.final_ph, res.final_ph - L["ph_high"]) / 0.5,
        "cl_low": max(0.0, L["cl_low"] - res.cl_residual) / L["cl_low"],
        "cl_high": max(0.0, res.cl_residual - L["cl_high"]) / 1.0,
        "pathogen": max(0.0, res.log_pathogen_out - L["log_pathogen"]),
        "thm": max(0.0, res.thm - L["thm"]) / L["thm"],
    }


class WaterTreatmentEnv(gym.Env):
    """One episode = one day of operation at 5-minute steps.

    Observation: 18 sensor readings (noisy, some biased in the 'drift' scenario).
    Pathogens and THMs are not measured online, the agent has to infer risk from
    turbidity, residual etc. Same as real plants.
    """

    metadata = {"render_modes": []}

    def __init__(self, scenario: str | None = None, params: PlantParams | None = None,
                 cost_scale: float = 50.0, penalty_weights: dict | None = None,
                 sensor_noise: bool = True):
        super().__init__()
        if scenario is not None and scenario not in SCENARIOS:
            raise ValueError(scenario)
        self.scenario_fixed = scenario
        self.plant = TreatmentPlant(params)
        self.cost_scale = cost_scale
        self.w = {"turbidity": 2.0, "ph": 2.0, "cl_low": 3.0, "cl_high": 1.0,
                  "pathogen": 4.0, "thm": 2.0}
        if penalty_weights:
            self.w.update(penalty_weights)
        self.sensor_noise = sensor_noise

        self.action_space = spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(len(OBS_NAMES),),
                                            dtype=np.float32)
        self.t = 0
        self.scenario = scenario or "dry"
        self._prev_u = scale_action(np.zeros(5))
        self._last = None
        self._raw = None

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.scenario = self.scenario_fixed or SCENARIOS[int(rng.integers(len(SCENARIOS)))]
        self.gen = RawWaterGenerator(self.scenario, rng)
        self.plant.reset(rng)
        self.t = 0
        # start from something like the operator's usual setpoints
        self._prev_u = np.array([25.0, 5.0, 2.0, 0.5, 0.0], dtype=np.float32)
        self._raw = self.gen(0)
        self._last = self.plant.step(self._raw, *self._prev_u[:4], backwash=False)
        return self._obs(), {"scenario": self.scenario}

    def step(self, action):
        u = scale_action(action)
        bw = bool(u[4] > 0.5)
        self._raw = self.gen(self.t)
        res = self.plant.step(self._raw, float(u[0]), float(u[1]), float(u[2]),
                              float(u[3]), bw)
        self._last = res
        self._prev_u = u
        self.t += 1

        v = violations(res)
        penalty = sum(self.w[k] * min(v[k], 3.0) for k in v)
        cost_term = res.cost_inr / self.cost_scale
        reward = -cost_term - penalty
        compliant = all(x == 0.0 for x in v.values())

        info = {
            "scenario": self.scenario,
            "cost_inr": res.cost_inr,
            "energy_kwh": res.energy_kwh,
            "produced_m3": res.produced_m3,
            "compliant": compliant,
            "violations": v,
            "filtered_turb": res.filtered_turb,
            "final_ph": res.final_ph,
            "cl_residual": res.cl_residual,
            "thm": res.thm,
            "log_pathogen_out": res.log_pathogen_out,
            "raw_turb": self._raw.turbidity,
            "raw_log_pathogen": self._raw.log_pathogen,
            "backwashing": res.backwashing,
            "action": u.copy(),
        }
        truncated = self.t >= STEPS_PER_DAY
        return self._obs(), float(reward), False, truncated, info

    # ------------------------------------------------------------------
    def _noise(self, sd):
        return float(self.np_random.normal(0, sd)) if self.sensor_noise else 0.0

    def _obs(self) -> np.ndarray:
        raw, res = self._raw, self._last
        bias = self.gen.sensor_bias(self.t)
        tod = 2 * math.pi * (self.t % STEPS_PER_DAY) / STEPS_PER_DAY
        raw_turb = raw.turbidity * bias["turb_gain"] * (1 + self._noise(0.03))
        uv254 = 0.03 * raw.toc * (1 + self._noise(0.05))
        o = [
            math.log1p(raw_turb),
            raw.ph + self._noise(0.03) - 7.0,
            (raw.temp - 25.0) / 5.0,
            uv254 * 10.0,
            math.log1p(res.settled_turb * (1 + self._noise(0.03))),
            res.headloss,
            math.log1p(res.filtered_turb * (1 + self._noise(0.03))),
            res.final_ph + bias["outlet_ph"] + self._noise(0.03) - 7.0,
            res.cl_residual_meas + self._noise(0.02),
            res.uvt,
            float(res.backwashing),
            math.sin(tod),
            math.cos(tod),
        ]
        o += list(unscale_action(self._prev_u))
        return np.asarray(o, dtype=np.float32)
