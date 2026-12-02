"""
Raw water generators.

Ranges were picked to look like a monsoon-affected river intake in eastern India
(we had the Kuakhai / Mahanadi in mind). They are NOT fitted to measured data.
Each scenario produces one day (288 steps) of raw water.
"""

from __future__ import annotations

import math

import numpy as np

from .plant import STEPS_PER_DAY, RawWater

SCENARIOS = ("dry", "monsoon", "shock", "drift")


class RawWaterGenerator:
    def __init__(self, scenario: str, rng: np.random.Generator):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}, pick one of {SCENARIOS}")
        self.scenario = scenario
        self.rng = rng
        r = rng

        monsoon = scenario == "monsoon"
        self.base_turb = float(r.uniform(20, 50) if monsoon else r.uniform(6, 20))
        self.base_temp = float(r.uniform(26, 31) if monsoon else r.uniform(18, 30))
        self.base_ph = float(r.uniform(7.2, 8.1))
        self.base_toc = float(r.uniform(3.0, 5.5) if monsoon else r.uniform(2.0, 4.0))
        self.alk = float(r.uniform(55, 110))
        self.base_logp = float(r.uniform(3.6, 4.4) if monsoon else r.uniform(3.0, 4.0))
        self.phase = float(r.uniform(0, 2 * math.pi))

        # storm events: (start step, peak multiplier, decay steps)
        n_storms = r.poisson(2.2 if monsoon else 0.4)
        self.storms = [
            (int(r.integers(0, STEPS_PER_DAY - 20)), float(r.uniform(2.5, 9.0)),
             float(r.uniform(15, 60)))
            for _ in range(n_storms)
        ]
        # contamination shock (e.g. sewage overflow upstream)
        self.shock = None
        if scenario == "shock":
            start = int(r.integers(60, STEPS_PER_DAY - 80))
            self.shock = (start, int(r.integers(24, 60)), float(r.uniform(2.0, 3.0)))
        # AR(1) noise
        self._ar = 0.0

    def __call__(self, t: int) -> RawWater:
        r = self.rng
        self._ar = 0.95 * self._ar + float(r.normal(0, 0.05))
        diurnal = math.sin(2 * math.pi * t / STEPS_PER_DAY + self.phase)

        storm_mult, storm_frac = 1.0, 0.0
        for start, peak, decay in self.storms:
            if t >= start:
                dt = t - start
                rise = min(1.0, dt / 6.0)                   # ~30 min rise
                f = rise * math.exp(-max(0, dt - 6) / decay)
                storm_mult += (peak - 1.0) * f
                storm_frac = max(storm_frac, f)

        turb = self.base_turb * storm_mult * math.exp(self._ar + 0.08 * diurnal)
        toc = self.base_toc * (1.0 + 0.5 * storm_frac) * math.exp(0.3 * self._ar)
        ph = self.base_ph - 0.3 * storm_frac + 0.05 * diurnal
        temp = self.base_temp + 1.2 * diurnal
        logp = self.base_logp + 1.5 * storm_frac + 0.1 * self._ar

        if self.shock is not None:
            start, dur, mag = self.shock
            if start <= t < start + dur:
                logp += mag
                turb *= 1.6
                toc *= 1.3

        return RawWater(turbidity=max(0.5, turb), ph=ph, temp=temp, toc=max(0.5, toc),
                        alkalinity=self.alk * (1.0 - 0.25 * storm_frac),
                        log_pathogen=logp)

    def sensor_bias(self, t: int) -> dict:
        """Drift scenario: the outlet pH probe fouls and reads low, and the raw
        turbidimeter loses gain, both getting worse through the day. The raw pH
        probe is fine, so in principle the drift can be spotted by comparing the two."""
        if self.scenario != "drift":
            return {"outlet_ph": 0.0, "turb_gain": 1.0}
        frac = t / STEPS_PER_DAY
        return {"outlet_ph": -1.0 * frac, "turb_gain": 1.0 - 0.4 * frac}
