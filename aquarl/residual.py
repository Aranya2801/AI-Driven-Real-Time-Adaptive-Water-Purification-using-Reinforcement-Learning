"""
Residual RL: the agent does not drive the dosing pumps directly. The rule-based PI
controller computes its action as usual and the agent adds a bounded correction.

Idea from Johannink et al. (2019) and Silver et al. (2018), "residual policy learning".
For a water plant this is the more sensible setup anyway: the plant already has a
controller, and on day one the RL part outputs ~0 so it behaves exactly like it.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .baselines import RuleBasedPI

RESIDUAL_SCALE = 0.5  # correction is at most +-25 % of each actuator's range


def compose(base: np.ndarray, delta: np.ndarray, scale: float = RESIDUAL_SCALE) -> np.ndarray:
    return np.clip(base + scale * np.clip(delta, -1.0, 1.0), -1.0, 1.0).astype(np.float32)


class ResidualWrapper(gym.Wrapper):
    """Observation = env observation + the PI controller's proposed action."""

    def __init__(self, env: gym.Env, scale: float = RESIDUAL_SCALE):
        super().__init__(env)
        self.base_ctrl = RuleBasedPI()
        self.scale = scale
        n = env.observation_space.shape[0] + 5
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32)
        self._base = np.zeros(5, dtype=np.float32)

    def _aug(self, obs):
        self._base = self.base_ctrl.act(obs)
        return np.concatenate([obs, self._base]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.base_ctrl.reset()
        return self._aug(obs), info

    def step(self, action):
        a = compose(self._base, action, self.scale)
        obs, r, term, trunc, info = self.env.step(a)
        info["residual"] = np.asarray(action, dtype=np.float32)
        return self._aug(obs), r, term, trunc, info
