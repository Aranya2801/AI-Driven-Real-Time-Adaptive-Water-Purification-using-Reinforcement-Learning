import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from aquarl.baselines import FixedDose, RuleBasedPI
from aquarl.env import ACT_HIGH, ACT_LOW, WaterTreatmentEnv, scale_action, unscale_action
from aquarl.plant import STEPS_PER_DAY
from aquarl.residual import ResidualWrapper
from aquarl.scenarios import SCENARIOS


def test_gymnasium_api():
    check_env(WaterTreatmentEnv(), skip_render_check=True)


def test_residual_wrapper_api():
    check_env(ResidualWrapper(WaterTreatmentEnv()), skip_render_check=True)


def test_action_scaling_roundtrip():
    u = np.array([12.0, 3.0, 1.5, 0.3, 1.0], dtype=np.float32)
    assert np.allclose(scale_action(unscale_action(u)), u, atol=1e-5)
    assert np.allclose(scale_action(-np.ones(5)), ACT_LOW)
    assert np.allclose(scale_action(np.ones(5)), ACT_HIGH)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_episode_is_one_day(scenario):
    env = WaterTreatmentEnv(scenario)
    obs, _ = env.reset(seed=1)
    n, done = 0, False
    while not done:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert np.isfinite(obs).all() and np.isfinite(r)
        done = term or trunc
        n += 1
    assert n == STEPS_PER_DAY


def test_same_seed_same_day():
    a, b = WaterTreatmentEnv("monsoon"), WaterTreatmentEnv("monsoon")
    oa, _ = a.reset(seed=7)
    ob, _ = b.reset(seed=7)
    for _ in range(50):
        act = np.zeros(5, dtype=np.float32)
        oa, ra, *_ = a.step(act)
        ob, rb, *_ = b.step(act)
    assert np.allclose(oa, ob) and ra == rb


def test_pi_beats_fixed_on_dry_days():
    def run(ctrl):
        tot = 0.0
        for s in range(3):
            env = WaterTreatmentEnv("dry")
            obs, _ = env.reset(seed=100 + s)
            ctrl.reset()
            done = False
            while not done:
                obs, r, te, tr, _ = env.step(ctrl.act(obs))
                tot += r
                done = te or tr
        return tot
    assert run(RuleBasedPI()) > run(FixedDose())
