import numpy as np
import pytest

from aquarl.plant import RawWater, TreatmentPlant


def raw(turb=20.0, ph=7.6, temp=25.0, toc=3.0, alk=80.0, logp=3.5):
    return RawWater(turbidity=turb, ph=ph, temp=temp, toc=toc, alkalinity=alk,
                    log_pathogen=logp)


def settle(plant, w, steps=40, **kw):
    args = dict(alum=30.0, naoh=6.0, cl_dose=2.0, uv_power=0.5, backwash=False)
    args.update(kw)
    for _ in range(steps):
        res = plant.step(w, **args)
    return res


@pytest.fixture
def plant():
    p = TreatmentPlant()
    p.reset(np.random.default_rng(0))
    p.state.headloss = 0.5
    return p


def test_more_alum_gives_clearer_water(plant):
    lo = settle(plant, raw(turb=60), alum=5.0).filtered_turb
    plant.reset(np.random.default_rng(0)); plant.state.headloss = 0.5
    hi = settle(plant, raw(turb=60), alum=45.0).filtered_turb
    assert hi < lo


def test_alum_lowers_ph_and_naoh_raises_it(plant):
    a = settle(plant, raw(), alum=10.0, naoh=0.0).final_ph
    b = settle(plant, raw(), alum=50.0, naoh=0.0).final_ph
    c = settle(plant, raw(), alum=50.0, naoh=15.0).final_ph
    assert b < a < c + 1.0 and c > b


def test_chlorine_tradeoff(plant):
    low = settle(plant, raw(toc=4.0), cl_dose=0.5)
    high = settle(plant, raw(toc=4.0), cl_dose=4.0)
    assert high.cl_residual > low.cl_residual
    assert high.thm > low.thm            # more chlorine -> more DBPs
    assert high.lrv_cl > low.lrv_cl      # ...but better disinfection


def test_warm_water_eats_chlorine(plant):
    cold = settle(plant, raw(temp=15.0, toc=4.0))
    warm = settle(plant, raw(temp=32.0, toc=4.0))
    assert warm.cl_residual < cold.cl_residual


def test_headloss_grows_and_backwash_resets(plant):
    h0 = plant.state.headloss
    res = settle(plant, raw(turb=80), steps=30)
    assert res.headloss > h0
    out = [plant.step(raw(), 30, 6, 2, 0.5, backwash=True) for _ in range(3)]
    assert any(r.backwashing for r in out)
    assert plant.state.headloss == pytest.approx(plant.p.headloss_clean, abs=0.05)
    assert out[0].produced_m3 == 0.0


def test_uv_costs_energy(plant):
    off = settle(plant, raw(), uv_power=0.0, steps=1)
    on = settle(plant, raw(), uv_power=1.0, steps=1)
    assert on.energy_kwh > off.energy_kwh
    assert on.lrv_uv > off.lrv_uv == 0.0
