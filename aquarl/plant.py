"""
Simplified model of a small conventional drinking water treatment plant.

Treatment train (in order):
    raw water -> pre-alkalisation (NaOH) -> coagulation/flocculation/sedimentation (alum)
              -> rapid sand filter -> UV reactor -> chlorine contact tank (clearwell) -> outlet

Everything here is a lumped, empirical model. The aim was a simulator that has the
same trade-offs an operator deals with (coagulant vs. turbidity, chlorine vs. DBPs,
when to backwash), not something that predicts a real plant to two decimal places.
Where we borrowed a functional form from the literature it is noted next to the code.
Coefficients were tuned by hand so that values land in typical ranges.

Time step is 5 minutes. Units are in the comments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

DT_MIN = 5.0                 # simulation step [min]
STEPS_PER_DAY = int(24 * 60 / DT_MIN)


@dataclass
class PlantParams:
    flow_m3h: float = 500.0          # design flow
    contact_time_min: float = 90.0   # clearwell contact time (T10, already baffle-corrected)

    # coagulation
    coag_ph_opt: float = 6.8         # alum works best a bit below neutral
    coag_ph_width: float = 0.9
    max_removal: float = 0.985       # best-case fraction of turbidity removed by coag + sed
    settle_lag: float = 0.35         # first-order lag of settled water (per step)

    # filter
    headloss_clean: float = 0.3      # m
    headloss_rate: float = 0.0035    # m per (NTU * step) of settled turbidity loading
    headloss_breakthrough: float = 2.2
    backwash_steps: int = 2          # filter offline for this many steps
    backwash_water_m3: float = 35.0

    # UV
    uv_max_dose: float = 40.0        # mJ/cm2 at full power and 100 % transmittance
    uv_kw: float = 18.0

    # chlorine
    cl_decay_k20: float = 0.045      # bulk decay constant per hour per mg/L TOC at 20 C
    cl_theta: float = 1.06           # Arrhenius-style temperature factor
    cl_lag: float = 0.2              # residual analyser sees a lagged value

    # costs, rough Odisha prices (INR). Only the relative size matters for the reward.
    price_alum_kg: float = 14.0
    price_naoh_kg: float = 38.0
    price_cl_kg: float = 32.0
    price_kwh: float = 7.5
    price_water_m3: float = 6.0


@dataclass
class RawWater:
    """Raw water quality at the intake for one step."""
    turbidity: float   # NTU
    ph: float
    temp: float        # deg C
    toc: float         # mg/L
    alkalinity: float  # mg/L as CaCO3
    log_pathogen: float  # log10 indicator organisms per 100 mL


@dataclass
class PlantState:
    settled_turb: float = 3.0
    headloss: float = 0.5
    backwash_left: int = 0
    ripening: float = 0.0       # extra turbidity just after a backwash, decays
    cl_res_true: float = 0.6
    cl_res_meas: float = 0.6


@dataclass
class StepResult:
    """What came out of the plant in one step. 'true' values are not all measurable online."""
    settled_turb: float
    filtered_turb: float
    headloss: float
    uvt: float
    final_ph: float
    cl_residual: float
    cl_residual_meas: float
    thm: float               # ug/L
    log_pathogen_out: float  # log10 per 100 mL
    lrv_physical: float
    lrv_uv: float
    lrv_cl: float
    cost_inr: float
    energy_kwh: float
    produced_m3: float
    backwashing: bool
    info: dict = field(default_factory=dict)


class TreatmentPlant:
    def __init__(self, params: PlantParams | None = None):
        self.p = params or PlantParams()
        self.state = PlantState()

    def reset(self, rng: np.random.Generator) -> None:
        self.state = PlantState(
            settled_turb=float(rng.uniform(1.5, 4.0)),
            headloss=float(rng.uniform(0.4, 1.6)),
            cl_res_true=float(rng.uniform(0.4, 0.9)),
        )
        self.state.cl_res_meas = self.state.cl_res_true

    # ------------------------------------------------------------------ helpers
    def _coag_removal(self, turb: float, alum: float, ph_coag: float) -> float:
        """Fraction of turbidity removed by coag + floc + sedimentation.

        Required dose grows sub-linearly with turbidity (rough jar-test shape).
        Overdosing past ~2.5x the requirement restabilises the particles a bit.
        """
        p = self.p
        d_req = 1.6 * turb ** 0.55 + 3.0
        x = alum / d_req
        eff = 1.0 - math.exp(-2.2 * x)
        if x > 2.5:
            eff -= 0.15 * min(1.0, (x - 2.5) / 2.0)
        ph_factor = math.exp(-0.5 * ((ph_coag - p.coag_ph_opt) / p.coag_ph_width) ** 2)
        return max(0.0, p.max_removal * eff * (0.35 + 0.65 * ph_factor))

    @staticmethod
    def _coag_ph(raw: RawWater, alum: float, naoh: float) -> float:
        # alum eats alkalinity and drops pH, NaOH pushes it back up. Buffered by alkalinity.
        buffer = raw.alkalinity / 80.0
        return raw.ph - 0.022 * alum / buffer + 0.065 * naoh / buffer

    # --------------------------------------------------------------------- step
    def step(self, raw: RawWater, alum: float, naoh: float, cl_dose: float,
             uv_power: float, backwash: bool) -> StepResult:
        """alum [mg/L 0-80], naoh [mg/L 0-25], cl_dose [mg/L 0-6], uv_power [0-1]."""
        p, s = self.p, self.state
        q_step = p.flow_m3h * DT_MIN / 60.0  # m3 treated this step

        # --- coagulation / sedimentation
        ph_coag = self._coag_ph(raw, alum, naoh)
        removal = self._coag_removal(raw.turbidity, alum, ph_coag)
        target_settled = raw.turbidity * (1.0 - removal) + 0.3
        s.settled_turb += p.settle_lag * (target_settled - s.settled_turb)
        toc_after = raw.toc * (1.0 - min(0.45, 0.012 * alum))  # enhanced coagulation

        # --- filter
        start_bw = backwash and s.backwash_left == 0 and s.headloss > 0.6
        if start_bw:
            s.backwash_left = p.backwash_steps
        backwashing = s.backwash_left > 0
        extra_kwh, water_lost = 0.0, 0.0
        if backwashing:
            s.backwash_left -= 1
            water_lost = p.backwash_water_m3 / p.backwash_steps
            extra_kwh = 4.0
            if s.backwash_left == 0:
                s.headloss = p.headloss_clean
                s.ripening = 0.6
        else:
            s.headloss += p.headloss_rate * s.settled_turb

        over = max(0.0, s.headloss - p.headloss_breakthrough)
        breakthrough = 1.0 - math.exp(-2.0 * over)
        filt_frac = 0.04 + 0.5 * breakthrough
        filtered = s.settled_turb * filt_frac + 0.06 + s.ripening
        s.ripening *= 0.6

        # log removal from physical treatment. A healthy filter after good coag gets ~2.5 log.
        lrv_phys = 0.8 + 1.7 * removal - 1.5 * breakthrough
        lrv_phys -= 0.8 * min(1.0, s.ripening / 0.6)
        lrv_phys = max(0.3, lrv_phys)

        # --- UV. transmittance drops with particles and organics
        uvt = max(0.45, 0.97 - 0.035 * filtered - 0.025 * toc_after)
        uv_dose = p.uv_max_dose * uv_power * uvt
        # the surrogate is fairly UV resistant: ~2.5 log at the full-power dose.
        # particles shield organisms, so turbidity matters here too
        shield = 1.0 / (1.0 + 0.25 * filtered)
        lrv_uv = min(4.0, uv_dose / 15.0) * shield

        # --- chlorination in the clearwell
        theta = p.cl_theta ** (raw.temp - 20.0)
        instant_demand = 0.15 * toc_after + 0.05 * filtered
        c0 = max(0.0, cl_dose - instant_demand)
        k = p.cl_decay_k20 * toc_after * theta  # 1/h
        t_h = p.contact_time_min / 60.0
        c_out = c0 * math.exp(-k * t_h)
        c_avg = c0 * (1.0 - math.exp(-k * t_h)) / (k * t_h) if k > 1e-6 else c0
        ct = c_avg * p.contact_time_min
        # free chlorine is mostly HOCl below pH ~7.5; above that it gets weaker
        final_ph = ph_coag + 0.01 * cl_dose
        hocl = 1.0 / (1.0 + 10 ** (final_ph - 7.54))
        # CT for 3 log of the surrogate at 15 C as pure HOCl. Closer to Giardia than to
        # E. coli on purpose, otherwise chlorine alone makes the problem trivial.
        ct_req_3log = 150.0 * 1.07 ** (15.0 - raw.temp)
        lrv_cl = min(5.0, 3.0 * ct * (0.25 + 0.75 * hocl) / ct_req_3log)
        lrv_cl *= 1.0 / (1.0 + 0.15 * filtered)  # particle shielding again

        # true residual vs what the analyser shows
        s.cl_res_true = c_out
        s.cl_res_meas += p.cl_lag * (c_out - s.cl_res_meas)

        # --- disinfection by-products, power-law in the style of Amy et al. (1987)
        thm = 11.0 * toc_after ** 0.95 * max(cl_dose, 0.0) ** 0.42 * t_h ** 0.26 \
            * (raw.temp / 20.0) ** 0.9 * max(final_ph - 2.6, 0.1) ** 0.7 / 4.0 ** 0.7

        log_out = raw.log_pathogen - lrv_phys - lrv_uv - lrv_cl

        # --- costs
        uv_kwh = p.uv_kw * uv_power * DT_MIN / 60.0
        # raw/treated water pumping is the same for every controller, so it is left out
        energy = uv_kwh + extra_kwh
        cost = (
            alum * q_step / 1000.0 * p.price_alum_kg
            + naoh * q_step / 1000.0 * p.price_naoh_kg
            + cl_dose * q_step / 1000.0 * p.price_cl_kg
            + energy * p.price_kwh
            + water_lost * p.price_water_m3
        )
        produced = 0.0 if backwashing else q_step

        return StepResult(
            settled_turb=s.settled_turb,
            filtered_turb=filtered,
            headloss=s.headloss,
            uvt=uvt,
            final_ph=final_ph,
            cl_residual=c_out,
            cl_residual_meas=s.cl_res_meas,
            thm=thm,
            log_pathogen_out=log_out,
            lrv_physical=lrv_phys,
            lrv_uv=lrv_uv,
            lrv_cl=lrv_cl,
            cost_inr=cost,
            energy_kwh=energy,
            produced_m3=produced,
            backwashing=backwashing,
            info={"coag_ph": ph_coag, "removal": removal, "toc_after": toc_after},
        )
