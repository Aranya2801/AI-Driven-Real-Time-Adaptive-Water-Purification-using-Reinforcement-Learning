# Residual reinforcement learning for chemical dosing in a simulated water treatment plant

Aranya Ghosh, Aritro Acharya, Adhip Mukhopadhyay
KIIT University, Bhubaneswar

## 1. Motivation

Most small and medium treatment plants in India still dose coagulant and chlorine from
fixed setpoints that an operator changes by hand, sometimes once per shift. Plants with
SCADA usually run simple loops: flow-paced dosing, a PI loop on chlorine residual, and
a jar-test lookup table for alum. These work well in steady conditions. They struggle
when the raw water changes fast, which on rivers like the Mahanadi happens many times
during the monsoon.

We wanted to check whether reinforcement learning can do better, and, if it can,
in which form. Our main question was whether an agent should replace the existing
control logic or sit on top of it.

## 2. Plant model

The full code is in `aquarl/plant.py`; the equations are summarised here. Time step
Δt = 5 min, flow Q = 500 m³/h. Raw water at step t has turbidity τ, pH, temperature T,
TOC, alkalinity A and pathogen load P (log10 per 100 mL).

### 2.1 Coagulation and settling

Coagulation pH after dosing alum D_a and NaOH D_n (mg/L):

    pH_c = pH_raw - 0.022 D_a / (A/80) + 0.065 D_n / (A/80)

Required alum dose and removal efficiency:

    D_req = 1.6 τ^0.55 + 3
    x     = D_a / D_req
    e     = 1 - exp(-2.2 x)              (minus up to 0.15 if x > 2.5, restabilisation)
    r     = 0.985 · e · (0.35 + 0.65 exp(-½((pH_c - 6.8)/0.9)²))

Settled turbidity follows the target τ(1 - r) + 0.3 with a first-order lag
(coefficient 0.35 per step). TOC is reduced by min(0.45, 0.012 D_a), a rough stand-in
for enhanced coagulation.

### 2.2 Filtration

Headloss h grows by 0.0035 · τ_settled per step. Above 2.2 m the filter starts to break
through: effluent turbidity is τ_settled · (0.04 + 0.5 b) + 0.06, with
b = 1 - exp(-2 (h - 2.2)). A backwash takes the filter offline for 2 steps, costs 35 m³
of water and 8 kWh, resets h to 0.3 m and adds a 0.6 NTU ripening spike that decays by
40 % per step.

Physical log removal of the pathogen surrogate is 0.8 + 1.7 r, reduced by breakthrough
and ripening, with a floor of 0.3.

### 2.3 UV

    UVT  = max(0.45, 0.97 - 0.035 τ_f - 0.025 TOC)
    dose = 40 · u · UVT                      (mJ/cm², u = lamp power 0..1)
    LRV_uv = min(4, dose/15) / (1 + 0.25 τ_f)

### 2.4 Chlorination and by-products

Free chlorine after the instant demand (0.15 TOC + 0.05 τ_f) decays first-order through
a 90-minute contact tank, with k = 0.045 · TOC · 1.06^(T-20) per hour. The log
inactivation uses the average concentration over the contact time (the CT concept)
weighted by the HOCl fraction 1 / (1 + 10^(pH - 7.54)):

    LRV_cl = min(5, 3 · CT · (0.25 + 0.75 f_HOCl) / CT_req),   CT_req = 150 · 1.07^(15 - T)

THM formation uses a power-law form like the one in Amy et al. (1987):

    THM = 11 · TOC^0.95 · Cl^0.42 · t^0.26 · (T/20)^0.9 · (pH - 2.6)^0.7 / 4^0.7   (µg/L)

Treated pathogen load is P - LRV_phys - LRV_uv - LRV_cl. A value above 0 means at least
one organism per 100 mL, which counts as a violation.

### 2.5 Costs

Alum ₹14/kg, NaOH ₹38/kg, chlorine ₹32/kg, electricity ₹7.5/kWh, water ₹6/m³. These
are rough local prices. Raw and treated water pumping is the same for every controller,
so it is not counted.

## 3. Control problem

The MDP has the 18 observations and 5 actions listed in the README. Reward per step:

    r = -cost/50 - Σ_i w_i · min(v_i, 3)

where v_i is the normalised size of violation i. The weights are 2 (turbidity), 2 (pH),
3 (low residual), 1 (high residual), 4 (pathogen) and 2 (THM). The discount is
γ = 0.99, which corresponds to a horizon of about 8 hours, roughly one filter run.

## 4. Residual policy

Following Silver et al. (2018) and Johannink et al. (2019), the residual agent gets the
plant observation together with the PI controller's proposed action a_PI (both in
[-1, 1]), and outputs δ ∈ [-1, 1]^5. The applied action is

    a = clip(a_PI + 0.5 δ, -1, 1)

so each actuator can move by at most 25 % of its range away from what the PI loop
wants. For residual PPO we initialise the policy's log standard deviation at -1.5 so
that early exploration stays close to the PI behaviour.

There are two practical reasons for this design besides learning speed. A plant already
has its control loops and an operator who trusts them, and a residual agent can be
switched off without changing anything else. The bounded correction also caps how badly
a wrong policy can behave.

## 5. Experimental setup

| | SAC | PPO |
|---|---|---|
| Steps | 150k | 1M |
| Network | 2 × 256 | 2 × 128 |
| Parallel envs | 1 | 8 |
| Other | lr 3e-4, batch 256, buffer 200k, 5k random warm-up steps | n_steps 1152, batch 256, 10 epochs, clip 0.2, reward normalisation |

Observations are normalised with running statistics (SB3 `VecNormalize`). Training
scenarios are drawn uniformly at random for each episode. Each configuration was trained
with seeds 0, 1 and 2. A SAC run took about 28 minutes and a PPO run about 4 minutes
on one CPU core.

Evaluation: 30 test days per scenario with seeds 10000-10029. Within a scenario and seed
every controller sees the same raw water and the same sensor noise. Metrics are averaged
over the 30 days and then reported as mean ± std across training seeds.

## 6. Results

See the tables in the README. The main numbers:

| | compliance (all scenarios) | cost (INR/m³) | mean THM (µg/L) |
|---|---|---|---|
| fixed | 89.3 % | 0.94 | 50.2 |
| rule_pi | 88.4 % | 0.65 | 48.2 |
| ppo | 73.2 ± 18.6 % | 0.73 | 53.8 |
| sac | 82.6 ± 3.3 % | 0.66 | 57.5 |
| ppo-res | 91.1 ± 0.7 % | 0.64 | 48.5 |
| sac-res | 90.9 ± 0.9 % | 0.68 | 48.0 |

Violation breakdown on monsoon days (share of steps):

| | turbidity | high Cl | pathogen | THM |
|---|---|---|---|---|
| fixed | 14.7 % | 0 | 1.7 % | 29.4 % |
| rule_pi | 6.3 % | 0 | 0.7 % | 18.9 % |
| sac | 6.2 % | 21.1 % | 0.3 % | 28.8 % |
| ppo-res | 4.2 % | 0 | 0.3 % | 12.3 % |
| sac-res | 4.6 % | 0.1 % | 1.2 % | 13.1 % |

Pathogen violations on shock days: fixed 4.8 %, rule_pi 13.9 %, sac 1.9 %,
ppo-res 12.6 %, sac-res 10.0 %.

## 7. Discussion

The from-scratch agents optimised the reward we wrote, and that reward did not match
what we wanted. With a penalty weight of 1 on a high residual, running 2.5 mg/L of
chlorine all day is a good deal for the agent: it pays a small penalty on some steps
and in return almost never sees a pathogen violation. A real operator would not accept
this, because of the taste complaints and the THMs. Two lessons follow. The comparison
has to be made on compliance and cost, not on reward. And penalty-weighted rewards are
a poor fit for problems with hard limits. A constrained formulation, where each limit
gets its own cost budget, would be a fairer test of from-scratch RL.

The residual agents improve on PI mainly where PI is weakest: fast turbidity changes,
where the feed-forward alum curve is a static guess. On monsoon days both residual agents
dose more alum than the PI curve asks for (30-32 mg/L on average against 28), at about
the same chlorine dose. The extra alum removes more TOC, and less TOC means fewer THMs
downstream. Treatment engineers call this enhanced coagulation. Nobody told the agents
about it; they found it from the reward.

The shock scenario shows the limit of any controller that only sees standard online
sensors. The surrogate only shows up through a 1.6× rise in turbidity and a 1.3× rise
in TOC, and those are smaller than normal storm variation. Detecting such events needs
better sensing, not better control.

## 8. Future work

- Constrained RL (Lagrangian PPO or SAC) with one constraint per water quality limit.
- Calibrate the raw-water generator on CPCB / Odisha State Pollution Control Board
  river monitoring data.
- Add a simulated online E. coli or UV254-difference alarm and check whether the agent
  learns to use it during shock events.
- Test against a fault-injected plant (dosing pump failure, chlorine running out).

## References

1. G. L. Amy, P. A. Chadik, Z. K. Chowdhury. Developing models for predicting
   trihalomethane formation potential and kinetics. Journal AWWA 79(7), 1987.
2. T. Silver, K. Allen, J. Tenenbaum, L. Kaelbling. Residual policy learning.
   arXiv:1812.06298, 2018.
3. T. Johannink et al. Residual reinforcement learning for robot control. ICRA 2019.
4. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. Proximal policy
   optimization algorithms. arXiv:1707.06347, 2017.
5. T. Haarnoja, A. Zhou, P. Abbeel, S. Levine. Soft actor-critic. ICML 2018.
6. A. Raffin et al. Stable-Baselines3: reliable reinforcement learning implementations.
   JMLR 22(268), 2021.
7. Bureau of Indian Standards. IS 10500:2012 Drinking Water - Specification.
8. US EPA. Stage 1 Disinfectants and Disinfection Byproducts Rule, 1998.
