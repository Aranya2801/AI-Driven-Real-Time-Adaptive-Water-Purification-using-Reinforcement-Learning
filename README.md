# AI-Driven Real-Time Adaptive Water Purification using Reinforcement Learning

[![tests](https://github.com/Aranya2801/AI-Driven-Real-Time-Adaptive-Water-Purification-using-Reinforcement-Learning/actions/workflows/tests.yml/badge.svg)](https://github.com/Aranya2801/AI-Driven-Real-Time-Adaptive-Water-Purification-using-Reinforcement-Learning/actions/workflows/tests.yml)

Can an RL agent run the chemical dosing of a drinking water plant better than the
usual rule-based control? We built a simulator of a small conventional treatment plant
(coagulation, sand filtration, UV, chlorination), trained PPO and SAC agents on it, and
compared them with a fixed-dose setup and a PI controller of the kind found in plant
SCADA systems.

Short version of what we found:

- Agents trained from scratch learn something, but not something you would deploy.
  SAC gets the best reward of all controllers and still breaks a limit more often than
  the PI controller does, because it found that a slightly high chlorine residual costs
  less in the reward than the chemicals it saves.
- Residual RL works much better. Here the PI controller stays in charge and the agent
  only adds a bounded correction. That raised overall compliance from 88.4 % to about
  91 % at the same running cost, with almost all of the gain on monsoon days (75 % to
  82-84 %).
- Contamination shocks are still the weak spot. Pathogens are not measured online, and
  the only hint the plant gets is a moderate rise in turbidity, so every controller
  that doses chlorine sparingly gets caught. The fixed-dose plant does best here, simply
  because it always runs high chlorine, at almost twice the cost.

Everything below is from a simulation. The plant model is a lumped, hand-tuned model,
not a calibrated digital copy of a real plant. See [limitations](#limitations).

## Team

This project was done at KIIT University, Bhubaneswar, by:

| Name | Roll no. |
|---|---|
| Aranya Ghosh | 2006113 |
| Aritro Acharya | 2006010 |
| Adhip Mukhopadhyay | 2006303 |

All three authors are credited equally. If you use the code, please cite it using
[CITATION.cff](CITATION.cff).

## The problem

A plant operator has to keep treated water inside several limits at once, and the
limits pull against each other:

- More alum clears turbidity, but it costs money and drops the pH.
- More chlorine gives better disinfection, but it also forms trihalomethanes (THMs).
- Higher pH helps the final water, but hypochlorous acid is a weaker disinfectant above
  pH 7.5.
- Backwashing the filter restores it, but the filter is offline for a while, you throw
  away water, and the first water after a backwash is turbid.

The raw water keeps changing as well. On a monsoon day in eastern India the turbidity
can go up ten times within an hour after rain upstream.

## Simulator

`aquarl/plant.py` models one treatment train at 500 m³/h with a 5-minute time step.
One episode is one day (288 steps).

| Unit | What is modelled |
|---|---|
| Pre-alkalisation + coagulation + settling | jar-test style dose requirement that grows sub-linearly with turbidity, pH optimum around 6.8, alkalinity consumption by alum, restabilisation when overdosed, TOC removal (enhanced coagulation), first-order lag of the settled water |
| Rapid sand filter | headloss builds up with solids loading, breakthrough above 2.2 m, backwash takes 2 steps and uses 35 m³ of water, ripening spike afterwards |
| UV | dose depends on transmittance (lowered by turbidity and organics), particle shielding |
| Chlorine contact tank | instant demand + first-order bulk decay (faster in warm water and with more TOC), CT-based inactivation weighted by the HOCl fraction at the final pH |
| By-products | THM formation as a power law of TOC, chlorine dose, time, temperature and pH, in the form used by Amy et al. (1987) |

The pathogen in the model is a lumped surrogate, closer to Giardia than to E. coli in
how hard it is to kill with chlorine. With an E. coli-like organism, chlorine alone wins
by a huge margin and there is nothing left to learn.

Raw water comes from four scenarios (`aquarl/scenarios.py`):

| Scenario | What happens |
|---|---|
| `dry` | 6-20 NTU, now and then a rain event |
| `monsoon` | 20-50 NTU base, about two storm events per day reaching several hundred NTU, more organics, warm water |
| `shock` | dry-season water plus a 2-5 hour sewage-type contamination (+2 to +3 log pathogens), with only a mild turbidity rise |
| `drift` | dry-season water, but the outlet pH probe slowly fouls (reads up to 1 unit low by the end of the day) and the raw turbidimeter loses 40 % gain |

### What the controller sees and does

Observation (18 values, noisy): raw turbidity, pH, temperature and UV254, settled and
filtered turbidity, filter headloss, outlet pH, chlorine residual (from a lagged
analyser), UV transmittance, a backwash flag, time of day, and the previous action.
Pathogens and THMs are not in the observation, since real plants do not measure them
online either.

Action (5 values): alum dose (0-80 mg/L), NaOH dose (0-25 mg/L), chlorine dose
(0-6 mg/L), UV lamp power (0-1), and a backwash request.

### Limits and reward

| Parameter | Limit | Source |
|---|---|---|
| Turbidity | ≤ 1 NTU | IS 10500:2012 acceptable limit |
| pH | 6.5-8.5 | IS 10500:2012 |
| Free residual chlorine | 0.2-2.0 mg/L | 0.2 minimum from IS 10500; 2.0 upper bound chosen by us |
| Pathogen surrogate | < 1 per 100 mL | "not detectable" |
| Total THMs | ≤ 80 µg/L | USEPA MCL (IS 10500 lists the THMs individually) |

The reward per step is minus the running cost (alum, NaOH, chlorine, UV and backwash
energy, wasted water, at rough Odisha prices in INR) minus a weighted penalty for each
limit that is exceeded, scaled by how far it is exceeded. "Compliance" in the results
is the share of steps where every limit was met.

## Controllers

| Name | Description |
|---|---|
| `fixed` | constant setpoints (alum 30, NaOH 6, Cl 2.2 mg/L, UV 50 %), backwash at 2 m headloss |
| `rule_pi` | alum from a jar-test curve on raw turbidity, PI loop on chlorine residual (target 0.7 mg/L) with feed-forward on UV254, PI loop on outlet pH, UV scaled with filtered turbidity, backwash at 2 m |
| `ppo`, `sac` | Stable-Baselines3 agents acting on the plant directly |
| `ppo-res`, `sac-res` | residual agents: final action = PI action + 0.5 × agent output (clipped), so the agent can move each actuator by at most a quarter of its range |

Agents were trained on randomly mixed scenarios: SAC for 150k steps, PPO for 1M steps
(PPO is much cheaper per step), with 3 seeds each. All training ran on a 2-core CPU.
Evaluation uses 30 held-out days per scenario (seeds 10000-10029, never seen in
training), and every controller gets the same raw water and sensor noise.

## Results

Share of steps with all limits met (%), mean ± std over 3 training seeds:

| Controller | dry | monsoon | shock | drift | all |
|---|---|---|---|---|---|
| fixed | 99.7 | 62.8 | 94.8 | 99.7 | 89.3 |
| rule_pi | 99.4 | 75.2 | 85.9 | 93.0 | 88.4 |
| ppo | 81.1 ± 17.5 | 50.4 ± 21.2 | 79.3 ± 17.8 | 82.1 ± 18.4 | 73.2 ± 18.6 |
| sac | 93.0 ± 3.7 | 54.6 ± 7.4 | 90.2 ± 2.8 | 92.8 ± 5.5 | 82.6 ± 3.3 |
| ppo-res | 99.3 ± 0.2 | 83.6 ± 3.8 | 86.9 ± 0.3 | 94.8 ± 2.8 | 91.1 ± 0.7 |
| sac-res | 97.7 ± 0.3 | 81.8 ± 3.3 | 88.8 ± 1.6 | 95.1 ± 1.5 | 90.9 ± 0.9 |

Running cost (INR per m³ produced, chemicals + UV/backwash energy + wasted water):

| Controller | dry | monsoon | shock | drift | all |
|---|---|---|---|---|---|
| fixed | 0.90 | 1.06 | 0.91 | 0.90 | 0.94 |
| rule_pi | 0.49 | 0.94 | 0.50 | 0.66 | 0.65 |
| ppo | 0.59 ± 0.06 | 1.13 ± 0.06 | 0.60 ± 0.07 | 0.57 ± 0.03 | 0.73 ± 0.05 |
| sac | 0.51 ± 0.03 | 1.12 ± 0.16 | 0.52 ± 0.03 | 0.48 ± 0.03 | 0.66 ± 0.06 |
| ppo-res | 0.46 ± 0.03 | 0.98 ± 0.03 | 0.48 ± 0.02 | 0.63 ± 0.02 | 0.64 ± 0.01 |
| sac-res | 0.52 ± 0.02 | 1.02 ± 0.02 | 0.53 ± 0.03 | 0.65 ± 0.02 | 0.68 ± 0.02 |

![per-scenario comparison](results/figures/scenario_comparison.png)

### What is going on

#### Pure RL games the reward

Both from-scratch agents dose chlorine at around
2.2-3 mg/L, roughly twice what the PI loop uses. Breaking the 2.0 mg/L residual limit
only costs a small penalty, and the extra chlorine gives them a big disinfection margin.
That is why pure SAC does well on shock days (90 %) and has the best reward of any
controller, while its residual is too high on 4-21 % of steps and its THMs are the
highest in the table. PPO from scratch was very seed-dependent: two seeds ended at 80 % and 87 % overall
compliance, the third at 52 %. We think this says more about our
reward weights than about the algorithms. With heavier weights the agents might behave
better, but then the weights become hand-tuned rules of their own.

#### Residual agents win on monsoon days

On monsoon days they dose 2-4 mg/L more alum on
average than the PI controller. This removes more organic carbon, which leads to fewer THM
violations (18.9 % of steps for PI, 12-13 % for the residual agents) and fewer
turbidity violations (6.3 % vs 4.2-4.6 %), at about the same cost. Across seeds the
spread is small (std ≤ 0.9 points overall), which is a big difference from the
from-scratch agents.

#### Shock days are mostly unsolved

In the shock case all the low-chlorine controllers
let the surrogate through for most of the event (10-14 % of steps for PI and the
residual agents). The plot below is one test day. The SAC residual agent pushes chlorine
up during the event, but only after it is already well under way, and it had dropped
its chlorine slightly before the event too. Without an online pathogen signal (or a
proxy like an online E. coli analyser or a jump in UV254), keeping a safety margin all
the time is the only defence, which is what the fixed-dose plant does by accident.

![shock day](results/figures/shock_day.png)

#### Drift: a small gain

The residual agents lose a bit less to the fouled pH probe than
PI does (95 % vs 93 %). We hoped they would learn to compare the raw and outlet pH
readings and ignore the bad one; there is no clear sign that they did.

Training curves:

![learning curves](results/figures/learning_curves.png)

The residual agents start near the PI controller's return and improve slowly. The
from-scratch agents start far lower. SAC catches up within about 50k steps, while PPO
was still improving at 1M steps.

Per-episode numbers are in `results/eval_episodes.csv` and the summaries are in
`results/summary_*.csv`. A longer write-up with the model equations is in
[docs/report.md](docs/report.md).

## Running it

Python 3.10 or newer.

```bash
pip install -r requirements.txt
python -m pytest            # 15 tests, a few seconds

# one agent
python -m aquarl.train --algo sac --residual --steps 150000 --seed 0

# evaluate everything in runs/ against the baselines, then make the figures
python -m aquarl.evaluate --runs runs --episodes 30 --out results
python -m aquarl.plots --runs runs --results results

# or the whole thing (about 1.5 h on 2 CPU cores)
bash scripts/run_experiments.sh
```

To use the environment in your own code:

```python
from aquarl import WaterTreatmentEnv

env = WaterTreatmentEnv(scenario="monsoon")   # or None for a random scenario each reset
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info["filtered_turb"], info["cl_residual"], info["thm"], info["compliant"])
```

## Repository layout

```
aquarl/
  plant.py        treatment plant model
  scenarios.py    raw water generators (dry / monsoon / shock / drift)
  env.py          Gymnasium environment, limits, reward
  baselines.py    fixed-dose and rule-based PI controllers
  residual.py     residual RL wrapper
  train.py        SB3 training (PPO, SAC, TD3)
  evaluate.py     evaluation on held-out days
  plots.py        figures
tests/            unit tests for the plant model and the environment
results/          evaluation CSVs and figures used in this README
docs/report.md    longer write-up
scripts/          script to reproduce all results
```

Trained models are not committed (`runs/` is in `.gitignore`); the script above
recreates them.

## Limitations

- The plant model is hand-tuned. The coefficients put values in realistic ranges, but
  they were not fitted to any plant's data, so the absolute numbers (compliance %,
  INR/m³) should not be read as predictions for a real plant. The comparisons between
  controllers are the useful part.
- One filter, no storage dynamics, no hydraulic changes in flow rate.
- The reward weights shape the behaviour a lot (see the chlorine finding above). A
  constrained RL formulation (for example, Lagrangian PPO) is the obvious next step.
- No real sensor data has been used yet. The next step would be to replay recorded
  raw-water time series (CPCB river monitoring data, or a plant's SCADA logs if we can
  get them) through the simulator.

## References

- G. L. Amy, P. A. Chadik, Z. K. Chowdhury, "Developing models for predicting
  trihalomethane formation potential and kinetics", *Journal AWWA* 79(7), 1987.
- T. Johannink et al., "Residual reinforcement learning for robot control", ICRA 2019.
- T. Silver, K. Allen, J. Tenenbaum, L. Kaelbling, "Residual policy learning",
  arXiv:1812.06298, 2018.
- J. Schulman et al., "Proximal policy optimization algorithms", arXiv:1707.06347, 2017.
- T. Haarnoja et al., "Soft actor-critic: off-policy maximum entropy deep reinforcement
  learning with a stochastic actor", ICML 2018.
- A. Raffin et al., "Stable-Baselines3: reliable reinforcement learning
  implementations", *JMLR* 22(268), 2021.
- Bureau of Indian Standards, IS 10500:2012 Drinking Water - Specification.

## License

MIT, see [LICENSE](LICENSE).
