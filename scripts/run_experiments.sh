#!/usr/bin/env bash
# Reproduces everything in results/. About 1.5 h on a 2-core laptop CPU, no GPU needed.
set -e
cd "$(dirname "$0")/.."

for seed in 0 1 2; do
  python -m aquarl.train --algo sac --steps 150000 --seed $seed
  python -m aquarl.train --algo sac --residual --steps 150000 --seed $seed
  python -m aquarl.train --algo ppo --steps 1000000 --seed $seed
  python -m aquarl.train --algo ppo --residual --steps 1000000 --seed $seed
done

python -m aquarl.evaluate --runs runs --episodes 30 --out results
python -m aquarl.plots --runs runs --results results
