# cartpole-world-model
<!-- DRAFT assembled from Avery's own notes and results (Dec 13-15, 2026).
     Avery: rewrite anything that doesn't sound like you, check every number
     against the notebook, and delete these comments before pushing. -->

# CartPole World Model + Planner

I built a CartPole world model (current state + action → next state) and a planner that uses it to imagine action sequences and pick the lowest-cost one. Lower prediction loss didn't mean higher reward: planner scores ranged ~180–440 across models with nearly identical test loss.

## Why

I want to work on world models and physical AI. Before using big models, I wanted to build the whole loop myself on a simple problem: collect data, learn a model of the world, and use it to plan. CartPole was a good first step: the goal is simple, the environment is easy to simulate, I could collect my own data, and there is a lot of research on it that I could read and apply.

## What I built

1. **Data collection:** 400 episodes of random actions in Gymnasium's `CartPole-v1` (~9k transitions). Each row is (state, action) → next state.
2. **World model (M):** a small neural net, 5 inputs (4 state values + action) → 64 → 64 → 4 outputs, ReLU activations. Trained with MSE loss, backpropagation and the Adam optimizer (lr 0.001, 500 full-batch steps). Held-out test set: the last 1/4 of the data, split by episode.
3. **Rollouts:** feeding M its own predictions to imagine several steps ahead, and measuring how fast the error grows.
4. **Planner (random-shooting MPC):** at every real step, sample 100 random 10-step action sequences, imagine each one with M, score it with a cost function, take only the first action of the cheapest plan, then replan.

**Loss vs cost:** loss is what M trains on (next-state prediction error). Cost is what the planner minimizes:

```
cost = Σ over 10 imagined steps of
       (θ/0.21)²  +  a·(x/2.4)²  +  c·(ẋ/1.93)²  +  d·(θ̇/2.67)²
```

Each term is divided by its limit (or its max in the data) so they're on the same scale, and squared so the sign doesn't matter and big deviations cost much more.

## Results

### 1. The model predicts one step well
- Test loss ≈ **1.4e-4** vs a do-nothing baseline (predict "next state = current state") of ≈ **3.1e-2**: about **200× better**.

### 2. Errors compound over a rollout
- Mean rollout error: ≈ 3.5e-5 at step 1, **8e-4 at step 10**, **5.2e-3 at step 20**. On a log plot it's close to a straight line, so the error grows roughly exponentially.
- [ADD: rollout plot, simulated vs one-step error]

### 3. The planner balances the pole
- Random actions last **~23 steps** on average. The planner averaged up to **~440 steps** (the max is 500).

### 4. Cost design: simpler was better
- Sweep over weights a, c, d ∈ {0, 1, 5} (angle weight fixed at 1, 5 episodes each): the top combos were within noise of each other, but **every combo that heavily penalized cart speed (c = 5) was at the bottom (107–193 steps)**. To catch a falling pole, the cart has to move fast, so punishing speed makes it fail.
- Rerun with 20 episodes on one model: angle-only **442 ± 63**, angle + position **419 ± 71**, angle + position + 5×pole-spin **391 ± 74** (± = std; each mean is about ±15). Angle-only vs pole-spin is a real gap; angle-only vs angle + position is a tie.

### 5. Better prediction didn't mean better planning
I trained 5 models on the **same data** with different random starting weights, and measured each one's test loss, step-10 rollout error and planner score (angle-only cost, 20 episodes).

| Model | Test loss | Step-10 rollout error | Planner mean steps |
|---|---|---|---|
| 0 | 1.0e-4 | 1.9e-3 | 198 |
| 1 | 1.0e-4 | 2.1e-3 | 182 |
| 2 | 1.0e-4 | 1.3e-3 | 192 |
| 3 | 8.4e-5 | 1.9e-3 | 207 |
| 4 | 1.0e-4 | 2.7e-3 | **296** |
| earlier model | 1.4e-4 | 8e-4 | 442 |

[ADD: scatter plot, step-10 rollout error vs planner score]

Across 6 models with nearly identical test loss, **neither test loss nor step-10 rollout error reliably predicted planner reward**. The model with the worst rollout error scored best of the five. Random initialization alone moved the score a lot. <!-- Avery: confirm the earlier model used the same data before keeping "same data" for it -->

## What I learned
- **Objective mismatch:** training M to be accurate one step ahead isn't the same as training it to be useful for control. This matches Lambert et al., *Objective Mismatch in Model-based RL* (2020).
- **My hypothesis for why:** the test data comes from random actions (mostly a falling pole), but a working planner spends most of its time near upright. So my error metric grades M on states the planner barely visits.
- **Compounding error:** small one-step errors grow fast when a model feeds on its own predictions.
- **Experiment design:** change one variable at a time, run enough episodes (std/√n), and save models so results are reproducible.
- Tools: NumPy, PyTorch (building and training models), Gymnasium.

## Next
- **On-policy data loop (like PETS, Chua et al. 2018):** record the states the planner actually visits, add them to the random data, retrain, repeat. Then check whether rollout error on *planner* states predicts reward.
- Replace random shooting with CEM, and try an ensemble of models.

## How to run
[ADD: open `cartpole_world_model.ipynb` in Colab and run all cells; list the packages: gymnasium, torch, numpy, matplotlib]
