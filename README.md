# CartPole World Model + Planner


![CartPole balanced for 500 steps by the CEM planner](cartpole.gif)


I built a CartPole world model (current state + action → next state) and a planner that uses it to imagine action sequences and pick the lowest-cost one. Lower prediction loss didn't mean higher reward: planner scores ranged ~180–440 across models with nearly identical test loss. Retraining on the planner's own data took the weakest model from 137 to 500 steps, and a control showed it was the data, not extra training.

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

![Rollout error did not predict planner score](rollout_vs_score.png)

Across 6 models with nearly identical test loss, **neither test loss nor step-10 rollout error reliably predicted planner reward**. The model with the worst rollout error scored best of the five. Random initialization alone moved the score a lot. 

## Results v2
### 6. An ensemble didn't help
I trained 5 models and had the planner average their predictions. Even with an ensemble, there was no significant score difference: ensemble 178.7 vs single-model average 199.0 (10 episodes per model). The 5 models differed in random initialization but shared the same random-policy data, so they shared the same blind spot (bias). Averaging reduces variance, not bias.

### 7. CEM didn't help overall, and hurt one model
CEM optimizes the potential plans that the planner sees to push more and more towards the lowest cost (top 10 elite results) instead of randomly picking between the 1,024 possible 10-step plans. Across the same 5 models (10 episodes each), CEM averaged 206.8 vs 199.0 for random shooting, a gain of +8 that is within noise. There was one real drop, M3 (173.7 → 137.1, larger than its noise line of 25.7). The reason is that CEM finds the model's mistakes faster as a result of the process (exploitation): the plans it picked were lowest cost according to M3's predictions, but worse in the real environment.

### 8. Retraining on the planner's own data fixed it

The on-policy loop runs the planner like normal, saves the real state transitions from each env step, and after each episode adds these real transitions to the random data. After every 5 episodes (one iteration), it retrains the model for 500 steps, then repeats the cycle. It started from M3, the model CEM had exploited. Over 6 iterations, the mean score (5 episodes each) went 136.6 → 342.8 → 465.0 → 421.8 → 394.0 → 442.8 → 500.0, and in the last iteration all 5 episodes hit 500.

There was an initial bump, then a plateau, then a much better result, but because the max cap is set at 500, we can't see how much higher the last iteration would have gone. Section 9 checks whether this came from the on-policy data or just from more training steps.

### 9. Control: was it the data or just more training?

Did the loop improve because of the on-policy data, or just because the model got 500 more training steps each round? To check, I ran a control: the same M3, trained on random data only, in 6 rounds of 500 steps (3,000 total), scored after each round with the same planner (CEM) and 5 episodes per round. Adam was re-initialized each round in both runs, so the only difference was the training data.

At 500 steps, both were about the same (326.6 random-only vs 342.8 on-policy). After that, random-only stayed around 170 to 280, while the on-policy loop reached 394 to 500.

![On-policy data, not extra training, drives improvement](control.png)

This means the first 500 steps fixed an undertrained model, and the planner data fixed the bias that the trained model still had.

**Caveats:**

- **Small samples:** each point is only 5 episodes, so single points are noisy. The gap is clear from 1,000 steps on (larger than 2× the combined standard error at every point).
- **The 500 cap:** the loop's final score is a floor, not its true score, so the real gap at 3,000 steps is at least 263, probably more. Error bars above 500 come from ±1 std being symmetric.
- **Why random-only got worse (my hypothesis):** more training on random-policy data made the model fit those states better, while its errors in the near-upright states the planner visits remained, and CEM kept exploiting those errors. I haven't tested this directly.

## What I learned
- **Objective mismatch:** training M to be accurate one step ahead isn't the same as training it to be useful for control. This matches Lambert et al., *Objective Mismatch in Model-based RL* (2020).
- **My hypothesis for why:** the test data comes from random actions (mostly a falling pole), but a working planner spends most of its time near upright. So my error metric grades M on states the planner barely visits.
- An ensemble only cancels errors the models don't share. If every model has the same blind spot (bias), averaging them doesn't fix it.
- A stronger planner can make a model worse in practice: CEM searched harder and found plans that exploited model 3's mistakes.
- **Compounding error:** small one-step errors grow fast when a model feeds on its own predictions.
- **Experiment design:** change one variable at a time, run enough episodes (std/√n), and save models so results are reproducible.
- Tools: NumPy, PyTorch (building and training models), Gymnasium.

## Next
- **Push-T world model (state version):** same recipe (random data, MLP world model, CEM planner, on-policy loop) on a harder 2D pushing task.
- **"Judge before you run":** use a world model to predict whether a pretrained robot policy (LeRobot diffusion policy) will succeed before running it.
- **Later:** learn from pixels instead of state, then a 3D arm in simulation.

## How to run

1. Open `First_World_Model.ipynb` in Google Colab (File → Open notebook → GitHub tab, then paste this repo's URL).
2. Run the cells top to bottom. Colab already has PyTorch, NumPy and Matplotlib; the first cell installs Gymnasium (`pip install "gymnasium[classic-control]"`).
3. The notebook mounts Google Drive and saves models to `MyDrive/cartpole/`, so approve the Drive pop-up when it appears. Section 3 must run before anything that loads `model_{i}.pt`.
4. Runtime: data collection and training take under a minute on CPU. Planner experiments are slow (about 0.6 s per environment step with CEM), so a 5-episode evaluation can take 10 to 20 minutes.
