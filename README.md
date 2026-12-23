# Flappy Bird RL: tabular Q-learning vs DQN

CMP4501 Introduction to Artificial Intelligence and Expert Systems, Fall 2026, course project report.

**Group 3:** Emirhan Kılıç (2202372), Yakup Nail Ceylan (2365006), Gökhan Yavuz (2202647)

**Environment:** `FlappyBird-v0` from `flappy-bird-gymnasium` 0.4.0 · **Project page with playable videos:** https://emirhannkilic.github.io/flappy-bird-rl/

**Question.** Given the same three state features, the same exploration schedule and the same budget of 3 million steps, does a small DQN learn Flappy Bird better than tabular Q-learning?

**Answer.** DQN has the higher mean score at 3M steps, 253.5 ± 192.3 pipes against 84.7 ± 61.1 for Q-learning (mean ± standard deviation over 5 seeds). The seeds disagree too much to claim that DQN is better: single DQN seeds range from 57 to 472. Both methods beat a random agent (0.0), and all ten trained agents beat a hand-written rule (31.4 ± 2.2).

**Contents:** [1. Environment and problem](#1-environment-and-problem) · [2. Method](#2-method) · [3. Reward and penalty design](#3-reward-and-penalty-design) · [4. Exploration](#4-exploration) · [5. Experiments and comparisons](#5-experiments-and-comparisons) · [6. Results](#6-results) · [7. Videos](#7-videos) · [8. Discussion](#8-discussion) · [9. How to run](#9-how-to-run) · [Contributions](#contributions) · [Use of AI Tools](#use-of-ai-tools) · [References](#references)

## 1. Environment and problem

The bird stays at a fixed horizontal position while pipes move towards it at 4 px per step. Each pair of pipes leaves a 100 px gap at one of eight random heights. The goal is to pass as many pipes as possible, and the score is the number of pipes passed.

<p align="center"><img src="docs/figures/env.png" width="220" alt="A frame of Flappy Bird: the yellow bird on the left inside the gap between an upper and a lower green pipe"></p>
<p align="center"><em>Figure 1. One rendered frame (288 × 512 px). The bird has to go through the gap between the upper and lower pipe.</em></p>

The task is hard for three reasons. One wrong flap ends the episode. An action's effect shows up many steps later, because the bird has to start climbing or falling well before it reaches a gap. And a random agent never passes a single pipe, so useful experience is rare at the start.

We formulate it as a Markov decision process $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$:

| Component | Description |
|---|---|
| Observation | 12 numbers in raw pixels (`use_lidar=False`, `normalize_obs=False`): left edge, gap top and gap bottom for three pipes, then the bird's height, vertical velocity and rotation |
| State $\mathcal{S}$ used by the agents | Three features $(d_x, d_y, v_y)$ derived from the observation, see below |
| Actions $\mathcal{A}$ | 2 discrete actions: 0 = do nothing, 1 = flap (sets the vertical velocity to −9 px/step) |
| Transitions $P$ | Deterministic physics (gravity adds 1 px/step² up to a falling speed of 10). The only randomness is the height of each new gap |
| Reward $R$ | +0.1 for surviving a step, +1 for passing a pipe, −0.5 above the top of the screen, −1 for crashing |
| Discount $\gamma$ | 0.99 |
| Termination | The bird hits a pipe or the ground |
| Truncation | The score reaches a limit: 100 pipes in training, 500 in the final evaluation |

With $y_t$ the height of the bird's top edge (larger means lower on the screen), $v_t$ its vertical velocity and $x_t$ the left edge of a pipe, one step of the transition function $P$ is

```math
v_{t+1} = \begin{cases} -9 & a_t = 1 \\ \min(v_t + 1,\, 10) & a_t = 0 \end{cases} \qquad y_{t+1} = y_t + v_{t+1}, \qquad x_{t+1} = x_t - 4 .
```

The bird cannot fall below the ground, and a flap has no effect once it is 48 px or more above the screen. The gap height of each new pipe is drawn uniformly from eight values.

There is no opponent. A policy $\pi(a \mid s)$ gives the probability of action $a$ in state $s$. The goal is the policy with the highest expected discounted return

```math
J(\pi) = \mathbb{E}_\pi \left[ G_0 \right], \qquad G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}, \qquad 0 \le \gamma < 1,
```

where $r_{t+k+1}$ is the reward received $k+1$ steps after time $t$.

The problem is partially observable for our agents. The raw observation covers the bird and the pipes on screen but hides pipes that have not entered the screen yet, and our three features also leave out the bird's absolute height and every pipe after the target pipe.

### State representation

Neither agent sees the raw 12 numbers. From them we compute ([src/features.py](src/features.py)):

```math
d_x = x_{\text{pipe}} - x_{\text{bird right}}, \qquad d_y = \left(y + \tfrac{h}{2}\right) - \frac{g_{\text{top}} + g_{\text{bottom}}}{2}, \qquad v_y
```

- $d_x$ is the horizontal distance from the bird's right edge to the left edge of the target pipe. It is negative while the bird is inside the pipe.
- $d_y$ is the vertical distance from the bird's centre to the gap centre, where $y$ is the bird's top edge, $h = 24$ px its height, and $g_{\text{top}}, g_{\text{bottom}}$ the edges of the gap. It is positive when the bird is too low.
- $v_y$ is the vertical velocity.

The target pipe is the first one whose right edge has not yet passed the bird's left edge. The simpler choice, the next pipe whose centre is ahead, would switch to the next gap while the bird could still hit the current pipe. The absolute height $y$ is left out and is used only in ablations.

## 2. Method

Both methods are model-free and off-policy, and both learn the action-value function $Q(s, a)$, the expected return of taking action $a$ in state $s$ and acting greedily afterwards. They differ in how they store it: Q-learning uses a table over discretised states, DQN a neural network over continuous inputs.

Both estimate the optimal action-value function $Q^*$, which satisfies the Bellman optimality equation [3]

```math
Q^*(s, a) = \mathbb{E} \left[ r + \gamma \max_{a'} Q^*(s', a') \mid s, a \right],
```

where $s'$ is the next state, $r$ the reward for the step and $a'$ an action available in $s'$.

### 2.1 Tabular Q-learning

Each feature $f_i$ is clipped to a fixed range $[l_i, u_i]$ and divided into $n_i$ equal bins:

```math
\phi_i(f_i) = \min\left(\max\left(\left\lfloor \frac{f_i - l_i}{u_i - l_i}\, n_i \right\rfloor, 0\right), n_i - 1\right)
```

Here $\phi_i(f_i)$ is the bin index of feature $f_i$, counted from 0.

| Feature | Range | Bins |
|---|---|---|
| $d_x$ | −86 to 198 px | 8 |
| $d_y$ | −105 to 105 px | 9 |
| $v_y$ | −9 to 11 px/step | 10 |

This gives $8 \times 9 \times 10 = 720$ states and a table of 1440 values, all starting at zero. After each step the table is updated with [1]

```math
Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_{t+1} + \gamma (1 - d_{t+1}) \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \right],
```

where $\alpha$ is the learning rate and $d_{t+1}$ is 1 if the bird crashed and 0 otherwise. An episode cut off by the score limit does not count as a crash, so it still bootstraps from the next state. Ties between the two actions go to "do nothing". The method suits this task because three features are enough to describe the local situation, so a small table is visited often.

### 2.2 DQN

DQN [2] replaces the table with a network $Q_\theta$ with weights $\theta$. The three features are scaled to $[-1, 1]$ and pass through two hidden layers of 64 ReLU units to two outputs, one per action. This removes the binning and lets similar states share what was learned. The network minimises

```math
L(\theta) = \mathbb{E}_{(s,a,r,s',d) \sim \mathcal{D}} \left[ H\left( r + \gamma (1 - d) \max_{a'} Q_{\bar\theta}(s', a') - Q_\theta(s, a) \right) \right],
```

```math
H(\delta) = \begin{cases} \tfrac{1}{2}\delta^2 & |\delta| < 1 \\ |\delta| - \tfrac{1}{2} & \text{otherwise} \end{cases}
```

where $\delta$ is the temporal-difference error, the target minus the current estimate (the argument of $H$ in the loss), $\mathcal{D}$ is a replay buffer of past transitions, $d$ is 1 if the transition ended in a crash, $H$ is the Huber loss, and $\bar\theta$ are the weights of a target network copied from $\theta$ every 2000 steps. After the warm-up, every 4 steps a batch of 64 transitions is drawn uniformly from $\mathcal{D}$ and Adam takes one gradient step on $L(\theta)$. No gradient flows through the target, because $\bar\theta$ is held fixed. Replay breaks the correlation between consecutive frames, and the target network keeps the regression target from moving at every update. This is our own PyTorch implementation of plain DQN with no extensions ([src/agents/dqn.py](src/agents/dqn.py)).

We chose DQN as the second method because it uses the same Bellman target as Q-learning and changes how $Q$ is represented. The comparison therefore tests a table against a function approximator.

### 2.3 Baselines

- **Random (uniform):** flaps with probability 0.5.
- **Random (biased):** flaps with probability 0.1.
- **Heuristic:** flaps when the bird is more than 8 px below the gap centre, $d_y > 8$.

## 3. Reward and penalty design

We train on the environment's own reward and add no shaping term. The events overwrite each other, so exactly one value is given per step:

```math
R(s, a, s') = \begin{cases} -1 & \text{the bird crashes} \\ -0.5 & \text{otherwise, if it is above the top of the screen} \\ +1 & \text{otherwise, if it passes a pipe} \\ +0.1 & \text{otherwise} \end{cases}
```

- **Bonuses.** The +1 is the real goal. The +0.1 makes the signal dense: before the agent has passed any pipe, living longer is the only thing that earns reward.
- **Penalties.** The −1 punishes the crash itself. The −0.5 stops the bird from sitting above the screen, where it would then hit the next upper pipe.

The change we tested is **removing the +0.1 survival reward**, because it could teach the agent to survive rather than to pass pipes. A wrapper ([src/env.py](src/env.py)) sets it to zero during training and keeps the other three values, while the evaluation score stays the number of pipes passed. Both methods still learned without it (section 6.3), so we kept the original reward for the main experiment.

## 4. Exploration

Both agents use the same $\varepsilon$-greedy strategy with a linear decay over environment steps $t$:

```math
\varepsilon_t = 1.0 + \min\left(\frac{t}{300\,000},\, 1\right)(0.05 - 1.0)
```

So $\varepsilon$ falls from 1.0 to 0.05 over the first 300k steps, 10% of the budget, and stays at 0.05 until the end.

The difference from the textbook version is the random action. With probability $\varepsilon$ the agent does not choose uniformly but flaps with probability $p_{\text{flap}} = 0.05$:

```math
a_t = \begin{cases} \text{flap with probability } p_{\text{flap}}, \text{ else do nothing} & \text{with probability } \varepsilon_t \\ \arg\max_a Q(s_t, a) & \text{with probability } 1 - \varepsilon_t \end{cases}
```

A flap moves the bird up far more than one step of gravity pulls it down. Flapping half of the time pins the bird to the ceiling, and it dies at the first pipe after about 50 steps without seeing a gap. Rare flaps keep it at useful heights. Evaluation is always greedy, with no exploration.

## 5. Experiments and comparisons

**What we compared**

1. Q-learning against DQN and the three baselines (sections 6.1 and 6.2).
2. Thirteen ablations that each change one factor and keep the rest fixed (section 6.3): table resolution, adding the height $y$, removing the survival reward, and the exploration flap probability.

**Hyperparameters**

| Hyperparameter | Q-learning | DQN |
|---|---|---|
| Learning rate | 0.1 | 3e-4 (Adam) |
| Discount $\gamma$ | 0.99 | 0.99 |
| $\varepsilon$ start, end, decay steps | 1.0, 0.05, 300k | 1.0, 0.05, 300k |
| $p_{\text{flap}}$ | 0.05 | 0.05 |
| State | 720 bins | 3 inputs, 64-64 hidden units |
| Batch size / replay buffer | – | 64 / 50k |
| Warm-up / update interval | – / every step | 5k steps / every 4 steps |
| Target network sync | – | every 2k steps |
| Gradient norm clip | – | 10 |
| Training steps per seed | 3M | 3M |
| Seeds | 0 to 4 | 0 to 4 |

**Tuning.** Q-learning was tuned on seeds 100 to 102, which are never reported, so tuning cannot leak into the results. A grid of four table sizes and three flap probabilities ran for 1M steps, and the best two settings ran for 3M steps. Scores below are means over 3 tuning seeds (50 episodes, limit 100):

| States | $p_{\text{flap}} = 0.02$ | $p_{\text{flap}} = 0.05$ | $p_{\text{flap}} = 0.10$ |
|---|---|---|---|
| 720 ($d_x, d_y, v_y$) | 11.2 | **58.1** | 43.6 |
| 2160 (+ 3 bins of $y$) | 11.6 | 27.8 | 48.1 |
| 4320 (+ 6 bins of $y$) | 4.1 | 13.8 | 14.2 |
| 36000 (finer, + 10 bins of $y$) | 0.7 | 1.2 | 1.5 |

The largest table, our first design, barely learned: most of its states are visited too rarely. At 3M steps the 720-state table scored 55.5 against 40.0 for the runner-up, so we selected it. The raw tuning results are in [results/tuning](results/tuning). Tuning DQN's learning rate, target sync and buffer size did not help, so DQN keeps its initial values.

**Evaluation protocol and metrics**

- *Final evaluation* (tables): greedy policy, 100 episodes per seed, limit of 500 pipes, evaluation environment seeded with the training seed + 10000.
- *Periodic evaluation* (learning curves): greedy policy, 50 episodes every 250k steps, limit of 100 pipes. These scores are capped at 100 and cannot be compared with the tables.
- *Score* is the number of pipes passed. *Success rate* is the share of episodes that reach the limit of 500 pipes. *Average return* is the undiscounted sum of the environment rewards in one episode. *Episode length* is in environment steps.
- The unit of analysis is the training seed: we average the episodes of each seed, then report mean ± sample standard deviation over the 5 seeds.

## 6. Results

### 6.1 Final performance

Table 1. Final evaluation, mean ± standard deviation over 5 seeds.

| Agent | Score (pipes) | Success rate (%) | Average return | Episode length (steps) |
|---|---|---|---|---|
| Random (uniform) | 0.0 ± 0.0 | 0.0 ± 0.0 | −7.5 ± 0.1 | 50 ± 0 |
| Random (biased) | 0.0 ± 0.0 | 0.0 ± 0.0 | 3.4 ± 0.2 | 50 ± 0 |
| Heuristic | 31.4 ± 2.2 | 0.0 ± 0.0 | 150.3 ± 10.4 | 1231 ± 84 |
| Q-learning, 1M steps | 74.7 ± 39.3 | 1.4 ± 2.2 | 352 ± 183 † | 2859 ± 1481 |
| Q-learning, 3M steps | 84.7 ± 61.1 | 2.0 ± 4.5 | 399 ± 285 † | 3239 ± 2299 |
| DQN, 1M steps | 81.2 ± 42.1 | 2.0 ± 3.1 | 382 ± 197 † | 3104 ± 1590 |
| **DQN, 3M steps** | **253.5 ± 192.3** | **37.6 ± 43.8** | **1186 ± 897 †** | **9587 ± 7234** |

† Calculated from the other columns, not measured directly. An agent that never flies above the screen gets +1 for each pipe, −1 for the crash and +0.1 for every other step, so its average return is

```math
\bar{G} = 0.1\,\bar{L} + 0.9\,\bar{S} - 1.1\,(1 - c),
```

where $\bar{L}$ is the mean episode length, $\bar{S}$ the mean score and $c$ the success rate as a fraction. The formula equals the measured return for the heuristic and for the four DQN checkpoints from 50k steps on in [results/windows_rerun](results/windows_rerun). The standard deviations assume that length, score and success rate rise together across seeds, so they are approximate.

Table 2. Score of each seed at 3M steps, sorted and rounded.

| Method | Lowest | | | | Highest |
|---|---|---|---|---|---|
| Q-learning | 47 | 50 | 67 | 68 | 193 |
| DQN | 57 | 83 | 224 | 432 | 472 |

At 1M steps the two methods are about equal. By 3M steps DQN's mean has tripled while Q-learning's has hardly moved. Two DQN seeds cause most of that rise, and the two weakest DQN seeds score about as much as typical Q-learning seeds. The difference between the methods is smaller than the variation between DQN seeds, and it is not significant at the 5% level (Welch's t-test on the 3M scores, computed from the rounded values in Table 1: t = 1.87, p = 0.12).

### 6.2 Learning curves

![Learning curves of Q-learning and DQN with one standard deviation bands](docs/figures/learning_curves.png)

*Figure 2. Mean score in the periodic evaluation (50 episodes, limit 100), averaged over 5 seeds, with ±1 standard deviation shaded. The curves are not smoothed.*

DQN's mean is above Q-learning's at almost every point, but the two bands overlap at 10 of the 12 evaluations. Neither curve rises steadily. Most of the learning happens before the first evaluation at 250k steps, and after that the scores go up and down.

As a measure of convergence speed we took the first evaluation with a mean score of at least 50.

| Method | Seeds that reach a mean score of 50 | Steps to reach it |
|---|---|---|
| Q-learning | 4 of 5 | 1.81M ± 0.80M (mean ± standard deviation of the 4 seeds) |
| DQN | 5 of 5 | Median 0.25M: four seeds at 0.25M, the fifth later, so the mean is between 0.30M and 0.80M |

We count environment steps instead of episodes, because episodes get longer as the agent improves. Evaluations are 250k steps apart, so each value is an upper bound, and this is too coarse to put a number on how much faster DQN is. Reaching 50 once also does not mean that a seed stays there.

### 6.3 Ablations

![Score of each ablation configuration at 3M steps, one dot per seed](docs/figures/ablation.png)

*Figure 3. Score at 3M steps for the reference runs and 13 ablations. Each dot is one seed, the black bar is the mean, and the dotted line is the reference mean.*

Table 3. The ablations that stand out, mean ± standard deviation over 5 seeds. The p-values are from Welch's t-test against the reference and are not corrected. The two for the survival reward were computed from the rounded values in this table. Figure 3 shows all 13.

| Method | Change | Score | Reference | p |
|---|---|---|---|---|
| Q-learning | Finer table, 3600 states | 9.3 ± 4.0 | 84.7 ± 61.1 | 0.05 |
| Q-learning | No survival reward | 134.4 ± 119.4 | 84.7 ± 61.1 | 0.44 |
| DQN | Height $y$ as a 4th input | 14 to 38 (range) | 253.5 ± 192.3 | 0.06 |
| DQN | $p_{\text{flap}} = 0.50$ | 50.3 ± 42.8 | 253.5 ± 192.3 | 0.08 |
| DQN | No survival reward | 246.5 ± 176.8 | 253.5 ± 192.3 | 0.95 |

- **Table resolution.** The finer table scored lowest. The likely cause is that each state is visited too rarely, although we did not count visits. The coarser table (210 states) and the two tables with $y$ also had lower means than the reference, but the difference is not clear (p between 0.17 and 0.23).
- **Height input.** We expected DQN to profit from $y$, since a network has no sparsity problem. Instead all five seeds stayed below 40.
- **Reward.** Removing the survival reward did not stop either method from learning.
- **Exploration.** Uniform random actions ($p_{\text{flap}} = 0.50$) gave DQN its second-lowest mean, in line with section 4.

With 13 comparisons the Bonferroni threshold is about 0.004, and no ablation passes it. These are observations, not established effects.

## 7. Videos

All clips show the greedy policy and run for 16 to 18 seconds. The middle and final DQN clips show the same training run and the same evaluation episode (0), so the pipe sequence is identical and only the amount of training differs. The middle clip shows the end of that episode and the final clip shows its start. The files are in [docs/videos/readme](docs/videos/readme), and 30-second versions of the middle and final clips play on the [project page](https://emirhannkilic.github.io/flappy-bird-rl/#videos).

**Early: DQN, seed 2, 10k steps**. Evaluation episodes 0 to 7 in a row. The bird crashes at the first or second pipe every time. The mean over 100 episodes is 0.6 pipes. This clip comes from a separate run, see the note below.

<!-- DRAG & DROP VIDEO 1 HERE: docs/videos/readme/1_early_dqn_10k.mp4 -->



https://github.com/user-attachments/assets/33b7ca39-6c5a-4255-aa6b-08baec9b0944





**Middle: DQN, seed 2, 1M steps**. The last 18 seconds before the bird hits an upper pipe, after 86 pipes.

<!-- DRAG & DROP VIDEO 2 HERE: docs/videos/readme/2_middle_dqn_1M.mp4 -->



https://github.com/user-attachments/assets/fa080e3d-e7f3-4008-9ac3-8cf4b32e5a0c





**Final: DQN, seed 2, 3M steps**. The first 18 seconds of an episode that reaches the 500-pipe limit. This seed does so in 91 of 100 episodes.

<!-- DRAG & DROP VIDEO 3 HERE: docs/videos/readme/3_final_dqn_3M.mp4 -->




https://github.com/user-attachments/assets/3d67200a-5362-4a87-bece-59d1ad7ff713




**Final: Q-learning, seed 4, 3M steps**. The first 18 seconds of a selected success. This is the best Q-learning seed, and it reaches the limit in 10 of 100 episodes.

<!-- DRAG & DROP VIDEO 4 HERE: docs/videos/readme/4_final_qlearning_3M.mp4 -->


https://github.com/user-attachments/assets/297a2841-0ee9-4351-b3b5-215f1791e875






**Note on the early clip.** The main experiment saved no checkpoint before 500k steps, so we trained DQN seed 2 again with the same settings on another computer (Windows, CPU) to record it. That run is not part of the results above. Its checkpoints and log are in [results/windows_rerun](results/windows_rerun).

## 8. Discussion

**Why DQN may score higher.** The table treats all positions within a bin as equal, and a $d_y$ bin is about 23 px high, which is coarse next to a 100 px gap and a 24 px bird. The network can place its decision boundary anywhere. A finer table does not fix this, because it then needs far more visits per state. This explanation fits the ablations, but we did not test it directly.

**Why DQN is unstable.** One changed weight affects many states at once, so an update can damage behaviour that was already good. The score of one run moves a lot between checkpoints: seed 2 scores 460 at 500k steps, 66 at 1M, 181 at 2M and 472 at 3M.

**Failure cases.** At 3M steps every crash of both methods is a collision with a pipe within 10 px of its leading edge, never with the ground. The bird arrives at a gap slightly too high or too low. Whether it hits the upper or the lower pipe depends on the seed, not on the method. The middle-stage video shows such a crash.

**Limitations**

- Five seeds are too few for a spread this large, and the p-values are only a rough guide.
- Scores change between checkpoints. The 3M mean of DQN is the highest of its four checkpoints.
- The 500-pipe limit cuts off 37.6% of DQN's final episodes, so its true mean is higher than reported.
- A seed fixes the result only on the same platform. Repeating DQN seed 2 up to 1M steps on Windows instead of macOS gave 74.9 pipes at 500k and 99.3 at 1M, against 460 and 66 in the main experiment. Tiny numerical differences grow during training, so the means and spreads matter more than any single seed.
- We did not test different $\varepsilon$ decay speeds, and we used one environment and one set of features.

**Next steps.** We would add more seeds, keep the best checkpoint according to a separate validation seed, and try Double DQN to reduce the instability.

**Conclusion.** With three features and 3M steps, both methods learn to play far better than a random agent and better than a hand-written rule. DQN reaches the higher mean (253.5 against 84.7 pipes) and the best single agents, but its results depend so strongly on the seed that five seeds do not show it to be the better method. A compact state helped both: a finer table and an extra height input each came with lower scores.

## 9. How to run

### Installation

The versions in `requirements.txt` are pinned. The experiments ran on Python 3.14 (macOS), and the test suite also passes on Python 3.13 (Windows).

```bash
git clone https://github.com/emirhannkilic/flappy-bird-rl
cd flappy-bird-rl
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
```

Recording videos also needs `ffmpeg` on the path. No GPU is needed, since the networks are small and train on the CPU.

### Train

One run of the main experiment. Use `--agent qlearning` and a `qlearning` path for the other method, and seeds 0 to 4 for the full experiment. On Windows, write the command on one line without the backslashes.

```bash
python -m src.train --agent dqn --seed 0 --steps 3000000 \
  --eval-every 250000 --eval-episodes 50 \
  --checkpoint-steps 500000 1000000 2000000 3000000 \
  --checkpoint-dir results/main/dqn/checkpoints \
  --out results/main/dqn/dqn_seed0.json
```

All ten runs of the main experiment (macOS, Linux or Git Bash):

```bash
for agent in qlearning dqn; do
  for seed in 0 1 2 3 4; do
    python -m src.train --agent $agent --seed $seed --steps 3000000 \
      --eval-every 250000 --eval-episodes 50 \
      --checkpoint-steps 500000 1000000 2000000 3000000 \
      --checkpoint-dir results/main/$agent/checkpoints \
      --out results/main/$agent/${agent}_seed$seed.json
  done
done
```

As a reference, 1M DQN steps with periodic evaluation took about 5 minutes on a desktop CPU.

### Evaluate without training

These commands work on a fresh clone. The first one measures the three baselines of Table 1. The second evaluates the DQN checkpoints of the Windows rerun of seed 2, which are the only trained checkpoints in the repository. The checkpoints of the main experiment are not included.

```bash
python -m scripts.final_eval --root results/baselines --methods
python -m scripts.final_eval --root results/windows_rerun --methods dqn --seeds 2 --steps 10000 50000 100000 500000 1000000 --no-baselines
```

The expected output is saved in the `final_eval.json` of each folder.

### Evaluate and reproduce the figures

Everything is written to `results/`. The commands below need the trained runs of the main experiment, or of the ablations, in `results/main` and `results/ablation`.

| Command | Purpose |
|---|---|
| `python -m scripts.final_eval --root results/main` | Final evaluation of all checkpoints and baselines (Table 1) |
| `python -m scripts.report` | Learning curves and main table (Figure 2) |
| `python -m scripts.ablation --configs all` | Train and evaluate the 13 ablations, 5 seeds each; can be resumed |
| `python -m scripts.ablation_report` | Ablation table and figure (Figure 3) |
| `python -m scripts.play --method dqn --step 3000000 --seeds 2 --video success --episode 0` | Crash analysis and video |
| `python -m scripts.tune grid --tie-break idle` | Q-learning tuning grid (trains its own agents) |

The early-stage clip was recorded separately, because `scripts.play` only accepts the 500k, 1M, 2M and 3M checkpoints.

### Repository layout

```
src/        environment wrapper, features, discretiser, agents, training loop
scripts/    tuning, ablations, final evaluation, figures and videos
tests/      pytest suite
docs/       project page, figures and videos
report/     this report as LaTeX and PDF
results/    baseline evaluation, tuning results and the Windows rerun with its checkpoints
```

## Contributions

- **Emirhan Kılıç (2202372):** RL agent training, reward design, and evaluation.
- **Yakup Nail Ceylan (2365006):** Environment setup, hyperparameters, and experiment runs.
- **Gökhan Yavuz (2202647):** Background reading, testing, and report review.

## Use of AI Tools

| | |
|---|---|
| **AI tool(s) used** | Claude (Anthropic), Gemini (Google) |
| **Purpose of use** | Claude was used mostly for the experiments. It also drafted the text of this report and the README from the project's code and results and recorded the early-stage video. Gemini was used for prompt optimization and minor text editing. |
| **Review and responsibility** | We declare that we have reviewed the content generated by artificial intelligence, made the necessary revisions, and are responsible for the accuracy and academic integrity of the submitted work. |
| **Students' full names** | Emirhan Kılıç, Yakup Nail Ceylan, Gökhan Yavuz |
| **Date** | 22.12.2026 |

## References

1. C. J. C. H. Watkins and P. Dayan. Q-learning. *Machine Learning*, 8(3–4):279–292, 1992.
2. V. Mnih et al. Human-level control through deep reinforcement learning. *Nature*, 518:529–533, 2015.
3. R. S. Sutton and A. G. Barto. *Reinforcement Learning: An Introduction*. MIT Press, 2nd edition, 2018.
4. M. Kubovcik. `flappy-bird-gymnasium`, version 0.4.0. https://github.com/markub3327/flappy-bird-gymnasium
