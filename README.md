# Strategic Reward Flipping in Competitive Multi-Agent Foraging

## Abstract

This project investigates strategic decision-making in a competitive multi-agent environment with partial observability. Two agents compete to collect gems in a gridworld where flip zones allow either agent to swap both agents' color assignments globally. The core challenge is that agents must decide when to flip without knowledge of the opponent's position or the global gem distribution. Two neural network architectures are compared: a feedforward MLP and a recurrent LSTM, both trained with Proximal Policy Optimization using self-play. Results show that both learned policies outperform hand-coded heuristic baselines. The LSTM agent achieves a 52.4% win rate against the MLP over 3000 matches (p = 0.011), providing evidence that memory offers a measurable advantage in this partially observable setting.

## Introduction

The Level-Based Foraging environment is a grid-based domain where agents collect items scattered across the map. It is typically cooperative, requiring agents to work together to pick up items. This project takes the basic foraging concept and adds a novel mechanic: flip zones that let agents change the rules of the game for everyone. Two agents compete to collect gems, with each agent assigned a color. When an agent activates a flip zone, both agents' color assignments swap simultaneously. The environment uses partial observability, where each agent sees only a small window around their position. The opponent's position and the global gem distribution are unknown. This is what makes the flip decision non-trivial. If agents could see the entire grid, a simple heuristic could calculate whether flipping helps or hurts. But with limited visibility, agents must reason under uncertainty.

The idea for this environment came from an interest in exploring a novel game mechanic. The flip concept was developed independently, motivated by the question of what happens when agents can change the rules for everyone but cannot see the full consequences of that change. A recurrent network can potentially remember where it saw gems earlier, track where the opponent was last visible, and build up a picture of the global state over time. A feedforward network cannot do this since it only sees the current observation. The comparison between LSTM and MLP tests whether this memory capability translates to better performance.

This project attempts to address two questions:

**Primary question**: How do agents learn to make decisions about flipping the global reward structure when they have incomplete information about the state of the game?

**Secondary question**: What emergent behaviours arise in a competitive foraging environment where the target resource can dynamically switch?

## Model

### Environment Definition

The environment is a 12x12 discrete gridworld. Two agents compete to collect gems, with Agent 0 starting at position (0, 0) and Agent 1 at (11, 11). There are two types of gems, blue and red, with approximately 65 gems total per episode. The gem distribution is asymmetric, with 50-90% of gems being red (sampled stochastically each episode). This asymmetry creates situations where flipping may be advantageous.

Three flip zones are placed at fixed locations on the grid. When an agent activates a flip zone, both agents' color assignments swap. Agent 0 switches from blue to red (or vice versa), and Agent 1 switches simultaneously. Flip zones have a cooldown of 12 timesteps after activation and can be used a maximum of 6 times each per episode.

Episodes terminate when all gems are collected or after 200 timesteps. The agent with more gems at the end wins.

### Observation Space

Each agent observes a 7x7 window centered on its position. The observation includes four spatial channels encoding the locations of blue gems, red gems, flip zones, and the opponent (if visible within the window). This spatial information is flattened and concatenated with 12 metadata values:

- Current color assignment (blue or red)
- Local gem counts (own color and opponent's color within the window)
- Whether the agent is standing on a flip zone
- Whether any flip zone is available
- Whether the opponent is visible
- Current timestep (normalized)
- Both agents' gem counts
- Score differential
- Last known opponent direction

The total observation size is 208 values (7x7x4 + 12).

### Action Space

Rather than using primitive movement actions, hierarchical actions were implemented to isolate the strategic flip decision from navigation:

| Action | Behavior |
|--------|----------|
| GO_GEM | A* pathfind to nearest correct-color gem, take one step |
| GO_FLIP | A* pathfind to nearest available flip zone, take one step |
| FLIP | Activate flip zone (if standing on one) |

This design choice was made after initial experiments with primitive actions (up, down, left, right, flip) failed to produce agents that could beat the baselines. Agents spent all their capacity learning to navigate rather than learning when to flip. The hierarchical actions abstract away navigation and let agents focus on the strategic decision.

### Reward Structure

The reward function is designed to create competitive pressure:

| Event | Reward |
|-------|--------|
| Collect a gem (own color) | +1.0 |
| Opponent collects a gem | -0.3 |
| Execute flip action | -0.15 |
| Invalid flip attempt | -0.1 |
| Win (end of episode) | +5.0 |
| Lose (end of episode) | -5.0 |

The opponent collection penalty (-0.3) forces the agents to care about what their opponent is doing rather than just collect their own gems. The flip cost (-0.15) prevents agents from flipping randomly without consideration.

### Baseline Agents

Four baseline agents were implemented to evaluate the learned policies:

**Random**: Selects uniformly from the three actions.

**NeverFlip**: Always selects GO_GEM. Never uses flip zones. This tests whether flipping provides any advantage at all.

**Aggressive**: If losing (fewer gems than opponent), seeks flip zones and flips. Otherwise, collects gems. This tests a naive "change the game when losing" strategy.

**Heuristic**: Compares local gem counts within the observation window. If there are more opponent-color gems nearby than own-color gems, it moves toward a flip zone and flips. Otherwise, it collects gems. This is the strongest baseline.

### Neural Network Architectures

**MLP Architecture**:
```
Observation (208) -> Dense(64, ReLU) -> Dense(64, ReLU) -> Policy Head (3) / Value Head (1)
```

The MLP makes decisions based solely on the current observation. It has no memory of previous timesteps.

**LSTM Architecture**:
```
Observation (208) -> Dense(64, ReLU) -> LSTM(64) -> Dense(64, ReLU) -> Policy Head (3) / Value Head (1)
```

The LSTM maintains hidden state across timesteps, allowing it to integrate information over time. This could include remembering where gems were located, tracking the opponent's last known position, or building an implicit model of the global state.

### Training Setup

Both architectures are trained using PPO with self-play and parameter sharing. The same policy controls both agents during training. Key hyperparameters:

- Total timesteps: 500,000
- Parallel environments: 8
- Learning rate: 3e-4
- Discount factor: 0.99
- Entropy coefficient: 0.05
- MLP: n_steps=256, batch_size=64
- LSTM: n_steps=128, batch_size=128

## Experiments

### Evaluation Protocol

All evaluations use 500 matches per matchup with position swapping for fairness. In each matchup, the two agents play 250 games with Agent A as agent_0, then 250 games with positions swapped. This controls for any advantage from starting position or initial color assignment.

### MLP Results Against Baselines

| Opponent | Wins | Losses | Ties | Win Rate |
|----------|------|--------|------|----------|
| Random | 499 | 0 | 1 | 99.8% |
| Aggressive | 414 | 75 | 11 | 82.8% |
| NeverFlip | 360 | 112 | 28 | 72.0% |
| Heuristic | 309 | 156 | 35 | 61.8% |

The MLP agent beats all baselines. It performs best against Random (99.8%) and worst against Heuristic (61.8%), which is expected since Heuristic is the strongest baseline. The relatively close match against NeverFlip (72.0%) suggests that the MLP's flip usage provides moderate but not overwhelming advantage.

### LSTM Results Against Baselines

| Opponent | Wins | Losses | Ties | Win Rate |
|----------|------|--------|------|----------|
| Random | 500 | 0 | 0 | 100% |
| Aggressive | 437 | 52 | 11 | 87.4% |
| NeverFlip | 389 | 84 | 27 | 77.8% |
| Heuristic | 354 | 110 | 36 | 70.8% |

The LSTM agent also beats all baselines, with higher win rates than the MLP across every opponent. The improvement is most notable against Heuristic (70.8% vs 61.8%) and Aggressive (87.4% vs 82.8%).

### LSTM vs MLP Comparison

| Opponent | MLP Win Rate | LSTM Win Rate | Difference |
|----------|--------------|---------------|------------|
| Random | 99.8% | 100% | +0.2% |
| Aggressive | 82.8% | 87.4% | +4.6% |
| NeverFlip | 72.0% | 77.8% | +5.8% |
| Heuristic | 61.8% | 70.8% | +9.0% |

The LSTM shows consistent improvement over the MLP, with the largest gains against the stronger baselines.

### Head-to-Head: LSTM vs MLP

To directly compare the two architectures, 3000 matches were run between the LSTM and MLP agents.

| Metric | LSTM | MLP |
|--------|------|-----|
| Wins | 1473 | 1339 |
| Win Rate (of decisive) | 52.4% | 47.6% |
| Ties | 188 | - |
| Avg Gems | 31.7 | 30.4 |

**Statistical Significance**:
- Decisive games (excluding ties): 2812
- Expected wins if equal skill: 1406 each
- LSTM wins: 1473 (67 above expected)
- z-score: 2.53
- p-value: 0.011

The LSTM's advantage is statistically significant at p < 0.05. While the effect size is modest (52.4% vs 47.6%), the decent sample size provides confidence that this difference is real.

### Interpretation

The results seem to support the hypothesis that memory provides an advantage in this environment. The LSTM can potentially:

1. Remember gem locations seen earlier in the episode
2. Track the opponent's last known position and direction
3. Build an implicit model of the global gem distribution from partial observations
4. Make better-informed flip decisions based on accumulated information

The advantage is largest against the Heuristic baseline, which makes locally-optimal flip decisions based only on the current observation window. The LSTM may be learning to reason about global state in ways the Heuristic cannot.

## Conclusion

### Summary

This project designed and implemented a competitive multi-agent foraging environment with a novel flip mechanic that allows agents to change the global reward structure. The key findings are:

1. Both MLP and LSTM agents learn to beat hand-coded heuristic baselines
2. The LSTM provides a statistically significant advantage over the MLP (52.4% win rate, p = 0.011)
3. Memory appears to help agents make better strategic decisions under partial observability

The flip mechanic seems to create genuine strategic complexity. Unlike standard foraging where agents simply collect resources, agents in this environment must decide when to change the rules of the game itself, without full knowledge of how that change will affect their opponent.

### Difficulties Encountered

**Primitive Actions Failed**: The initial implementation used primitive movement actions (up, down, left, right, flip). Agents could not learn effectively. They walked in circles and never figured out basic navigation, let alone strategic flipping. The solution was to implement hierarchical actions with A* pathfinding, allowing agents to focus on the strategic level.

**Self-Play Instability**: Training with self-play was unstable at times. Both agents would learn the same mistakes and overfit to each other. Adding competitive rewards (the -0.3 penalty when opponent collects) and evaluating against fixed baselines helped stabilize training and ensure agents learned generally useful policies.

**Logging Issues**: The training callback did not capture statistics correctly through the vectorized environment wrapper. This made it difficult to generate learning curves. So the project has to rely on evaluation results rather than training metrics.

### Limitations

The environment is somewhat contrived. The flip mechanic creates interesting strategic situations, but only under specific conditions:

- The asymmetric gem distribution (50-90% red) is necessary to make flipping worthwhile
- With 50/50 distribution, flipping would be pointless
- With full observability, the Heuristic would likely be optimal
- The specific reward values and cooldown timings required tuning

The insights from this project may not generalize broadly. The LSTM advantage could be specific to this particular environment configuration.

### Future Work

The environment appears to be an interesting testbed with room for further exploration. The flip mechanic creates a form of strategic complexity that differs from standard competitive foraging, and variations on the design could yield different strategic dynamics worth investigating.

I would have liked to explore further:

- **Population-based training**: Training against a diverse set of opponents rather than just self-play could produce more robust policies, perhaps with mixed strategies
- **Scaling to more agents**: With 3+ agents, flip decisions become more complex since a flip affects multiple opponents differently
- **Communication**: Allowing agents to send signals before or after flipping could enable coordination or deception
- **Game-theoretic environment design**: The current environment parameters (gem distribution, cooldowns, rewards) were tuned manually. A more interesting approach would analyze the game-theoretic properties of different configurations to understand what makes the flip decision strategically interesting or trivial

## Running

### Requirements

```bash
pip install -r requirements.txt
```

Dependencies: numpy, gymnasium, pettingzoo, stable-baselines3, sb3-contrib, supersuit, matplotlib

### Training

```bash
# Train LSTM agent
python train.py --timesteps 500000 --save_dir models_lstm --log_dir logs_lstm

# Train MLP agent
python train.py --timesteps 500000 --save_dir models_mlp --log_dir logs_mlp --no-lstm
```

### Evaluation

```bash
# Evaluate against baselines
python evaluate.py --matches 500 --lstm models_lstm/ppo_model --mlp models_mlp/ppo_model
```

### Visualization

```bash
# Create GIFs of gameplay
python visualize.py --agent ppo --model models_lstm/ppo_model --opponent heuristic --episodes 3
```
