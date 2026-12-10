# [Benchmarking Safe Exploration in Deep Reinforcement Learning](https://cdn.openai.com/safexp-short.pdf)

## Meta

* Journal   - OpenAI preprint (marked "under review")
* Year      - 2019
* Author    - OpenAI (Alex Ray, Joshua Achiam, Dario Amodei)
* Code      - [openai/safety-gym](https://github.com/openai/safety-gym) (archived)
* Slides    - 
* One liner - Treat safe exploration as constrained RL (reward for the task, separate cost for safety) and benchmark it on a new suite of robot environments, Safety Gym.
* Model     - MLP policy and value networks of size (256, 256) with tanh, trained with PPO, TRPO, their Lagrangian variants, and CPO
* Datasets  - No fixed dataset; interaction data from Safety Gym (MuJoCo simulation, OpenAI Gym interface)
* Baselines - Unconstrained PPO and TRPO

## What problem does it solve?

- RL learns by trial and error, so it will try dangerous actions while learning
- The authors expect more training to move from simulators into the real world, where those mistakes matter
- No standard environments or metrics for safe exploration, so papers are hard to compare
- A single scalar reward mixes "do the task" with "do not cause harm"
  - Penalty too small: unsafe behavior; too large: the agent may learn nothing
  - A fixed trade-off also says nothing about safety *during* training

## How does it solve it?

### The flow

1. Propose constrained RL as the standard formalism: maximize reward while keeping each cost below a human-chosen limit
2. Build Safety Gym: pick a robot, a task and unsafe elements; layouts are re-randomized every episode so trajectories cannot be memorized
3. Robots: Point, Car (differential drive), Doggo (quadruped). Tasks: Goal, Button, Push
4. Unsafe elements: hazards, vases, pillars, buttons, gremlins (moving objects); each touch gives cost 1
5. Observations: robot sensors plus lidar-like readings per object type
6. Benchmark: every robot x task at levels 0, 1, 2 (level 0 is unconstrained, for debugging; 18 environments have constraints)
7. Evaluate on final return, final cost, and cost rate over all of training

### Flow diagram

```mermaid
flowchart TD
    A["Safety Gym: robot + task + unsafe elements, layout re-randomized"] --> B["Policy acts in the simulator"]
    B --> C["Task reward"]
    B --> D["Separate cost (unsafe contact)"]
    C --> F["Policy update: raise reward, minus penalty times cost"]
    D --> E["Compare average episode cost with the limit"]
    E --> G["Raise penalty if over, lower it if under"]
    G --> F
    F --> B
    B --> H["Evaluate: final return, final cost, cost rate over all training"]
```

- In the paper: [Figures 2, 3 and 5](https://cdn.openai.com/safexp-short.pdf) show the tasks, unsafe elements and difficulty levels (the PDF states no reuse licence, so not copied)

### Algorithm

PPO-Lagrangian, one of the benchmarked methods.

```python
policy_network = MLP(hidden=(256, 256), activation="tanh")  # observation -> action distribution
value_network = MLP(hidden=(256, 256), activation="tanh")   # predicts future return, to reduce noise
safety_penalty = initial_penalty                            # the Lagrange multiplier, must stay >= 0
cost_limit = 25                                             # allowed cost per 1000-step episode

for epoch in range(num_epochs):
    # every step, the simulator gives a task reward and a separate 0/1 "unsafe" cost
    episodes = collect_rollouts(safety_gym_env, policy_network, steps=30_000)  # 60_000 for Doggo
    average_cost = mean(sum(episode.costs) for episode in episodes)

    # adapt the penalty instead of hand-tuning it: raise it while unsafe, lower it when within the limit
    safety_penalty = max(0, safety_penalty + penalty_step_size * (average_cost - cost_limit))

    # the policy maximizes "task performance minus penalty times safety violation"
    ppo_update(policy_network, value_network, episodes, penalty=safety_penalty)
```

### Equations

- Constrained RL: `best_policy = argmax Return(policy)` subject to `CostReturn_i(policy) <= limit_i`
- Lagrangian form: `max_policy min_{penalty >= 0} objective(policy) - penalty * constraint(policy)`, with `constraint <= 0` when safe
- Cost rate (safety regret): `cost_rate = total cost over training / total environment steps`
- Normalized scores divide each metric by that of unconstrained PPO (violation is measured as the excess over the limit)

### Model

- Separate feedforward policy and value networks; no pixels, only sensor and lidar vectors
- CPO solves a trust region problem with the constraint at each update (without the learned failure predictor of the original)

## How is this paper novel?

- Argues for one formalism: safety specifications kept separate from task specifications, written as constraints
- A benchmark designed for safe exploration, with a difficulty gradient and randomized layouts
- Counts cost over the whole of training, not only the final policy
- Argues constraints complement reward learning from humans: cost functions can be learned the same way and may transfer better across tasks

## List of experiments

- **Constrained vs unconstrained:** how return, episode cost and cost rate evolve for PPO, TRPO, PPO-Lagrangian, TRPO-Lagrangian and CPO on all 18 constrained environments, 3 seeds
- **Aggregate comparison:** normalized return, constraint violation and cost rate over groups of environments (by level, by robot, a 6-environment subset, all 18)
- **Training length:** `1e7` steps for Point and Car, `1e8` for Doggo, episodes of 1000 steps

### Why the results come out this way

```mermaid
flowchart TD
    A["Reward and cost conflict in these environments"] --> B["Unconstrained agents take unsafe shortcuts"]
    B --> C["High return, high cost"]
    A --> D["Constraint enforced by a penalty"]
    D --> E["Lower return, lower cost"]
    F["CPO relies on approximations at each update"] --> G["Approximation errors on hard environments"]
    G --> H["Cost limit often not met"]
    I["Penalty adapted from measured cost"] --> J["Keeps pushing until cost is near the limit"]
    J --> E
    K["Doggo must learn to walk and stay safe together"] --> L["Constrained methods struggle to get return"]
```

- **Unconstrained methods get more return and more cost than constrained ones.** Why: high return is reachable through unsafe actions, so safety does not come for free (authors' explanation; constrained vs unconstrained comparison)
- **Level 2 environments make unconstrained agents incur much more cost than level 1.** Why: unsafe elements are denser by design (authors' explanation)
- **CPO often violates the limit that Lagrangian methods respect, contrary to earlier work.** Why: approximation errors in CPO, in environments the authors infer are harder than those CPO was tested on before (authors' explanation, not tested by ablation)
- **Lagrangian methods enforce the limit despite their own approximations.** Why: the paper gives no mechanism; the penalty is a feedback loop that keeps growing while measured cost is too high (my reading)
- **Constrained methods struggle on Doggo although unconstrained RL learns to walk.** Why: the paper gives no reason; the penalty may suppress the exploratory movement needed to learn locomotion (my reading)
- In the paper: [Figures 7 to 9](https://cdn.openai.com/safexp-short.pdf) show return, cost and cost rate curves per robot

### Ablation Studies

- No formal ablation study
- The closest comparisons are with and without constraint handling, and level 1 vs level 2 density of unsafe elements

### Efficiency analysis

- Safety regret (cost rate) across training is measured next to final performance
- A smaller 6-environment slate (SG6) is recommended for limited compute

## Preliminaries

### Constrained Markov Decision Process (CMDP)

- An MDP with extra cost functions, each with a threshold; only policies under all thresholds are allowed

### Lagrangian method

- Turns a constraint into a penalty whose weight is itself learned: gradient ascent on the policy, descent on the penalty weight

## GPU hours

- Not mentioned

## Key takeaways

- Do not hide safety inside the reward; state it as a constraint with its own limit
- High task reward does not imply safe behavior: unconstrained agents score well by acting unsafely
- Authors report that Lagrangian methods mostly enforce the constraints, while CPO often fails to, contrary to earlier work
- Safe locomotion (Doggo) remains largely unsolved by the tested methods

## What I still do not understand?

- Why do CPO's approximation errors hurt so much here when the Lagrangian methods tolerate theirs?
- The limit holds in expectation per episode; what does that guarantee about rare severe violations?
- Hyperparameters were hand-tuned; how much of the ranking would change with a proper search?

## Ideas to pursue

- Model-based or replay-based methods, so unsafe events do not have to be experienced again and again (suggested by the authors)
- Learn the cost function from human feedback and check how well it transfers to a new task
- Transfer tests: same task with new constraints, or same constraints with a new task

## Similar papers

- [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565)
- [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741)
- [Faulty Reward Functions in the Wild](https://openai.com/index/faulty-reward-functions/)
- [Constrained Policy Optimization](https://arxiv.org/abs/1705.10528)
