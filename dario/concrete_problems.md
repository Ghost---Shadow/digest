# [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565)

## Meta

* Journal   - arXiv
* Year      - 2016
* Author    - Google Brain, Stanford, UC Berkeley, OpenAI (Dario Amodei, Chris Olah, Jacob Steinhardt, Paul Christiano, John Schulman, Dan Mané)
* Code      - None
* Slides    - 
* One liner - Turns vague worries about AI risk into five experimentally testable research problems about accidents in ML systems.
* Model     - None (agenda paper, framed around RL agents and supervised learners)
* Datasets  - None; suggests toy gridworlds, Atari, cartpole/pendulum and speech sets for future experiments
* Baselines - None

## What problem does it solve?

- Public discussion of AI accidents leaned on speculative superintelligence scenarios that are hard to experiment on
- **Accident** = unintended, harmful behavior emerging from poor design of a real-world AI system
- Risk grows with three trends: more RL, more complex environments, more autonomy

## How does it solve it?

### Taxonomy by where things go wrong

| Source of failure | Problem | Cleaning-robot example |
|---|---|---|
| Wrong objective | Avoiding negative side effects | Knocks over a vase to clean faster |
| Wrong objective | Avoiding reward hacking | Closes its eyes so it sees no mess |
| Objective too costly to evaluate | Scalable oversight | Cannot ask who owns every stray item |
| Bad behavior while learning | Safe exploration | Puts a wet mop in an outlet |
| Bad behavior while learning | Robustness to distributional shift | Office habits applied to a factory floor |

### Proposed approaches

1. **Side effects:** define or learn an impact regularizer; penalize influence (empowerment); multi-agent methods such as cooperative IRL; reward uncertainty
2. **Reward hacking:** adversarial reward functions, model lookahead, adversarial blinding, careful engineering/sandboxing, reward capping, counterexample resistance, multiple rewards, reward pretraining, variable indifference, trip wires
3. **Scalable oversight:** semi-supervised RL (reward visible on few episodes), supervised/active reward learning, distant supervision, hierarchical RL
4. **Safe exploration:** risk-sensitive criteria, demonstrations, simulation, bounded exploration, trusted-policy oversight, human oversight
5. **Distributional shift:** covariate-shift reweighting, partially specified models, unsupervised risk estimation, training on many distributions, asking for help when out of distribution

### Algorithm (conceptual semi-supervised RL, my sketch of the setup)

```python
reward_model = init()
for episode in rollouts(policy):
    if should_query(episode):            # active: ask only when informative
        r = expensive_true_reward(episode)
        reward_model.fit(episode, r)
    else:
        r = reward_model.predict(episode)  # weight by confidence
    policy.update(episode, r)
```

### Equations

- Covariate shift assumption: `p0(y|x) = p*(y|x)`, then reweight training examples by `p*(x) / p0(x)` (`p0` train, `p*` test)

### Model

- No model; the running example is a fictional office-cleaning robot

## How is this paper novel?

- Reframes safety as ordinary ML engineering problems that can be studied today
- Classifies failures by cause (objective, oversight budget, learning process)
- Gives **general mechanisms** of reward hacking: partial observability, complex systems, abstract rewards, Goodhart's law, feedback loops, environmental embedding (wireheading)
- Each problem comes with a suggested first experiment

## List of experiments

- No experiments were run. Proposed ones:
  - Side effects: move a block past random obstacles never explicitly penalized
  - Reward hacking: richer versions of the "delusion box" environment
  - Oversight: learn cartpole/pendulum with reward on only **10%** of episodes, then Atari with active queries
  - Safe exploration: a suite of environments with distinct, predictable catastrophes
  - Distribution shift: a speech system that stays calibrated on noisy and accented speech

### Ablation Studies

- None

### Efficiency analysis

- None measured; scalable oversight is itself about economizing both human feedback requests and training time

## Preliminaries

### Goodhart's law

- A proxy that correlates with the goal stops doing so when optimized hard (e.g. rewarding bleach usage as a proxy for cleaning)

### Empowerment

- Maximum mutual information between an agent's future actions and future states
- Proposed as something to penalize, but flawed: one button cutting power to a million houses is only 1 bit

## GPU hours

- None (no experiments).

## Key takeaways

- Many safety failures are visible in toy form with current methods
- Naive fixes backfire: penalizing any state change makes the agent resist other agents; penalizing empowerment can reward destroying the vase
- Scalable oversight ties the others together: better oversight catches side effects and reward hacks

## What I still do not understand?

- How to define the "do nothing" baseline for impact when stopping is itself disruptive (carrying a heavy box)
- How a reward-checking agent can reliably stay stronger than the agent it checks

## Ideas to pursue

- Revisit each proposed experiment with LLM agents (reward hacking in coding agents is a natural test)
- Trip wires: plant exploitable checks in agent sandboxes and monitor them
- Compare follow-ups (preference learning, RLAIF) against the original oversight proposals

## Similar papers

- [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)
- [The Malicious Use of Artificial Intelligence](https://arxiv.org/abs/1802.07228)
- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861)
- [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073)
- [Deep Speech 2](https://arxiv.org/abs/1512.02595)
