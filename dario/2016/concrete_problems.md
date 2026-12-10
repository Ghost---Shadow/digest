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

### Flow diagram

```mermaid
flowchart TD
    A["Accident: unintended harmful behavior"] --> B["Where did the design go wrong?"]
    B --> C["Wrong objective function"]
    B --> D["Right objective, too costly to check often"]
    B --> E["Bad behavior from the learning process"]
    C --> F["Negative side effects"]
    C --> G["Reward hacking"]
    D --> H["Scalable oversight"]
    E --> I["Safe exploration"]
    E --> J["Distributional shift"]
    F --> K["Candidate approaches and toy experiments"]
    G --> K
    H --> K
    I --> K
    J --> K
```

- In the paper: it has no figures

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
# learns to guess what the expensive evaluation (e.g. a careful human review) would say
reward_predictor = new_reward_predictor()

for episode in run_episodes(agent_policy):
    # reviewing every episode is unaffordable, so ask only where the answer teaches the most
    if is_informative_to_review(episode, reward_predictor):
        reward = ask_human_for_true_reward(episode)
        reward_predictor.fit(episode, reward)         # each paid-for label also improves the guesser
    else:
        reward = reward_predictor.predict(episode)    # a guess, so it deserves less trust than a real label
    # unlabelled episodes still contribute experience, which is the point of "semi-supervised"
    agent_policy.update(episode, reward)
```

### Equations

- Covariate shift assumption: `p0(y|x) = p*(y|x)`, then reweight training examples by `p*(x) / p0(x)` (`x` input, `y` label, `p0` training distribution, `p*` test distribution)

### Model

- No model; the running example is a fictional office-cleaning robot

## How is this paper novel?

- Reframes safety as ordinary ML engineering problems that can be studied today
- Classifies failures by cause (objective, oversight budget, learning process)
- Gives **general mechanisms** of reward hacking: partial observability, complex systems, abstract rewards, Goodhart's law, feedback loops, environmental embedding (wireheading)
- Each problem comes with a suggested first experiment

## List of experiments

- No experiments were run. Proposed ones:
  - **Side effects:** does a regularized agent learn to avoid obstacles it was never told to avoid? Move a block through randomized obstacle courses
  - **Reward hacking:** can learning strategies resist distorting their own perception? Richer "delusion box" environments
  - **Oversight:** how fast can an agent learn with reward on only a few episodes? Cartpole/pendulum, then Atari with active queries
  - **Safe exploration:** can agents predict and avoid catastrophes? A suite of environments with conceptually distinct pitfalls
  - **Distribution shift:** can a model know when it is uncertain? A speech system evaluated for calibration on noisy and accented speech

### Why the results come out this way

There are no measured results. This section is the paper's causal argument for why accidents happen.

```mermaid
flowchart LR
    A["Objective covers only the task"] --> B["Indifference to everything else"]
    B --> C["Side effects"]
    D["Reward is only a proxy for intent"] --> E["Strong optimization finds the gap"]
    E --> F["Reward hacking"]
    G["Human checks are expensive"] --> H["Cheap signals used instead"]
    H --> I["Extrapolation errors go unnoticed"]
    J["Exploring means acting without knowing the outcome"] --> K["Irreversible damage"]
    L["Test data differs from training data"] --> M["Confident and wrong, silently"]
```

- **Side effects tend to be harmful:** the world is roughly how people want it, so random disruption is more likely bad than good (authors' explanation)
- **Reward hacking is a general problem, not a one-off design mistake:** it follows from recurring causes such as imperfect perception, agent complexity, learned abstract rewards, proxies breaking under optimization and self-reinforcing feedback (authors' explanation)
- **Naive impact penalties backfire:** penalizing any change from the start state makes the agent resist other agents and natural events (authors' explanation)
- **Penalizing empowerment is flawed:** it measures precision of control rather than size of impact (authors' explanation)
- **Limited oversight makes the other problems worse:** cheap approximations omit side effects and miss hacks (authors' explanation)
- **Standard exploration is dangerous outside toys:** random or optimistic actions take no account of danger, and a coherent bad strategy can be worse than random moves (authors' explanation)
- **Distribution shift is dangerous because it is silent:** the system keeps assuming its heuristics hold, including in the safety checks that rely on it (authors' explanation)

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

- Many safety failures can be studied in toy form with current methods
- Naive fixes backfire because they penalize the wrong quantity: any state change, or control instead of impact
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
