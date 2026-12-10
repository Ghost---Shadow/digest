# [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)

## Meta

* Journal   - NeurIPS (2017) / arXiv
* Year      - 2017
* Author    - OpenAI, DeepMind (Paul Christiano, Jan Leike, Tom B. Brown, Miljan Martic, Shane Legg, Dario Amodei)
* Code      - Not mentioned
* Slides    - 
* One liner - Learns a reward model from human comparisons of 1-2 second video clips and runs deep RL against it, so agents learn tasks with no programmed reward.
* Model     - Policy and reward predictor are separate deep nets; `A2C` for Atari, `TRPO` for MuJoCo
* Datasets  - 8 MuJoCo robotics tasks and 7 Atari games (OpenAI Gym), no static dataset
* Baselines - RL on the true reward; the same method with a synthetic oracle labeler

## What problem does it solve?

- Many goals are hard to write down as a reward function, and hand-made proxies get gamed
- Imitation and inverse RL need demonstrations, which humans cannot give for some bodies (e.g. non-human robot morphology)
- Using human ratings directly as reward is far too expensive for deep RL, which needs hundreds or thousands of hours of experience

## How does it solve it?

### Flow diagram

```mermaid
flowchart TD
    A["Policy acts in the environment"] --> B["Sample many pairs of short segments"]
    B --> C["Keep pairs where the reward ensemble disagrees most"]
    C --> D["Human compares two video clips"]
    D --> E["Database of comparisons"]
    E --> F["Fit ensemble of reward predictors"]
    F --> G["Normalized predicted reward"]
    G --> H["RL update (A2C or TRPO)"]
    H --> A
    F --> C
```

- In the paper: [Figure 1](https://arxiv.org/abs/1706.03741) shows the loop between policy, reward predictor and human

### Training flow (three asynchronous processes)

1. The policy acts in the environment and is updated by RL to maximize the **predicted** reward `r_hat(o, a)`
2. Pairs of short trajectory segments are sampled from those rollouts and shown to a human as video clips
3. The human picks the better clip, says they are equal, or says they cannot compare (then the pair is dropped)
4. The reward predictor is fit by supervised learning on all comparisons so far
5. Query selection: sample 10x more pairs than needed and ask about those where the **ensemble disagrees most**
6. Label rate is annealed: many labels early, fewer as training goes on

### Algorithm

```python
policy = init_policy()
# Why 3 reward models: where they disagree, a human label is most useful
reward_models = [RewardNet() for _ in range(3)]
comparisons = []

while training:
    trajectories = policy.rollout(env)
    # The policy never sees the true reward, only the learned one
    # Why normalize: comparisons fix which clip is better, not the scale of the score
    policy.rl_update(trajectories, reward=average(normalize(m) for m in reward_models))

    candidate_pairs = sample_clip_pairs(trajectories, count=10 * labels_wanted_now)
    # Why not ask about all pairs: human time is the expensive part
    for clip_a, clip_b in most_disputed(candidate_pairs, reward_models, labels_wanted_now):
        preference = ask_human(clip_a, clip_b)  # [1,0], [0,1], [.5,.5] or None (cannot tell)
        if preference is not None:
            comparisons.append((clip_a, clip_b, preference))

    for reward_model in reward_models:
        # Why resample with replacement: each model sees different data, so they can disagree
        reward_model.fit(resample(comparisons), loss=cross_entropy)
```

### Equations

- Preference probability (Bradley-Terry): `P[a beats b] = exp(sum score(clip_a)) / (exp(sum score(clip_a)) + exp(sum score(clip_b)))`
- Loss: `-sum_comparisons [ preference_a * log P[a beats b] + preference_b * log P[b beats a] ]`
- A 10% chance of a uniformly random human answer is assumed, so errors never become impossible

### Model

- MuJoCo reward net: two layers of 64 units, leaky ReLU
- Atari reward net: 4 conv layers (16 filters each) + 64-unit FC, input `84x84x4`, batch norm and dropout
- `1/e` of the data is held out per predictor; L2 strength is adjusted to keep validation loss at 1.1-1.5x training loss

## How is this paper novel?

- Scales preference-based reward learning to deep RL: dozens of degrees of freedom and raw pixels, no hand-coded features
- Compares short clips instead of whole trajectories, which makes each query cheap
- Learns the reward **online**, interleaved with policy training
- Teaches behaviors with no obvious reward function

## List of experiments

- **Can feedback replace the reward on robotics?** 8 MuJoCo tasks with the reward hidden; metric is the true task reward; 700 human queries vs 350/700/1400 synthetic oracle queries vs RL on the true reward
- **Does it work from pixels?** 7 Atari games; metric is the true game score; 5,500 human queries vs synthetic queries vs RL on the true reward
- **Can it teach behaviors that have no reward function?** Hopper backflips, Half-Cheetah on one leg, Enduro keeping alongside cars; labels from the authors; judged by watching the agent

### Why the results come out this way

```mermaid
flowchart TD
    A["Reward learned separately by supervised learning"] --> B["RL reuses it over many cheap environment steps"]
    B --> C["Little human time needed"]
    D["Learned reward credits behaviour that leads to success"] --> E["Better shaped than the true reward"]
    E --> F["Can match or beat RL on the true reward"]
    G["Reward fit only on early behaviour"] --> H["Policy moves to states the model never saw"]
    H --> I["Model captures only part of the goal"]
    I --> J["Policy exploits the gap"]
    K["Human errors and uneven labeling"] --> L["Human labels often trail the synthetic oracle"]
```

- **Needs far less human effort than direct human reward.** Why: the reward is fit by supervised learning, then reused on cheap environment interaction (authors' explanation)
- **Learned reward can do better than the true reward.** Why: perhaps it is better shaped, giving credit to behaviors that typically lead to high reward (authors' explanation)
- **Humans do better than the synthetic oracle on Ant.** Why: asking for "standing upright" turned out to be useful shaping (authors' explanation)
- **Humans do better than A3C on Enduro.** Why: random exploration rarely passes cars, while humans reward any progress toward passing (authors' explanation)
- **Human labels are often a bit worse than synthetic ones.** Why: possibly labeling errors, disagreement between contractors, and uneven labeling pace that bunches labels in parts of the state space (authors' explanation)
- **Fails on Qbert with human labels.** Why: short clips may be confusing to judge (authors' explanation)
- **Offline reward training works badly** (on Pong the agent avoids losing but does not score). Why: the states visited keep changing, so the predictor learns only part of the reward (ablation, authors' explanation)
- **Comparisons beat regressing on true segment reward in continuous control.** Why: reward scales vary a lot, which makes regression hard. In Atari rewards are clipped and neither wins consistently (ablation, authors' explanation)
- **Clips beat single frames.** Why: a clip gives context, and very short ones take a while to understand (ablation, authors' explanation)
- **Disagreement-based querying hurts on some tasks.** Why: ensemble variance is only a crude stand-in for the value of a query (ablation, authors' explanation)
- **Atari is harder than robotics; ensemble and regularization ablations.** The paper gives no clear reason
- In the paper: [Figures 5 and 6](https://arxiv.org/abs/1706.03741) show the ablation curves

### Ablation Studies

- Question: which components matter? Synthetic labels, metric is true reward, averaged over seeds, compared with the full method
- Random queries instead of disagreement-based ones
- One predictor instead of an ensemble (queries then random)
- Queries gathered only at the start (no online feedback)
- Dropout only, no L2 regularization
- Length-1 segments instead of clips (MuJoCo only)
- Regression on the true segment reward instead of comparisons

### Efficiency analysis

- Measures what share of environment interactions needs feedback, time per query and human time per task
- Compares, for Atari, the cost of non-expert labeling with the cost of compute

## Preliminaries

### Bradley-Terry / Elo

- Each item has a latent score; the score difference sets the probability of winning a pairwise comparison

### Reward hacking from a stale reward model

- A reward model is only reliable on the states it was trained on; the policy moves elsewhere and exploits the gaps

## GPU hours

- Atari: one Nvidia K80 + 16 CPUs for about a day per run (~$25). MuJoCo and total hours not mentioned.

## Key takeaways

- Separating "learn what is wanted" (supervised) from "achieve it" (RL) makes human feedback affordable
- Comparisons are easier to give consistently than absolute scores
- Feedback has to continue during training, a fixed offline label set gets exploited
- This is the base recipe that later language-model RLHF reuses

## What I still do not understand?

- How much of the gain over the true reward is better shaping, and how much is noise (human-feedback curves are single runs)?
- How does this behave when a 1-2 second clip cannot show whether the behavior is good (long-horizon tasks)?

## Ideas to pursue

- Replace ensemble-variance sampling with an expected value of information criterion (the paper leaves this as future work)
- Use a vision-language model as the clip comparer and measure where it diverges from human labels

## Similar papers

- [Fine-Tuning Language Models from Human Preferences](https://arxiv.org/abs/1909.08593)
- [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325)
- [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)
- [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565)
- [Reward learning from human preferences and demonstrations in Atari](https://arxiv.org/abs/1811.06521)
