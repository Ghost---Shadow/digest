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

### Training flow (three asynchronous processes)

1. The policy acts in the environment and is updated by RL to maximize the **predicted** reward `r_hat(o, a)`
2. Pairs of short trajectory segments are sampled from those rollouts and shown to a human as video clips
3. The human picks the better clip, says they are equal, or says they cannot compare (then the pair is dropped)
4. The reward predictor is fit by supervised learning on all comparisons so far
5. Query selection: sample 10x more pairs than needed and ask about those where the **ensemble disagrees most**
6. Label rate is annealed: many labels early, fewer as training goes on

### Algorithm

```python
policy, ensemble, D = init_policy(), [RewardNet() for _ in range(3)], []

while training:
    trajs = policy.rollout(env)
    policy.rl_update(trajs, reward=normalize(mean_of(ensemble)))

    pairs = sample_segment_pairs(trajs, n=10 * budget_now)
    for s1, s2 in top_variance(pairs, ensemble, budget_now):
        mu = human_compare(s1, s2)  # [1,0], [0,1], [.5,.5] or None
        if mu is not None:
            D.append((s1, s2, mu))

    for net in ensemble:
        net.fit(bootstrap(D), loss=cross_entropy)
```

### Equations

- Preference probability (Bradley-Terry): `P[s1 > s2] = exp(sum r_hat(s1)) / (exp(sum r_hat(s1)) + exp(sum r_hat(s2)))`
- Loss: `-sum_D [ mu(1) log P[s1 > s2] + mu(2) log P[s2 > s1] ]`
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

- **MuJoCo, 700 human labels:** nearly matches RL on the true reward across the 8 tasks; **1400 synthetic labels** does slightly better than the true reward
- **Ant:** human feedback clearly beats the synthetic oracle (asking for "standing upright" shaped the reward well)
- **Atari, 5,500 human labels:** harder; substantial learning on most games, matches or exceeds RL on some. Qbert fails to beat level 1 with human labels
- **Enduro:** human labelers beat A3C because they reward any progress toward passing cars

| Novel behavior | Feedback |
|---|---|
| Hopper backflips | **900 queries**, under an hour |
| Half-Cheetah running on one leg | **800 queries**, under an hour |
| Enduro: stay alongside other cars | ~**1,300 queries**, 4M frames |

### Ablation Studies

- **No online queries:** much worse; on Pong the agent learns to avoid losing but not to score, giving endless volleys
- **Random queries instead of disagreement:** disagreement sampling is crude and hurts on some tasks
- **No segments (length 1, MuJoCo only):** needs significantly more comparisons
- **Regress on true segment reward vs comparisons:** comparisons are much better on continuous control; mixed on Atari
- Also tested: no ensemble, no L2 regularization

### Efficiency analysis

- Feedback on **less than 1%** of environment interactions, roughly 3 orders of magnitude less human interaction
- 3-5 seconds per query; 30 minutes to 5 hours of human time per task
- For Atari, 5k labels (~$36 of labor) already costs about as much as compute (~$25), so further label savings have diminishing returns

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
