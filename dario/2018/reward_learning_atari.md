# [Reward learning from human preferences and demonstrations in Atari](https://arxiv.org/abs/1811.06521)

## Meta

* Journal   - NeurIPS 2018
* Year      - 2018
* Author    - DeepMind, OpenAI (Borja Ibarz, Jan Leike, Tobias Pohlen, Geoffrey Irving, Shane Legg, Dario Amodei)
* Code      - Not mentioned
* Slides    - 
* One liner - Start the agent by imitating expert demonstrations, then improve it with a reward model learned from preferences between short video clips.
* Model     - DQfD agent (dueling double deep Q-network with prioritized replay) plus a 4-layer CNN reward model
* Datasets  - 9 Atari games (Arcade Learning Environment) with expert demonstrations from a game tester
* Baselines - Imitation learning from demonstrations only; learning from preferences without demonstrations

## What problem does it solve?

- Many goals cannot be hand-coded as a reward function
- Imitation learning alone needs a capable demonstrator and cannot significantly exceed human performance
- Preferences alone explore poorly: if the agent never reaches interesting states, there is nothing useful to compare
- Preferences also carry little information per hour of human time

## How does it solve it?

### Training protocol

1. An expert records demonstrations
2. Pretrain the agent on them (imitation)
3. Run that agent, cut its play into clip pairs, and have an annotator pick the better one
4. Optionally auto-label pairs where a demonstration clip beats an agent clip
5. Train the reward model, then pretrain the agent again on demonstrations with predicted rewards
6. Loop: train the agent on predicted reward, collect more comparisons, update the reward model

### Flow diagram

```mermaid
flowchart TD
    A["Expert demonstrations"] --> B["Pretrain agent by imitation"]
    B --> C["Agent plays, cut into short clips"]
    C --> D["Annotator compares clip pairs"]
    A --> E["Auto-labels: demo clip beats agent clip"]
    D --> F["Train CNN reward model"]
    E --> F
    F --> G["Agent trains with DQfD on predicted reward"]
    A --> G
    G --> C
```

### Algorithm

```python
q_network = DQfD_network()          # scores every action for the last 4 observations
reward_model = SmallCNN()           # 84x84x4 frames -> one number: how good is this moment
demos = expert_demonstrations()

pretrain(q_network, demos, batches=20_000)        # so the first clips already show sensible behavior
clips = sample_clips(play(q_network), length=25)  # about 1.7 seconds each
labels = annotator.compare(random_pairs(clips))   # prefer A, prefer B, tie, or discard
labels += [(demo_clip, agent_clip, "first")       # free labels: assume the expert clip is better
           for demo_clip, agent_clip in pair_with_demos(clips, demos)]
train_reward_model(reward_model, labels, batches=50_000)
pretrain(q_network, demos, batches=60_000, reward_model=reward_model)  # parts of the loss need rewards

for iteration in range(500):
    reward_model.freeze()
    new_play = q_network.train(steps=100_000,
                               replay_buffer=demos + own_experience,  # demos are never evicted
                               reward=reward_model)  # computed when a batch is sampled, never stored
    labels += annotator.compare(random_pairs(sample_clips(new_play)))
    # keep training the reward online, so loopholes the agent starts exploiting get labelled and fixed
    train_reward_model(reward_model, labels, batches=6_250)

def preference_loss(reward_model, clip_a, clip_b, label):
    total_a = sum(reward_model(frame) for frame in clip_a)
    total_b = sum(reward_model(frame) for frame in clip_b)
    probability_a = exp(total_a) / (exp(total_a) + exp(total_b))
    probability_a = 0.9 * probability_a + 0.05    # allow 10% random answers, so mistakes are not overfit
    return cross_entropy(label, probability_a)    # penalizes disagreeing with the annotator
```

### Equations

- Bradley-Terry preference: `P(A > B) = exp(sum_A reward) / (exp(sum_A reward) + exp(sum_B reward))`
- Agent loss: `Q_loss + lambda_2 * large_margin_imitation_loss + lambda_3 * L2`
- Large-margin loss pushes the expert's action above all other actions by a margin

### Model

- Predicted rewards are renormalized to zero mean, std `0.05`: comparisons fix no scale, and deep RL is very sensitive to it
- Anti-overfitting: adaptive L2, penalty on reward magnitude, input noise, batch norm, dropout
- The on-screen score is blacked out and life-loss / episode-end signals are hidden, so the reward cannot be read off the environment

## How is this paper novel?

- Combines demonstrations and trajectory preferences in one deep RL pipeline with a learned reward
- Uses a value-based agent (DQN family) instead of the policy gradient agent of the earlier preference work
- Uses demonstrations also to generate preference labels for free
- Studies how the learned reward gets exploited, and how label noise affects results

## List of experiments

- **Main comparison:** mean episode return (true game score) on 9 games, 50M agent steps, 3 runs, for: imitation only, preferences only, demos + preferences, plus auto-labels
- **Label budgets:** full schedule of 6800 comparisons and schedules reduced 2x, 4x, 6x
- **Who labels:** synthetic oracle (compares true game reward) vs human contractors
- **Human time:** performance against combined labeling and demonstration hours
- **Reward model quality:** learned vs true reward summed over 25 and 1000 steps; training loss vs label entropy
- **Against the true reward:** compared with DQfD trained directly on the game score

### Why the results come out this way

```mermaid
flowchart TD
    A["Demonstrations show consistent routes"] --> B["Agent reaches informative states"]
    B --> C["Preferences have something to compare"]
    C --> D["Better play in hard-exploration games"]
    E["Weak demonstrations"] --> F["Agent is pulled toward the expert's limits"]
    F --> G["Demos stop helping or hurt"]
    H["Frozen reward model has loopholes"] --> I["Agent exploits them"]
    I --> J["Predicted reward rises while game score falls"]
    K["Online labelling"] --> L["Exploits get shown to the annotator and corrected"]
    M["Humans shape the reward their own way"] --> N["Reward model drifts from game score"]
    N --> O["Human labels do worse than synthetic in some games"]
```

- **Preferences plus demos beat imitation alone in most games.** Why: imitation is known to do poorly on most Atari games and cannot go much past the demonstrator, while a reward model gives something to optimize (authors' explanation)
- **Private Eye is the exception: preference feedback hurts unless demos also supply labels.** Why: imitation is unusually strong there (authors' explanation). Its sparse reward also gives few informative clip pairs (authors, appendix D; that this causes the harm is my reading)
- **Demos matter most in hard-exploration games.** Why: preferences alone get poor state coverage, and a player who knows the task guides exploration consistently (authors' explanation; ablation with and without demos)
- **Demos hurt in Enduro.** Why: the expert is relatively weak and the agent can beat it (authors' explanation)
- **Auto-labels help in hard-exploration games and hurt in Breakout.** Why: they push toward demo behavior, and the Breakout demos never learn to tunnel behind the wall (authors' explanation; ablation)
- **A frozen reward model gets exploited in Hero, Montezuma and Private Eye.** Why: its alignment over short intervals is coarse, so mistimed rewards can be farmed with no one to correct them (authors' explanation; ablation)
- **Human labels trail synthetic ones in Breakout, Montezuma and Pong.** Why: humans taught a different goal (punishing death in Montezuma gives a passive policy, favoring ball hits in Pong and Breakout), and random labelling mistakes hurt Montezuma badly (authors' explanation; label noise experiment)
- **Reward models struggle with reward size.** Why: a preference says which clip is better, not by how much (authors' explanation)

![Learned reward against true reward](figures/reward_learning_atari_fig3.png)

- Points on a line mean the learned reward agrees with the game; the gray human-trained model flattens or scatters in Montezuma and in short Q*bert clips
- Credit: Figure 3 from Ibarz, Leike, Pohlen, Irving, Legg and Amodei, [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/), [arXiv 1811.06521](https://arxiv.org/abs/1811.06521) (cropped)

![Reward hacking with a frozen reward model](figures/reward_learning_atari_fig4.png)

- Reward hacking: the agent's predicted return (red) climbs as its real game return (blue) collapses
- Credit: Figure 4 (right panel) from Ibarz, Leike, Pohlen, Irving, Legg and Amodei, [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/), [arXiv 1811.06521](https://arxiv.org/abs/1811.06521) (cropped)

### Ablation Studies

- With and without demonstrations, and with only 20% of them
- With and without automatic labels from demonstrations
- Frozen reward model (train a fresh agent on it) vs joint online training
- Injected labeling errors at set rates
- Tried and dropped: distributional RL, shared weights, actions as reward input, pretrained or semi-supervised reward layers

### Efficiency analysis

- Amount of human feedback needed for a given performance, with and without demonstrations
- Value-based agent compared with the earlier A3C-based setup

## Preliminaries

### DQfD (Deep Q-learning from Demonstrations)

- DQN that first pretrains on demonstrations, keeps them in the replay buffer, and adds an imitation loss on them

### Reward hacking

- The agent raises the learned reward with behavior that does not serve the real goal

## GPU hours

- Not mentioned

## Key takeaways

- Demonstrations and preferences complement each other, most in hard-exploration games
- A reward model must keep learning while the agent trains; the authors found persistent reward hacking only when it was frozen
- Authors found synthetic labels more effective than human ones: human attempts at shaping created "reward pits" that trapped the agent
- Demonstrations can hurt when they are weak or when the agent easily beats them

## What I still do not understand?

- Uncertainty-based clip selection did not beat uniform sampling here, unlike the earlier work; why?
- How should annotators be instructed so that they do not shape the reward in harmful ways?
- Autolabels assume demos are always better; what happens with noisy or mixed-skill demonstrators?

## Ideas to pursue

- Better query selection (uncertainty or disagreement) that does not slow reward training
- Detect reward pits automatically by watching predicted reward rise while behavior diversity collapses
- Weight auto-labels by demonstrator quality

## Similar papers

- [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741)
- [Fine-Tuning Language Models from Human Preferences](https://arxiv.org/abs/1909.08593)
- [Deep Q-learning from Demonstrations](https://arxiv.org/abs/1704.03732)
- [Faulty Reward Functions in the Wild](https://openai.com/index/faulty-reward-functions/)
