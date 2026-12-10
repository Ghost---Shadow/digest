# [Variational Option Discovery Algorithms](https://arxiv.org/abs/1807.10299)

## Meta

* Journal   - arXiv preprint ("work in progress")
* Year      - 2018
* Author    - UC Berkeley, OpenAI (Joshua Achiam, Harrison Edwards, Dario Amodei, Pieter Abbeel)
* Code      - Not mentioned (videos at `varoptdisc.github.io`)
* Slides    - 
* One liner - Learn skills without a task reward by treating the policy as an encoder of random codes into trajectories and rewarding it when a decoder can recover the code.
* Model     - Recurrent policy (LSTM 64 then MLP 32) and, for VALOR, a bidirectional LSTM decoder; vanilla policy gradient
* Datasets  - No dataset; simulated Point, HalfCheetah, Swimmer, Ant, robot Hand, "Toddler" humanoid, Ant-Maze
* Baselines - VIC (decodes from the final state), DIAYN (decodes from every state)

## What problem does it solve?

- Can an agent discover a set of distinct, reusable skills (options) with no task reward?
- Earlier variational methods decode from single states, which favors "go to X" over dynamic behaviors like "move in a circle"
- Training becomes hard when the number of skills is large

## How does it solve it?

### The flow

1. Sample a random context (a skill ID) at the start of an episode and keep it fixed
2. The policy acts, conditioned on state and context
3. A decoder reads the trajectory and guesses which context produced it
4. Train the decoder by supervised learning (the true context is known)
5. Reward the policy for being decodable, plus an entropy bonus for exploration
6. Curriculum: add more contexts once the decoder is accurate enough

### Flow diagram

```mermaid
flowchart TD
    A["Sample a skill ID"] --> B["Policy acts, conditioned on state and skill"]
    B --> C["Trajectory"]
    C --> D["Decoder guesses the skill ID"]
    D --> E["Reward: log-probability of the right ID, plus entropy bonus"]
    E --> B
    D --> F["Decoder accurate enough"]
    F --> G["Add more skill IDs"]
    G --> A
```

VALOR decoder:

```mermaid
flowchart LR
    A["11 evenly spaced states"] --> B["Changes between them"]
    B --> C["Bidirectional LSTM"]
    C --> D["Average over time steps"]
    D --> E["Score for each skill ID"]
```

- In the paper: [Figure 1](https://arxiv.org/abs/1807.10299) draws this decoder (arXiv non-exclusive licence, so not copied)

### Algorithm

```python
skill_policy = RecurrentPolicy()      # (state, skill embedding) -> action distribution
skill_decoder = BidirectionalLSTM()   # trajectory -> probability of each skill ID
num_skills = small_number             # start easy: a few skills are easy to tell apart

for iteration in range(training_iterations):
    batch = []
    for _ in range(1000):                              # trajectories per policy gradient batch
        skill_id = random_integer(0, num_skills)       # has no meaning until training gives it one
        trajectory = rollout(environment, skill_policy, skill_id)
        batch.append((skill_id, trajectory))

    # decoder never sees actions, so the agent must signal the skill by changing the environment;
    # it sees only changes between 11 evenly spaced states: standing still in different poses looks identical
    def intrinsic_reward(skill_id, trajectory):
        # log-probability = how confidently the decoder names the right skill (0 is perfect, very negative is bad)
        return log(skill_decoder(state_deltas(trajectory, points=11))[skill_id])

    policy_gradient_update(skill_policy, batch, intrinsic_reward, entropy_bonus=1e-3)
    supervised_update(skill_decoder, batch)            # learn to recognize the current behaviors

    # 0.86 is an admittedly fairly arbitrary threshold on the probability of the correct skill
    if decoder_is_accurate(skill_decoder, batch, threshold=0.86):
        num_skills = min(int(1.5 * num_skills + 1), max_skills)
```

### Equations

- Objective: `max E_context [ E_trajectory [log P_decoder(context | trajectory)] + beta * policy_entropy ]`
- Curriculum: `K = min(int(1.5 * K + 1), K_max)`
- Same shape as a beta-VAE: context = data, trajectory = latent code, policy + environment = encoder, entropy = KL to a uniform random policy

### Model

- VIC and DIAYN use an MLP decoder of size (180, 180); they are special cases of the same template
- Each context gets a learned 32-d embedding instead of a one-hot vector

## How is this paper novel?

- Makes the link between variational option discovery and variational autoencoders explicit
- VALOR decodes from whole trajectories, not a sum of per-state predictions, so order of states can matter
- A simple curriculum on the number of contexts

## List of experiments

- **Training techniques:** decoder log-probability over training, with and without context embeddings, uniform vs curriculum, `K` from 8 to 64, 3 seeds
- **Behavior comparison:** VALOR vs VIC vs DIAYN, judged by final x position (Cheetah), final distance (Swimmer, Ant), rotations (Ant), and X-Y traces
- **Scaling the number of skills:** Point environment with `K_max = 1024`
- **Spotlight environments:** do Hand and Toddler yield natural behaviors?
- **Interpolation:** behavior from context embeddings between two learned ones
- **Downstream task:** frozen VALOR policy as the low level of a hierarchy in Ant-Maze, vs lower level trained from scratch, fixed random lower level, and no hierarchy

### Why the results come out this way

```mermaid
flowchart TD
    A["Many skills from the start"] --> B["Each skill is sampled rarely and is hard to tell apart"]
    B --> C["Slow or unstable training"]
    D["Curriculum starts with few skills"] --> E["Easy early signal, grows with the decoder"]
    E --> F["Faster and more stable"]
    G["Objective only asks to be distinguishable"] --> H["No preference for natural behavior"]
    H --> I["Humanoid learns unnatural, few skills"]
    J["Reward from every state (DIAYN)"] --> K["Denser signal"]
    K --> L["Learns faster"]
```

- **The curriculum learns a large skill set faster and more stably than uniform sampling.** Why: small `K` is easy to learn, while a large uniform `K` needs each skill sampled often enough for a low-noise gradient and stays hard even with big batches (authors' explanation; ablation)
- **Learned skill embeddings train better than one-hot vectors.** Why: the paper gives no reason
- **DIAYN learns more quickly.** Why: its reward is given at every step, so the signal is denser (authors' explanation)
- **DIAYN more often learns "go to a spot and stay there".** Why: decoding single states rewards sitting in a recognizable state (my reading, consistent with the paper's motivation for VALOR)
- **DIAYN skills move less than in the original DIAYN paper.** Why: entropy is maximized differently by policy gradient than by soft actor-critic (authors' belief, untested)
- **The Toddler humanoid yields few, unnatural behaviors.** Why: natural behaviors are a vanishingly small part of all possible ones and the information objective does not favor them (authors' explanation)
- **The curriculum makes seeds more consistent but does not clearly change diversity.** Why: the paper gives no reason
- **A frozen VALOR low level does about as well as training from scratch and far better than a random one.** Why: its skill space is at least as expressive as raw actions for this maze (authors' explanation, from one chosen run)
- In the paper: [Figures 2, 3 and 4](https://arxiv.org/abs/1807.10299) show the curriculum curves, behavior spread and the spotlight environments

### Ablation Studies

- Context embeddings on or off
- Curriculum vs uniform context distribution, for all three algorithms
- Random reward functions in place of a learned decoder (attempted; optimization was difficult)

### Efficiency analysis

- Number of iterations needed to master the skill set, with and without the curriculum

## Preliminaries

### Options

- Temporally extended behaviors (skills) that a higher level controller can pick instead of raw actions

### Variational autoencoder

- An encoder maps data to a latent code and a decoder reconstructs it; here the "code" is physical behavior

## GPU hours

- Not mentioned

## Key takeaways

- "Be distinguishable" is a usable training signal for skills when there is no reward
- The three methods behave similarly on the measured metrics; the curriculum mainly helps speed and stability
- Purely information-theoretic objectives have no notion of natural behavior, which the authors see failing on the humanoid
- Many decodable skills may just be finer slicing of the same behaviors
- No clear evidence that these options beat learning the downstream task from scratch

## What I still do not understand?

- How to measure skill quality when there is no reward; the authors call their own metrics subjective and limited
- How strongly results depend on decoder capacity, which they suspect overfits to tiny trajectory differences
- Does the choice of RL algorithm (not the decoder) explain the gap to the original DIAYN results?

## Ideas to pursue

- Add a human-preference reward to push skill discovery toward behaviors people find meaningful
- Decode from a learned representation instead of raw state deltas
- Test option reuse on tasks with sparse rewards, where learning from scratch should struggle more

## Similar papers

- [Variational Intrinsic Control](https://arxiv.org/abs/1611.07507)
- [Diversity is All You Need](https://arxiv.org/abs/1802.06070)
- [Benchmarking Safe Exploration in Deep Reinforcement Learning](https://cdn.openai.com/safexp-short.pdf)
- [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741)
