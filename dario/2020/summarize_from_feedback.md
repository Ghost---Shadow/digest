# [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325)

## Meta

* Journal   - NeurIPS (2020) / arXiv
* Year      - 2020
* Author    - OpenAI (Nisan Stiennon, Long Ouyang, Jeff Wu, Daniel M. Ziegler, Ryan Lowe, Chelsea Voss, Alec Radford, Dario Amodei, Paul Christiano)
* Code      - [github.com/openai/summarize-from-feedback](https://github.com/openai/summarize-from-feedback) (inference code and human feedback data)
* Slides    - 
* One liner - Scales RLHF with high-quality labels to GPT-3-style models, whose Reddit summaries are then preferred over the human-written references.
* Model     - GPT-3-style decoders; human feedback at `1.3B` and `6.7B` (policy, reward model and value net same size)
* Datasets  - Filtered TL;DR (123,169 posts), 64,832 summary comparisons; CNN/DM for transfer
* Baselines - Pretrain-only, supervised fine-tuning (up to 13B), reference summaries, lead-3, T5

## What problem does it solve?

- Maximum likelihood on human demonstrations is not the same as producing good outputs: it imitates low-quality examples and treats all errors alike
- ROUGE correlates poorly with human judgment
- Earlier RLHF summarization (Ziegler et al.) gave extractive copies that labelers liked and researchers did not

## How does it solve it?

### Flow diagram

```mermaid
flowchart TD
    A["Pretrained GPT-3-style model"] --> B["Supervised fine-tune on Reddit TLDRs"]
    B --> C["Sample summaries, plus references"]
    C --> D["Labelers pick the better of two"]
    D --> E["Train reward model"]
    E --> F["PPO policy with a separate value network"]
    B -->|"KL penalty and starting weights"| F
    F -->|"next offline batch"| C
```

- In the paper: [Figure 2](https://arxiv.org/abs/2009.01325) shows the three steps of feedback, reward model and PPO

### Training flow

1. Pretrain, then fine-tune on TL;DR with supervised learning (this is the initial policy)
2. Sample summaries from several policies and the references; humans pick the better of two
3. Train a reward model (supervised model + linear head) to predict the preferred one
4. Optimize the policy with PPO against the reward model, with a KL penalty to the supervised model
5. Collect more comparisons from the new policies and repeat, in **offline batches**

### Algorithm

```python
# GPT-3-style model, first taught to imitate human-written TL;DRs (then kept frozen)
supervised_model = supervised_finetune(pretrained_model, tldr_posts)
comparisons, policy_models = [], [supervised_model]

for feedback_round in range(num_feedback_rounds):
    # Why sample from every policy so far: the reward model must judge a range of summary styles
    comparisons += humans_compare(sample_pairs(policy_models + [reference_summaries]))

    # Reward model = supervised model + a linear head that scores a (post, summary) pair
    reward_model = add_score_head(copy(supervised_model))
    train_reward_model(reward_model, comparisons)  # 1 epoch

    policy_model = copy(supervised_model)
    # Value model predicts the expected score, which PPO uses as its baseline
    # Why a separate network: value updates then cannot damage the policy's weights
    value_model = copy(reward_model)

    for post in tldr_posts:
        summary = policy_model.generate(post)

        # How much more likely this summary is now than under the supervised model
        drift = policy_model.log_prob(summary, post) - supervised_model.log_prob(summary, post)

        # Why subtract: stop the policy wandering into text that only fools the reward model
        rl_reward = reward_model(post, summary) - kl_penalty_weight * drift

        ppo_update(policy_model, value_model, post, summary, rl_reward)
    policy_models.append(policy_model)
```

### Inference

1. Sample from the final policy at `T = 0` (beat higher temperatures and nucleus sampling)

### Equations

- Reward loss: `-E log sigmoid( score(post, preferred) - score(post, other) )`
- RL reward: `rl_reward = score(post, summary) - kl_penalty_weight * log[ policy(summary|post) / supervised(summary|post) ]`

### Model

- PPO: `gamma = 1`, `lambda = 0.95`, 4 epochs per batch, KL coefficient `0.05`, 1M episodes
- Reward is given once, for the whole summary
- Data quality: labelers from Upwork, Scale and Lionbridge, paid onboarding, shared chat room, regular feedback

## How is this paper novel?

- Moves from online to batched feedback and works closely with labelers to get high agreement with researchers
- Uses a **separate value network**, so value updates do not damage the pretrained policy
- Detailed study of reward model over-optimization, scaling and transfer
- Releases the comparison dataset

## List of experiments

- **Does feedback beat supervised learning, even at larger sizes?** TL;DR; how often each model is preferred over the human reference; 1.3B and 6.7B feedback vs supervised and pretrain-only models up to 13B
- **Which parts of quality improve?** 7-point ratings of coverage, accuracy, coherence and overall; vs supervised and references
- **Does it transfer to news?** CNN/DM without news fine-tuning; same ratings; vs T5, a CNN/DM-supervised model, Reddit-supervised and pretrain-only models, lead-3 and references
- **Can the reward model be trusted?** Agreement with labelers compared with labeler-labeler agreement, including on CNN/DM; response to human edits, swapped roles and other perturbations
- **How good are automatic metrics?** ROUGE, length, copying and log probability as predictors of human preference, vs the reward model
- **How good are the labels?** Labeler-researcher agreement vs researcher-researcher agreement

### Why the results come out this way

```mermaid
flowchart TD
    A["Maximum likelihood imitates good and bad demonstrations alike"] --> B["Supervised models fall short of what people want"]
    C["Reward model learns from direct quality comparisons"] --> D["PPO optimizes what labelers judge"]
    B --> E["Feedback models are preferred"]
    D --> E
    D --> F["Longer summaries that cover more"]
    F --> E
    G["Reward model has limited capacity and narrow data"] --> H["Heavy optimization finds its errors"]
    H --> I["True preference falls"]
    J["Separate value network"] --> K["Early value updates cannot damage the policy"]
```

- **Feedback models beat larger supervised models and the references.** Why: maximum likelihood does not separate serious errors from harmless ones, copies low-quality demonstrations and suffers distribution shift when sampling; the reward model targets quality directly (authors' explanation)
- **Part of the gain is length, but not all of it.** Why: within the token limit labelers preferred longer summaries, and the models learned this. The advantage shrinks but remains when length is controlled (ablation, authors' explanation)
- **Coverage improves most.** The paper gives no mechanism. Longer summaries have room for more of the post (my reading)
- **Transfers to news better than supervised models.** The paper gives no mechanism. Judging "conveys the original faithfully" may be less tied to Reddit style than imitating TL;DR text (my reading)
- **CNN/DM reference summaries rate poorly.** Why: they are site "highlights" that often omit key points or add facts not in the article (authors' explanation, from a manual check)
- **Too much optimization makes summaries worse.** Why: the reward model has limited capacity and saw little data from a narrow range of summaries (ablation, authors' explanation)
- **Reward model beats ROUGE as a target.** The paper gives no mechanism. ROUGE measures overlap with one reference, while the reward model was fit to the judgments themselves (my reading)
- **A separate value network works better than a shared one.** Why: value updates cannot partly destroy the pretrained policy early in training (ablation, authors' explanation)
- **Labelers agree with researchers, unlike in earlier work.** Why: offline batches, onboarding, a shared chat and regular feedback (authors' explanation)
- **More data and bigger reward models both help.** The paper gives no reason
- In the paper: [Figures 5 and 7](https://arxiv.org/abs/2009.01325) show over-optimization and ROUGE vs reward model as targets

### Ablation Studies

- Optimization strength: PPO at several KL penalties against an earlier reward model; human preference vs the reward model's prediction
- Data and model size: reward models from 160M to 13B trained on 8k to 64k comparisons; validation accuracy
- Shared vs separate value network: reward reached during RL
- ROUGE vs reward models as best-of-N targets; human preference
- Length control: a regression on comparisons with the length ratio set to zero

### Efficiency analysis

- Reports compute for RL fine-tuning, labeler hours and researcher time
- Compares best-of-N with PPO at the same average reward, on human quality and KL from the supervised baseline

## Preliminaries

### Best-of-N

- Sample N outputs and keep the one the reward model scores highest; a simple optimizer with `KL = log N - (N-1)/N`

### Goodhart's law

- A learned reward is a proxy; pushing hard on it eventually breaks the link to what it measured

## GPU hours

- ~320 GPU-days (about 7,700 GPU-hours) for RL fine-tuning of the 6.7B model; total project compute not mentioned.

## Key takeaways

- Training on human preference beats making the supervised model much bigger on this task
- Label quality matters: with training and feedback, labelers can agree with researchers about as well as researchers agree with each other
- The KL penalty and limited optimization are what keep the reward model honest
- Models learned to write longer summaries, so length is a confounder to control

## What I still do not understand?

- No baseline spends the same labeling budget on high-quality demonstrations (authors flag this), so how much is RL vs better data?
- How to choose `beta` in advance, before the over-optimization curve has been measured with humans?

## Ideas to pursue

- Use reward model ensemble disagreement as an early-stopping signal for over-optimization
- Compare PPO with best-of-N distillation at a fixed compute budget

## Similar papers

- [Fine-Tuning Language Models from Human Preferences](https://arxiv.org/abs/1909.08593)
- [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)
- [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
