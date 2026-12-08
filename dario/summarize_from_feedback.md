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
    train_reward_model(reward_model, comparisons)  # 1 epoch, so it does not overfit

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

- **TL;DR, preferred over reference:** 1.3B feedback **61%** vs 43% for a supervised model 10x larger; 6.7B feedback about 70% (read from Figure 1)
- After controlling for length, 6.7B is still preferred ~65% of the time
- **Perfect 7/7 overall score:** 6.7B feedback **45%**, supervised 20%, references 23%
- **CNN/DM transfer:** 6.7B feedback model is almost as good as a 6.7B model fine-tuned on CNN/DM, with summaries about half as long
- **Reward model on CNN/DM:** agrees with labelers 62.4% (1.3B) and 66.5% (6.7B); inter-labeler agreement 66.9%
- **Perturbations:** swapped participant roles detected 92.9% / 97.2% of the time

### Ablation Studies

- **Over-optimization:** quality first rises with optimization, then falls; the reward model becomes anti-correlated with humans
- **Data vs size:** doubling data adds ~1.1% reward model accuracy, doubling parameters ~1.8%
- **Shared vs separate value network:** separate is clearly better
- **Optimizing ROUGE (best-of-N):** peaks sooner and much lower than optimizing the reward model
- ROUGE agreement with labelers falls from ~57% (supervised samples) to ~50% (feedback samples)

### Efficiency analysis

- Fine-tuning the 6.7B model with RL took about **320 GPU-days**
- Training data took thousands of labeler hours, plus significant researcher time
- Best-of-N and PPO give similar quality at the same reward, but PPO moves further from the baseline in KL

## Preliminaries

### Best-of-N

- Sample N outputs and keep the one the reward model scores highest; a simple optimizer with `KL = log N - (N-1)/N`

### Goodhart's law

- A learned reward is a proxy; pushing hard on it eventually breaks the link to what it measured

## GPU hours

- ~320 GPU-days (about 7,700 GPU-hours) for RL fine-tuning of the 6.7B model; total project compute not mentioned.

## Key takeaways

- Training on human preference beats making the supervised model much bigger on this task
- Label quality matters: labeler-researcher agreement 77% vs researcher-researcher 73%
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
