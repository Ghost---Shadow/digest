# [Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback](https://arxiv.org/abs/2204.05862)

## Meta

* Journal   - arXiv
* Year      - 2022
* Author    - Anthropic (Yuntao Bai, Andy Jones, Kamal Ndousse, Amanda Askell, ..., Dario Amodei, ..., Ben Mann, Jared Kaplan)
* Code      - [github.com/anthropics/hh-rlhf](https://github.com/anthropics/hh-rlhf) (data)
* Slides    - 
* One liner - RLHF on open-ended chat for helpfulness and harmlessness, with weekly "online" data refresh, improves large models on most NLP evals.
* Model     - Anthropic LMs, 13M to `52B`; policies start from context-distilled models
* Datasets  - Crowdworker comparisons (helpfulness and red-teaming); TL;DR summarization feedback; HHH eval, TruthfulQA, MMLU, HumanEval and others
* Baselines - Plain LMs, context-distilled (HHH-prompted) models, static RLHF, professional human writers

## What problem does it solve?

- How to train a dialogue assistant that is both helpful and harmless using only human preferences
- Whether alignment training costs capability (the "alignment tax")
- Preference models get unreliable at high scores, where there is little data

## How does it solve it?

### Flow diagram

```mermaid
flowchart TD
    A["Pretrained LM"] --> B["Preference model pretraining"]
    B --> C["Fine-tune preference model on human comparisons"]
    A --> D["HHH context distillation (initial policy)"]
    D --> E["PPO: preference score minus small KL penalty"]
    C --> E
    E --> F["RLHF policy"]
    D --> G["Crowdworkers chat and compare two replies"]
    F --> G
    G -->|"about weekly in the online phase"| C
```

![Training workflow](figures/hh_rlhf_fig2.png)

The authors' own view of the loop: one branch builds the preference model, one builds the policy, and the chat interface feeds new comparisons back.
Figure 2 from Bai et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [arXiv:2204.05862v1](https://arxiv.org/abs/2204.05862v1)

### Data collection

1. Crowdworkers (MTurk and Upwork) chat freely with a model and see two replies per turn
2. Helpfulness: pick the more helpful and honest reply. Red-teaming: try to cause harm and pick the **more harmful** reply
3. Three tranches: base (44k helpful + 42k red-team comparisons), rejection-sampled (52k + 2k), online RLHF (22k helpful)

### Training flow

1. Pretrain the LM, then **preference model pretraining** (StackExchange, Reddit, Wikipedia comparisons)
2. Fine-tune the preference model (PM) on the human comparisons
3. Train the policy with PPO using the PM score as reward, on 137k human prompts + 369k model-written prompts
4. **Iterated online:** deploy the policy to crowdworkers about weekly, add the new data, retrain PM and policy from scratch

### Algorithm

```python
# Language model taught to behave as if an HHH prompt were in front of it
distilled_model = context_distill(pretrained_model, hhh_prompt)
comparisons = collect_comparisons(distilled_model)  # crowdworkers pick between two replies

for iteration in range(num_iterations):  # about weekly
    # Preference model: pretrained on public comparisons, then fine-tuned on the crowdworkers'
    preference_model = finetune(preference_pretrained_model, comparisons)
    # A fresh policy each round: they retrain from the start, not keep updating one model
    policy_model = copy(distilled_model)

    for prompt in prompts_from(comparisons) + model_written_prompts:
        reply = policy_model.generate(prompt, max_tokens=128)

        # log_prob: how likely a model is to write exactly this reply to this prompt
        drift = policy_model.log_prob(reply, prompt) - distilled_model.log_prob(reply, prompt)

        # KL penalty keeps the policy near its start; the weight is so small
        # that the authors say it might be unnecessary
        reward = preference_model(prompt, reply) - 0.001 * drift
        ppo_update(policy_model, prompt, reply, reward)

    # Why: labels on the good replies the policy now writes, where data was thin
    comparisons += collect_comparisons(policy_model)
```

### Equations

- Reward: `reward = preference_score - 0.001 * KL(policy || initial_policy)`
- Preference probability: `P(reply_a beats reply_b) = 1 / (1 + exp(score_b - score_a))`
- `elo_difference ~= 174 * preference_score_difference`
- Empirical law: preference model (PM) score grows roughly linearly in `sqrt(KL)`

### Model

- PPO with clip `0.2`, `gamma = 1`, no entropy bonus; each policy step is one reply to a prompt
- No supervised demonstration stage, finetuning is pure RL after context distillation

## How is this paper novel?

- Studies the helpfulness vs harmlessness tension directly
- Iterated online RLHF fills in the high-quality tail of the data
- Scaling and robustness analysis over model sizes, including train/test PM splits
- Shows RLHF is compatible with specialized skills (code, summarization)

## List of experiments

- **Do the preference models learn the intended preferences?** HHH eval, Bot Adversarial Dialogues, score differences between gendered terms, and agreement among crowdworkers, researchers and the PM
- **Are PM scores calibrated, and how do they scale?** Accuracy vs score difference, model size, dataset size and conversation turn
- **Do crowdworkers prefer the policies?** Elo from head-to-head chats; context-distilled vs static RLHF vs online RLHF; also vs professional human writers
- **Does alignment cost capability?** MMLU, Lambada, HellaSwag, OpenBookQA, ARC and TriviaQA, zero- and few-shot, vs plain LMs; HumanEval for code models
- **Honesty and bias:** TruthfulQA, BBQ-Lite, sentiment toward races and religions, gender bias

### Why the results come out this way

```mermaid
flowchart TD
    A["Current policy is put in front of crowdworkers"] --> B["More data among high-scoring replies"]
    B --> C["Online training does better than static data"]
    D["Little data at high scores"] --> E["Preference model is unreliable there"]
    E --> F["RL exploits it as the policy moves further"]
    G["Refusing is easy to learn"] --> H["Over-optimized for harmlessness"]
    I["Red-team data picks the worse reply"] --> J["Shows what not to do, never what to do"]
    J --> H
    H --> K["Evasive replies"]
    L["Large models fine-tune well and forget little"] --> M["RLHF helps large models on NLP tasks"]
```

- **RLHF helps large models on NLP tasks and hurts small ones.** Why: larger models fine-tune more effectively and forget less; the feedback data also came from 52B models, so it suits large ones (authors' explanation, stated as expectations)
- **Truthfulness improves for large models.** Why: presumably because crowdworkers were told that lying is not helpful (authors' explanation)
- **Online data beats static data.** Why: online and rejection-sampled models fill the upper tail, so the PM can learn finer distinctions between good replies (ablation, authors' explanation)

![Score distributions of the three data sources](figures/hh_rlhf_fig15.png)

Each data collection stage produces more replies at the high end, which is where the preference model was short of examples.
Figure 15 (left panel only) from Bai et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [arXiv:2204.05862v1](https://arxiv.org/abs/2204.05862v1)

- **Train and test PMs drift apart late in RL; larger PMs hold longer.** Why: PMs are less reliable at high rewards and the policy exploits the one it trains against (ablation, authors' explanation)
- **Crowdworker ratings rise less than the PM predicts.** Why: largely distribution shift between held-out prompts and live conversations, plus non-transitive scores and PM errors (authors' explanation)
- **Policies became evasive on sensitive topics.** Why: "I can't answer that" is enough to score well on harmlessness and is easy to learn; red-team data never shows a good reply to a harmful request (authors' explanation)

![Where the policy sits in the preference model's data](figures/hh_rlhf_fig14.png)

The policy ends up in the far tail of the harmlessness data (over-optimized) but in the middle of the helpfulness data (room left).
Figure 14 from Bai et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [arXiv:2204.05862v1](https://arxiv.org/abs/2204.05862v1)

- **A PM trained on only one of helpfulness or harmlessness fails on the other.** Why: the two goals pull against each other; large models may cope better with a mix because they can tell reasonable from harmful requests (ablation, authors' explanation)
- **RLHF helps large code models, though prompting does at least as much.** Why: presumably better general instruction following (authors' explanation)
- **PMs prefer confident, subtly wrong replies over honest unhelpful ones.** Why: they saw only model-written samples, so human-written traps may be out of distribution (authors' explanation)
- **Reward rises linearly with `sqrt(KL)`.** Why: the policy stays close enough to its start for a series expansion to hold (authors' explanation)
- **Gender bias tracks the base model.** Why: large RLHF models show much the same biases as the base model sampled at a lower temperature (authors' explanation)
- **Preferred over professional writers.** No reason established; the authors caution that writers' prompts were not adversarial
- In the paper: [Figures 4 and 13](https://arxiv.org/abs/2204.05862v1) show reward vs KL and the train/test PM gap

### Ablation Studies

- Online mixture vs base data only, equal size and settings; crowdworker Elo
- Data split in half: train a policy against one PM, score it with the other; across policy and PM sizes
- Helpfulness to harmlessness data ratio and loss weighting; PM test accuracy on each
- Summarization feedback mixed into PM training; accuracy on summaries and on HH
- Out-of-distribution detection of harmful prompts (AUROC), with and without a few harmful examples

### Efficiency analysis

- PM accuracy as a function of dataset size and parameter count
- Online PM accuracy on base, rejection-sampled and online test sets (how hard are better replies to rank?)
- How PM score relates to KL distance during RL training

## Preliminaries

### Context distillation

- Fine-tune a model to predict, without the prompt, what it would have predicted with an HHH prompt in front

### Elo score

- Rating fit to pairwise win rates; a difference in rating maps to a probability of being preferred

## GPU hours

- Not mentioned.

## Key takeaways

- At large scale, alignment training and capability mostly go together
- Calibrated PMs are trustworthy only on-distribution, so keep collecting data from the current policy
- Asking red-teamers to pick the worst reply teaches what not to do, not what to do, and led to over-refusal
- Let crowdworkers pick the **best** reply for harmlessness data (authors' recommendation)

## What I still do not understand?

- Why should reward be linear in `sqrt(KL)` well beyond a small perturbation of the initial policy?
- Crowdworkers and Anthropic researchers often disagree on which reply is better, so whose values did the model learn?

## Ideas to pursue

- Test whether the `sqrt(KL)` relation predicts large-model RLHF results from small-model runs
- Collect "best response to a harmful request" data and measure the change in evasiveness

## Similar papers

- [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073)
- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861)
- [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325)
- [Red Teaming Language Models to Reduce Harms](https://arxiv.org/abs/2209.07858)
- [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)
