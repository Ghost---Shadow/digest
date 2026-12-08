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
data = collect(context_distilled_52b)
for week in range(num_iterations):
    pm = finetune(preference_pretrained_lm, data)
    policy = copy(context_distilled_lm)
    for prompt in prompts_from(data) + model_written_prompts:
        y = policy.sample(prompt, max_tokens=128)
        r = pm(prompt, y) - 0.001 * kl(policy, context_distilled_lm)
        ppo_update(policy, prompt, y, r)
    data += collect(policy)  # crowdworkers chat with the new model
```

### Equations

- Reward: `r_total = r_PM - lambda_KL * D_KL(policy || policy_0)`, with `lambda_KL = 0.001`
- Preference probability: `P(A > B) = 1 / (1 + exp(r_PM(B) - r_PM(A)))`
- `delta Elo ~= 174 * delta PM score`
- Empirical law: PM score grows roughly linearly in `sqrt(D_KL)`

### Model

- PPO with clip `0.2`, `gamma = 1`, no entropy bonus; each policy step is one reply to a prompt
- No supervised demonstration stage, finetuning is pure RL after context distillation

## How is this paper novel?

- Studies the helpfulness vs harmlessness tension directly
- Iterated online RLHF fills in the high-quality tail of the data
- Scaling and robustness analysis over model sizes, including train/test PM splits
- Shows RLHF is compatible with specialized skills (code, summarization)

## List of experiments

- **HHH eval:** 52B preference model **86%**, versus a reported mean human score of 75%
- **NLP evals:** RLHF hurts small models, but helps large ones zero-shot and is about neutral few-shot
- **TruthfulQA (MC1):** improves for large models, closing a bit less than half the zero-to-few-shot gap
- **vs professional writers:** online HH model preferred ~56-57%, helpful-only 51% (non-adversarial prompts)
- **HumanEval:** RLHF on code models helps large models modestly; simply prompting does slightly better
- **Bias:** more positive sentiment toward all groups, but gender bias tracks the base LM

### Ablation Studies

- **Online vs static (equal data, same settings):** online mixture clearly preferred by crowdworkers
- **Train PM vs test PM:** agree up to about 150k RL samples, then the policy over-fits the train PM; larger PMs are more robust
- **Data mix:** a PM trained only on helpfulness (or harmlessness) is much worse than chance on the other
- **Summarization + HH mixed PM training:** no accuracy loss on either
- **OOD detection:** harmful prompts flagged with AUROC ~0.85 with no harmful examples, **0.94** with just 10

### Efficiency analysis

- Online data is small (22k comparisons) but sits where the PM needs it most
- PM accuracy scales roughly log-linearly with data and model size
- Online PM accuracy is 74% / 70% / 67% on base / rejection-sampled / online data: better samples are harder to rank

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
- Crowdworker-researcher agreement is only ~63%, so whose values did the model learn?

## Ideas to pursue

- Test whether the `sqrt(KL)` relation predicts large-model RLHF results from small-model runs
- Collect "best response to a harmful request" data and measure the change in evasiveness

## Similar papers

- [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073)
- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861)
- [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325)
- [Red Teaming Language Models to Reduce Harms](https://arxiv.org/abs/2209.07858)
- [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)
