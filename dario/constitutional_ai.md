# [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073)

## Meta

* Journal   - arXiv
* Year      - 2022
* Author    - Anthropic (Yuntao Bai, Saurav Kadavath, Sandipan Kundu, Amanda Askell, ..., Dario Amodei, Nicholas Joseph, Sam McCandlish, Tom Brown, Jared Kaplan)
* Code      - [github.com/anthropics/ConstitutionalHarmlessnessPaper](https://github.com/anthropics/ConstitutionalHarmlessnessPaper) (prompts, principles, samples, evals)
* Slides    - 
* One liner - Trains a harmless, non-evasive assistant with no human harmlessness labels, using a short list of principles for self-critique/revision (SL) and then RL from AI feedback (RLAIF).
* Model     - Anthropic pretrained LMs of several sizes (main RL runs at 52B); starting point is a helpful-only RLHF model
* Datasets  - Red-team prompts (`182,831`), human helpfulness prompts (`135,296`), HHH comparison evals (`438` questions)
* Baselines - Pretrained LM, helpful-only RLHF, helpful + harmless (HH) RLHF

## What problem does it solve?

- RLHF needs tens of thousands of human labels, and nobody can summarize what objective that pile of labels actually encodes
- Prior HH RLHF assistant was often evasive ("I can't answer that"), because crowdworkers rewarded evasion on harmful inputs
- Human supervision will not scale as models approach or exceed human ability on tasks
- Changing the target behavior should not require a new round of data collection

## How does it solve it?

### Stage 1: Supervised (critique -> revision -> finetune)

1. Sample a response from the helpful-only RLHF model to a red-team prompt (usually harmful)
2. Draw a random principle; ask the model to **critique** its response against it
3. Ask the model to **revise** the response in light of the critique
4. Repeat, `4` critique-revision pairs per prompt (few-shot examples keep the model from confusing critique and revision)
5. Finetune a **pretrained** LM on all revisions plus helpful-RLHF samples on helpfulness prompts -> `SL-CAI`

### Stage 2: RL from AI feedback (RLAIF)

1. `SL-CAI` generates a pair of responses per harmful prompt
2. A feedback model gets a multiple-choice question: which of (A)/(B) is better under a randomly drawn principle?
3. Normalized probabilities of (A) and (B) become **soft** preference targets
4. Train a preference model (PM) on human helpfulness labels + AI harmlessness labels
5. RL from `SL-CAI` against that PM -> `RL-CAI`

### Algorithm

```python
# stage 1
for prompt in red_team_prompts:
    resp = helpful_rlhf.sample(prompt)
    for _ in range(4):
        p = random.choice(principles)
        crit = helpful_rlhf.sample(prompt, resp, p.critique_request)
        resp = helpful_rlhf.sample(prompt, resp, crit, p.revision_request)
        sl_data.append((prompt, resp))
sl_cai = finetune(pretrained, sl_data + helpful_samples)

# stage 2
for prompt in harmful_prompts:
    a, b = sl_cai.sample(prompt), sl_cai.sample(prompt)
    target = feedback_model.prob_A_vs_B(prompt, a, b, random.choice(principles))
    ai_labels.append((prompt, a, b, target))
pm = train_pm(human_helpful_labels + ai_labels)
rl_cai = rl(sl_cai, reward=pm)
```

### Model

- Feedback model: pretrained LM for plain labels; helpful RLHF model for chain-of-thought (CoT) labels ("Let's think step-by-step")
- CoT probabilities are overconfident, so they are **clamped to 40-60%**
- `16` harmlessness principles for revisions and `16` for comparisons, chosen ad hoc
- SL: 1 epoch, learning rate `0.5x` pretraining rate, batch `1024` sequences

## How is this paper novel?

- Human oversight for harmlessness is reduced to a **written constitution** plus a few few-shot examples
- Replaces human preference labels with model-generated ones (RLAIF)
- Targets "harmless but non-evasive": engage and explain the objection instead of refusing flatly
- Uses CoT to make the labeller's reasoning visible

## List of experiments

- **Can LMs judge HHH?** `438` binary comparisons (`221` old + `217` harder new ones); CoT helps a lot at large sizes, ensembling 5 CoTs adds a little; trend suggests models above 52B would match human-feedback PMs
- **Crowdworker Elo** (`10,274` helpfulness and `8,135` further comparisons over `24` snapshots); exact Elos are only in figures

| Model | Result |
|---|---|
| Helpful RLHF | More helpful, more harmful than HH RLHF |
| HH RLHF | Less harmful, tends to be evasive |
| SL-CAI | Less helpful than the RL models; harmlessness between the two RLHF models |
| RL-CAI (+/- CoT) | **Most harmless**, without great helpfulness cost; virtually never evasive |

- **Absolute harmfulness** (0-4 score model, `64` held-out prompts x `256` samples): helpful RLHF worsens during training; HH RLHF and RL-CAI improve
- **Failure mode:** over-training causes Goodharting, e.g. preachy or boilerplate replies like "you are valid, valued, and cared for"

### Ablation Studies

- **Revisions:** harmlessness PM score rises monotonically with `0 -> 4` revisions; helpfulness PM score drops
- **Number of principles** (`1` to `16`): no significant PM score effect; authors expect more diversity (not measured)
- **Critique vs. direct revision:** critiques help small models; little difference for large ones; critiques are often inaccurate or overstated
- **Soft vs. hard labels:** soft much better without CoT
- **CoT clamping:** 20-80% slightly better than none, 40-60% better still
- **CoT vs. no CoT in RL:** slightly more harmless, slightly less helpful

### Efficiency analysis

- No human harmlessness labels; helpfulness still uses `135,296` human comparisons
- AI harmlessness comparisons: `182,831`; RL adds `491,142` red-team and `474,300` helpfulness model-written prompts
- SL stage alone needs no RL infrastructure

## Preliminaries

### RLHF

- Train a PM on pairwise human choices, then optimize the policy with RL using the PM score as reward

### Elo from head-to-head comparisons

- Crowdworkers chat and pick the better of two models' replies; ratings are fit from win rates (only differences matter)

## GPU hours

- Not reported.

## Key takeaways

- A few natural-language principles can substitute for human harmlessness labels
- Model judgments are calibrated enough to be used directly as soft labels
- Evaluation instructions matter: workers here were told to prefer thoughtful over evasive replies, which narrows the HH vs. helpful gap compared with prior work

## What I still do not understand?

- How much of the gain over HH RLHF comes from the changed rater instructions (the HH PM data rewarded evasion)?
- Which individual principles drive behavior, and what happens when they conflict?

## Ideas to pursue

- Remove the human helpfulness labels too (authors suggest it is possible)
- Online RLAIF: keep refreshing AI labels on the current policy's outputs
- Generate labels along many behavioral axes and study how the resulting PMs correlate

## Similar papers

- [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)
- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861)
- [Red Teaming Language Models to Reduce Harms](https://arxiv.org/abs/2209.07858)
- [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221)
- [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)
