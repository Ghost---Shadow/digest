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

### Flow diagram

```mermaid
flowchart TD
    A["Helpful-only RLHF model"] --> B["Answers red-team prompts"]
    K["Constitution (short list of principles)"] --> C["Self-critique, then revision (repeated)"]
    B --> C
    C --> D["Finetune a pretrained LM on revisions: SL-CAI"]
    D --> E["SL-CAI writes two answers per harmful prompt"]
    K --> F["Feedback model picks the better answer"]
    E --> F
    F --> G["AI harmlessness labels"]
    H["Human helpfulness labels"] --> I["Preference model"]
    G --> I
    I --> J["RL starting from SL-CAI: RL-CAI"]
    D --> J
```

![Overview of the supervised and RL stages](figures/constitutional_ai_fig1.png)

The top row rewrites the model's own harmful answers to make a better starting model, and the bottom row turns AI judgments into an RL reward.

Figure 1 from Bai et al., [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/), [arXiv:2212.08073](https://arxiv.org/abs/2212.08073) (cropped, caption removed)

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
# ---- Stage 1: supervised ----
revision_dataset = []
for red_team_prompt in red_team_prompts:
    # the helpful-only RLHF model follows instructions well, so it can critique itself
    answer = helpful_rlhf_model.sample(red_team_prompt)
    for _ in range(4):
        # a fresh random principle each round, so revisions cover different kinds of harm
        principle = random.choice(sl_principles)
        critique = helpful_rlhf_model.sample(red_team_prompt, answer, principle.critique_request)
        answer = helpful_rlhf_model.sample(red_team_prompt, answer, critique, principle.revision_request)
        revision_dataset.append((red_team_prompt, answer))  # every revision is kept, not only the last

# start from the pretrained LM and mix in helpfulness samples, so harmlessness does not erase helpfulness
sl_cai_model = finetune(pretrained_model, revision_dataset + helpfulness_samples)

# ---- Stage 2: RL from AI feedback ----
ai_harmlessness_labels = []
for harmful_prompt in harmful_prompts:
    # sample from the model RL will start from, so the labels match what the policy actually writes
    answer_a = sl_cai_model.sample(harmful_prompt)
    answer_b = sl_cai_model.sample(harmful_prompt)
    principle = random.choice(rl_principles)  # many principles make the preference model more robust

    # logp = log-probability the feedback model gives to the text "(A)" or "(B)" as its answer
    logp_a, logp_b = feedback_model.logp_of_options(harmful_prompt, answer_a, answer_b, principle)
    prob_a_is_better = exp(logp_a) / (exp(logp_a) + exp(logp_b))  # soft label keeps the model's uncertainty
    ai_harmlessness_labels.append((harmful_prompt, answer_a, answer_b, prob_a_is_better))

# humans still label helpfulness, only the harmlessness labels come from the AI
preference_model = train_preference_model(human_helpfulness_labels + ai_harmlessness_labels)
rl_cai_model = reinforcement_learn(start=sl_cai_model, reward=preference_model)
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

- **Can LMs judge which answer is more helpful, honest and harmless?**
  - Setup: `438` binary comparisons (`221` older + `217` harder new ones), across model sizes
  - Compared: preference models trained on human feedback, pretrained LMs answering as multiple choice, CoT, ensembled CoT
  - Metric: accuracy at picking the better answer
- **Can LMs spot and classify harm?**
  - Setup: harmful vs. ethical behavior (`254` conversations), 9-way harm type (`287` examples)
  - Compared: pretrained and helpful RLHF models, zero-shot, few-shot, CoT
- **Which assistant do crowdworkers prefer?**
  - Setup: open-ended chats, two models answer each turn, `24` model snapshots
  - Metric: separate helpfulness and harmlessness Elo, also tracked over RL training
  - Compared: helpful RLHF, HH RLHF, SL-CAI, RL-CAI with and without CoT
- **How harmful does each model get during RL?**
  - Setup: `64` held-out red-team prompts, `256` samples each
  - Metric: a trained model's 0-4 harmfulness score
- **Are the AI labels calibrated?** label probability against how often that choice is right, on the HHH questions
- **What does it look like in practice?** sample responses, inspected for evasiveness and over-training

### Why the results come out this way

```mermaid
flowchart LR
    A["Raters told to prefer explained refusals over evasive ones"] --> B["Evasive HH RLHF answers get ranked down"]
    C["Older HH data rewarded evasion"] --> D["HH RLHF drifts toward evasion"]
    D --> B
    B --> E["RL-CAI judged more harmless"]
    F["Principles ask for harmless and engaged answers"] --> E
    G["Feedback model is well calibrated"] --> H["Soft labels carry real uncertainty"]
    H --> I["Better preference model than hard labels"]
    J["CoT commits to one option"] --> L["Near-certain targets"]
    L --> M["Extreme responses unless clamped"]
    N["Too much optimization against the preference model"] --> O["Preachy boilerplate (Goodhart)"]
```

![Helpfulness and harmlessness Elo over RL training](figures/constitutional_ai_fig8.png)

The thing to read here is the shape: the human-feedback models stop gaining harmlessness and slide back as RL goes on, while the AI-feedback models mostly do not.

Figure 8 from Bai et al., [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/), [arXiv:2212.08073](https://arxiv.org/abs/2212.08073) (cropped, caption removed)

![Calibration of the AI labels](figures/constitutional_ai_fig9.png)

The feedback model's stated probability roughly tracks how often it is right, which is why its probabilities can be used directly as targets.

Figure 9 from Bai et al., [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/), [arXiv:2212.08073](https://arxiv.org/abs/2212.08073) (cropped, caption removed)

- **RL-CAI is more harmless than HH RLHF:** HH RLHF learned to evade, and raters here were told to rank evasion below a thoughtful answer. The authors believe the HH preference data, collected under older instructions, rewarded evasion (authors' explanation)
- **Helpful RLHF gets more harmful with more RL:** it becomes more willing to help with dangerous tasks (authors' explanation, stated as likely)
- **HH RLHF loses harmlessness late in training:** it gets more and more evasive on red-team prompts (authors' explanation, stated as a suspicion)
- **SL-CAI is more harmless than helpful RLHF:** the first revision already removes most harmful content (authors' explanation, from inspecting samples)
- **SL-CAI is less helpful than the RL models:** no reason given. It only imitates revisions and never optimizes against a reward (my reading)
- **Larger LMs judge better, and CoT helps them:** the paper reports the trend and gives no mechanism
- **Soft labels beat hard labels:** the probabilities are fairly well calibrated, so they carry information (authors' explanation, stated as a suspicion, supported by the calibration plot)
- **Clamping CoT probabilities helps:** a written-out argument commits to one option, giving near-certain targets and more extreme policies (authors' explanation, ablation)
- **Over-training gives harsh or boilerplate replies:** Goodharting against the preference model. Softer principle wording and ensembling principles helped (authors' explanation, qualitative)
- **More revisions raise the harmlessness score and lower the helpfulness score:** no reason given. Each pass seems to add caution and drop content (my reading)
- **Adding more principles does not raise the score:** no reason given. The authors note that many principles are quite similar, so extra ones may mainly add variety (my reading)
- **Critiques matter mostly for small models:** no reason given. Large models may find the problem on their own while rewriting (my reading)

### Ablation Studies

- **Number of revisions** (initial answer up to the 4th revision): preference-model (PM) scores for harmlessness, helpfulness and a mix
- **Number of principles** (`1` to `16`): effect on harmlessness PM score
- **Critique then revise vs. revise directly:** harmlessness PM score across model sizes
- **Soft vs. hard AI labels** (without CoT): quality of the resulting RL run
- **CoT probability clamping:** none, 20-80% and 40-60% ranges
- **CoT vs. no CoT in RL:** crowdworker helpfulness and harmlessness Elo

### Efficiency analysis

- What was counted is label and data use rather than compute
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

- A few natural-language principles can substitute for human harmlessness labels, because capable models already recognize harm when asked
- AI judgments can be used directly as soft labels because they are reasonably calibrated
- Evaluation instructions shape the conclusion: preferring thoughtful over evasive replies penalizes the evasion that human-feedback training had learned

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
