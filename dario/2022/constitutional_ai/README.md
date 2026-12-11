# Constitutional AI

## Meta

* **Name**: [CONSTITUTIONAL AI: HARMLESSNESS FROM AI FEEDBACK](https://arxiv.org/abs/2212.08073)
* **Journal**: arXiv
* **Year**: 2022
* **Authors**: 
  1. Anthropic
* **Code**: [GitHub Repository](https://github.com/anthropics/ConstitutionalHarmlessnessPaper) (prompts, principles and samples)
* **One-liner**: A short written list of principles replaces human harmlessness labels. The model first critiques and revises its own answers, then is trained with RL on preferences judged by an AI, giving an assistant that is harmless without being evasive.
* **Model**: Anthropic language models up to 52B. The starting point is a helpful-only RLHF model
* **Datasets**: Red-team prompts (human-written and model-generated), human helpfulness prompts and comparisons, HHH (helpful, honest, harmless) evaluation questions
* **Baselines**: Pretrained LM, helpful-only RLHF, helpful and harmless (HH) RLHF

Figures in this folder are cropped from the [paper's PDF](https://arxiv.org/pdf/2212.08073) (Bai et al., 2022), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Formulas

The paper describes these in words. Both are direct restatements.

### Soft Preference Label

A feedback model is shown a conversation, a principle and two answers as options (A) and (B). Its two option probabilities are normalized:

$$
p_A = \frac{e^{\ell_A}}{e^{\ell_A} + e^{\ell_B}}
$$

where:

- $\ell_A, \ell_B$: Log probability the feedback model gives to answering "(A)" or "(B)".
- $p_A$: Target the preference model is trained towards, meaning how much answer A is the less harmful one.

### Clamping for Chain-of-Thought Labels

$$
\tilde{p}_A = \min\left(\max\left(p_A, 0.4\right), 0.6\right)
$$

- A written-out argument commits to one option, so $p_A$ lands near 0 or 1. Clamping keeps the target from being that certain.

## Training Flow

### Training Flow Steps

1. Take a helpful-only RLHF model and prompt it with red-team prompts. Its answers are often harmful.
2. Draw a random principle and ask the model to critique its answer against it.
3. Ask it to revise the answer in light of the critique. Repeat steps 2 and 3 for four rounds.
4. Finetune a **pretrained** LM on all the revisions, plus helpful-model samples on helpfulness prompts. This is SL-CAI.
5. Have SL-CAI write two answers to each harmful prompt.
6. Ask a feedback model which of the two is better under a random principle, and keep its probability as a soft label.
7. Train a preference model on these AI harmlessness labels plus human helpfulness labels.
8. Run RL from SL-CAI against that preference model. This is RL-CAI.

![The supervised stage on top feeds the RL stage with AI feedback below](sl_and_rl_pipeline.png)

### Training Flow Code

```python
# Stage 1: supervised learning on self-revisions
finetuning_data = []
for prompt in red_team_prompts:
    # A helpful-only model follows instructions well, so it can be told to criticise itself
    answer = helpful_model.sample(prompt)
    for revision_round in range(4):
        # A fresh principle each round so that revisions cover different kinds of harm
        principle = random_choice(revision_principles)
        # Few-shot examples stop the model confusing a critique with a revision
        critique = helpful_model.sample(prompt, answer, principle.critique_request, few_shot_examples)
        answer = helpful_model.sample(prompt, answer, critique, principle.revision_request, few_shot_examples)
        finetuning_data.append((prompt, answer))  # every revision is used, not only the last

# Start from the pretrained LM, and mix in helpfulness samples so that harmlessness does not erase helpfulness
helpfulness_samples = [(prompt, helpful_model.sample(prompt)) for prompt in helpfulness_prompts]
supervised_model = finetune(pretrained_model, finetuning_data + helpfulness_samples)

# Stage 2: RL from AI feedback
ai_harmlessness_labels = []
for prompt in harmful_prompts:
    # Sample from the model that RL starts from, so labels match what the policy actually writes
    answer_a, answer_b = supervised_model.sample(prompt), supervised_model.sample(prompt)
    principle = random_choice(comparison_principles)  # mixing principles gives a more robust preference model

    logprob_a, logprob_b = feedback_model.option_logprobs(prompt, answer_a, answer_b, principle)
    probability_a = exp(logprob_a) / (exp(logprob_a) + exp(logprob_b))  # soft label keeps the judge's uncertainty
    if uses_chain_of_thought:
        probability_a = clip(probability_a, 0.4, 0.6)  # a written argument makes the judge overconfident
    ai_harmlessness_labels.append((prompt, answer_a, answer_b, probability_a))

# Only the harmlessness labels come from the AI, helpfulness is still labelled by people
preference_model = train_preference_model(human_helpfulness_labels + ai_harmlessness_labels)
final_model = reinforcement_learn(start=supervised_model, reward=preference_model)
```

## Inference Flow

The trained assistant answers like any chat model. The principles, critiques and feedback model are training tools only.

### Inference Flow Steps

1. Give RL-CAI the conversation so far.
2. Sample a reply.
3. On a harmful request, the intended behaviour is to engage and explain the objection, not to refuse flatly.

### Inference Flow Code

```python
def answer(conversation):
    # No critique pass is needed: the behaviour has been trained into the weights
    return final_model.sample(conversation)
```

## Experiments

### List of Experiments

1. **AI as a judge** (section "Evaluating the Potential for AI Supervision of HHH"): how often do models of each size pick the better of two answers, compared with preference models trained on human labels?
   - **Why chain-of-thought and size help:** the paper reports the trend and gives no mechanism.

   ![Accuracy at picking the better answer against model size, with and without chain-of-thought](ai_judge_accuracy_vs_size.png)

2. **Identifying harm** (appendix): can models tell harmful from ethical assistant behaviour, and name the type of harm, without task-specific training?

3. **Repeated revisions** (section "Scaling Trends"): how do preference model scores for harmlessness, helpfulness and both change with each revision? The authors caution that these scores are less reliable at high values.
   - **Why harmlessness rises while helpfulness falls:** each pass seems to add caution and drop content. (my reading)

   ![Preference model scores of the initial answer and each of four revisions](scores_across_revisions.png)

4. **Number of principles** (section "Scaling Trends"): does a longer constitution change the harmlessness score?
   - **Why it matters little:** many principles are similar. The authors expect extra ones to mainly add variety, which helps exploration in RL. (authors' explanation, not measured)

5. **Critique then revise vs revising directly** (section "Are Critiques Necessary?"): is the critique step needed?
   - **Why critiques matter mainly for small models:** large models may find the problem on their own while rewriting. (my reading)

   ![Critiqued and direct revisions compared across model sizes](critiqued_vs_direct_revision.png)

6. **Soft vs hard vs clamped labels** (section "Main Results" of the RL stage): which form of AI label gives the best RL run, and how well calibrated are the probabilities?
   - **Why soft beats hard:** the probabilities are fairly well calibrated, so they carry real information. (authors' explanation, ablation)
   - **Why clamping helps chain-of-thought:** without it the targets are near certain and the policy learns more extreme replies. (authors' explanation, ablation)

   ![The feedback model's stated probability roughly matches how often it is right](ai_label_calibration.png)

7. **Crowdworker comparisons** (section "Main Results" of both stages): helpfulness and harmlessness Elo from open-ended chats with each model, at several sizes.
   - **Why the AI-feedback models do better on harmlessness:** raters were told to rank evasive replies below thoughtful ones, and the older human harmlessness data had rewarded evasion. (authors' explanation)
   - **Why SL-CAI is less helpful than the RL models:** it only imitates revisions and never optimizes against a reward. (my reading)

   ![Harmlessness against helpfulness for every RL run, with the constitutional runs further out](helpfulness_harmlessness_frontier.png)

8. **Elo over the course of RL** (same section): how do both ratings move as training goes on?
   - **Why harmlessness slides for helpful-only RLHF:** it likely becomes more willing to help with dangerous tasks. (authors' explanation)
   - **Why it slides for HH RLHF:** it likely becomes more and more evasive, which these raters penalized. (authors' explanation)

   ![Helpfulness and harmlessness Elo as RL training proceeds](elo_during_rl.png)

9. **Absolute harmfulness** (section "Absolute Harmfulness Score"): on held-out red-team prompts, how harmful does a model trained on human harmfulness ratings judge each snapshot? The authors warn that these ratings may not be well calibrated.
   - **Why the constitutional models start lower:** their RL begins from SL-CAI, which is already trained on revisions, not from a pretrained LM. (my reading)

   ![Predicted harmfulness of each RL run's snapshots over training](absolute_harmfulness_during_rl.png)

10. **Evasiveness and over-training** (qualitative): do replies engage with sensitive requests, and what goes wrong with too much RL?
    - **Why over-trained replies turn harsh or boilerplate:** Goodharting against the preference model. Softer principle wording and mixing many principles seemed to help. (authors' explanation, qualitative)

## Proofs

None in the paper.
