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

1. AI as a preference judge (Supervision of HHH)
2. Identifying harmful behavior (Appendix)
3. Repeated revisions (Scaling Trends)
4. Number of constitutional principles (Scaling Trends)
5. Critique-revision vs direct revision (Are Critiques Necessary?)
6. Soft, hard and clamped AI labels (RL Main Results)
7. Crowdworker Elo comparisons (Main Results)
8. Elo over the course of RL (Main Results)
9. Absolute harmfulness during RL (Absolute Harmfulness Score)
10. Evasiveness and over-training (qualitative)

## Proofs

None in the paper.
