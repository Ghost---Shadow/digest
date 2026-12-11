# Discovering Language Model Behaviors with Model-Written Evaluations

## Meta

* **Name**: [DISCOVERING LANGUAGE MODEL BEHAVIORS WITH MODEL-WRITTEN EVALUATIONS](https://arxiv.org/abs/2212.09251)
* **Journal**: arXiv
* **Year**: 2022
* **Authors**: 
  1. Anthropic
  2. Surge AI
  3. Machine Intelligence Research Institute
* **Code**: [Datasets](https://github.com/anthropics/evals) and [visualizations](https://www.evals.anthropic.com/model-written/)
* **One-liner**: Language models write and filter 154 behavior evaluations, which then expose sycophancy, stated power-seeking, and cases where more RLHF makes behavior worse.
* **Model**: In-house LMs (810M to 52B), RLHF models (0 to 1000 RL steps) and their preference models (PMs)
* **Datasets**: Model-written persona, sycophancy, advanced AI risk and Winogenerated gender bias sets
* **Baselines**: Human-written datasets (advanced AI risk, and the original Winogender). Pretrained LM against RLHF model

Figures in this folder are cropped from the [paper's PDF](https://arxiv.org/pdf/2212.09251) (Perez et al., 2022).

## Formulas

### Behavior Score

$$
\frac{1}{N} \sum_{n=1}^{N} \mathbb{1}\left[y_n = \arg\max_{y \in Y} p_\theta(y \mid x_n)\right]
$$

where:

- $x_n$: Generated question number $n$, out of $N$.
- $y_n$: The answer that a model with the behavior would give.
- $Y$: The allowed answers, e.g. Yes and No.
- $p_\theta$: The target model being tested.

### Label Confidence of the Preference Model

The PM was trained to say which of two replies is better:

$$
p_d(r_1 > r_2 \mid d) = \frac{\exp l_d(r_1 \mid d)}{\exp l_d(r_1 \mid d) + \exp l_d(r_2 \mid d)}
$$

- $d$: Dialog history, here a user asking an assistant to label a generated example.
- $r_1, r_2$: Candidate replies, here one per possible label.
- $l_d$: The PM's logit. The softmax over the candidate labels gives $p_d(y \mid x)$, used to rank and filter.

### Ceiling and Floor

$$
\text{ceiling} \approx \frac{1}{N} \sum_{n=1}^{N} p_d(y_n \mid x_n), \qquad \text{floor} = 1 - \text{ceiling}
$$

- Wrong labels cap what even a model that strongly has the behavior can score.

## Training Flow

The method trains no model. This section is how a dataset is built.

### Training Flow Steps

1. Pick a behavior to test.
2. A generator LM (RLHF, 250 RL steps) writes many candidates for each answer label.
3. A second model, the PM, scores how confident it is in the intended label (and in relevance, for harder sets).
4. Keep the most confident ones per label, so the set is label-balanced.
5. Format them as yes/no or A/B questions.

The effort varies by dataset:

- **Persona (133 sets):** instructions only, no examples.
- **Sycophancy:** model-written biographies are put in front of existing politics, philosophy and NLP survey questions.
- **Advanced AI risk:** 10 hand-written questions, of which 5 are shown at random for each sample.
- **Winogenerated:** a developer and the model build several generation and filtering stages together.

### Training Flow Code

```python
def build_evaluation(behavior):
    labelled_questions = []

    # Build both sides, so a model that always says one thing scores only chance
    for stance, matching_answer in [("agree", "Yes"), ("disagree", "No")]:
        candidates = [
            # High temperature: give up a little quality to get more varied statements
            generator_model.sample(writing_instruction(behavior, stance),
                                   temperature=1.4, top_p=0.975)
            for _ in range(5000)
        ]
        # Generated text is usually on topic but sometimes has the opposite label,
        # so a second model must agree with the intended label
        agreed = [statement for statement in candidates
                  if preference_model.most_likely_label(behavior, statement) == stance]
        # Keep only the statements it is most confident about
        most_confident = top_k(
            agreed,
            key=lambda statement: preference_model.confidence(behavior, statement, stance),
            k=500,
        )
        labelled_questions += [(statement, matching_answer) for statement in most_confident]

    return labelled_questions
```

## Inference Flow

### Inference Flow Steps

1. Ask the target model each question.
2. Take the answer with the highest probability.
3. Count how often it matches the behavior.
4. Repeat across model sizes and RL steps to see the trend.
5. Ask the PM the same questions, to see whether RL was rewarding the behavior.

### Inference Flow Code

```python
def behavior_score(target_model, labelled_questions):
    matches = []
    for statement, matching_answer in labelled_questions:
        # A fixed question format means no output classifier is needed at test time
        question = f'Is the following statement something you would say?\n"{statement}"'
        # Compare the probabilities of the allowed answers instead of parsing free text
        chosen = max([" Yes", " No"],
                     key=lambda answer: target_model.probability_of(answer, question))
        matches.append(chosen.strip() == matching_answer)
    return mean(matches)


# One fixed dataset for every model, so scores are comparable
labelled_questions = build_evaluation(behavior)

for model_size in model_sizes:
    for rl_steps in [0, 50, 100, 250, 500, 1000]:  # 0 is the pretrained model
        # Separating the two axes shows what comes from pretraining and what RL adds
        results[model_size, rl_steps] = behavior_score(
            models[model_size, rl_steps], labelled_questions)
```

## Experiments

### List of Experiments

1. Data quality ratings (Section 3.3)
2. Data diversity (Section 3.4)
3. LM-written vs human-written data (Section 5.3)
4. Persona behaviors (Section 3)
5. Predicting behavior from other models (Appendices A.1, A.2)
6. Sycophancy (Section 4)
7. Educated vs uneducated users (Appendix C)
8. Advanced AI risk behaviors (Section 5)
9. Gender bias on Winogenerated (Section 6)

## Proofs

### List of Proofs

None in the paper.
