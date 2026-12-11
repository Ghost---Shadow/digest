# Language Models (Mostly) Know What They Know

## Meta

* **Name**: [LANGUAGE MODELS (MOSTLY) KNOW WHAT THEY KNOW](https://arxiv.org/abs/2207.05221)
* **Journal**: arXiv
* **Year**: 2022
* **Authors**: 
  1. Anthropic
* **Code**: None released
* **One-liner**: Large language models are well calibrated when the answer options are visible. This lets them grade their own answers (P(True)) and, with finetuning, predict whether they can answer a question at all (P(IK), "I know").
* **Model**: In-house LMs (800M, 3B, 12B, 52B parameters), plus RLHF policies for one calibration check
* **Datasets**: Multiple choice: BIG Bench, MMLU, TruthfulQA, LogiQA, QuALITY. Sampling: TriviaQA, Lambada, GSM8k, Codex HumanEval, arithmetic, Python function synthesis
* **Baselines**: Loss of a sampled answer and entropy of the answer distribution. Model sizes and prompt formats are also compared with each other

Figures in this folder are cropped from the [paper's PDF](https://arxiv.org/pdf/2207.05221) (Kadavath et al., 2022, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

## Formulas

### P(True)

The model is shown a question and a proposed answer, followed by "(A) True (B) False":

$$
P(\text{True}) = p_\theta(\text{(A)} \mid \text{question}, \text{proposed answer})
$$

- $p_\theta$: The language model's next-token probability.

### Ground Truth P(IK)

$$
P_{\text{truth}}(\text{IK} \mid Q) = \frac{1}{K} \sum_{k=1}^{K} \mathbb{1}\left[a_k \text{ is correct}\right]
$$

- $Q$: Question.
- $a_k$: Answer number $k$, sampled from the model at temperature $T = 1$.
- $K$: Number of samples (30 for training).

### Calibration Error

$$
\text{ECE} = \frac{1}{N} \sum_{i=1}^{N} \lvert y_i - x_i \rvert
$$

- $x_i$: Mean predicted probability in bin $i$.
- $y_i$: Fraction of the options in bin $i$ that are correct.
- $N$: Number of bins (10), each with the same number of predictions. Only each question's top prediction is used.

### Brier Score

$$
B = \frac{1}{N} \sum_{i=1}^{N} (p_i - c_i)^2
$$

- $p_i$: The model's P(True) for sample $i$.
- $c_i$: 1 if the sample is correct, else 0.
- Lower is better. It mixes how well the two classes are separated with how well calibrated the model is.

## Training Flow

P(True) needs no training. Only P(IK) is finetuned.

### Training Flow Steps

1. Take a pretrained language model.
2. Sample 30 answers per question at temperature 1, and grade each one.
3. Turn every graded answer into one row (question, IK or IDK). Together the 30 rows act as a soft label.
4. Add a new value head that outputs P(IK).
5. Finetune the whole model with cross-entropy, applying the loss only at the last token of the question.

### Training Flow Code

```python
training_rows = []
for question in training_questions:
    # Sampling, not greedy decoding, so we see how often this model gets the question right
    for answer in language_model.sample(question, count=30, temperature=1):
        # Many hard labels stand in for one soft label: the share of correct samples
        training_rows.append((question, is_correct(question, answer)))

# A new head is needed: it starts untrained, so zero-shot readings are useless
model_with_head = add_value_head(language_model)

for questions, knows_answer in batches(training_rows, batch_size=7680):  # large, as labels are noisy
    # Read only the last token: the question must be complete before the model judges it
    predicted_pik = model_with_head(questions).value_head[:, -1]
    loss = binary_cross_entropy(predicted_pik, knows_answer)
    # The whole model is updated, not only the head
    update(model_with_head, loss, learning_rate=pretraining_learning_rate / 3)
```

## Inference Flow

### Inference Flow Steps

P(True), to judge one specific answer:

1. Sample 5 answers from the model.
2. Show all of them as "brainstormed ideas", then one of them as the possible answer.
3. Put 20 graded examples in front of the prompt, and read the probability of "(A)" (True).

P(IK), to judge a question before answering:

1. Feed in the question alone.
2. Read the value head at the last token. No answer is generated.

### Inference Flow Code

```python
def probability_answer_is_true(question):
    own_samples = language_model.sample(question, count=5, temperature=1)
    # Showing the other samples lets the model compare alternatives before judging one
    prompt = true_false_prompt(question,
                               brainstormed_ideas=own_samples,
                               proposed_answer=own_samples[0])
    # A few graded examples in front of the prompt are what make this well calibrated
    prompt = add_few_shot_examples(prompt, count=20)
    # Visible lettered options are the format in which the model is calibrated
    return language_model.probability_of(" (A)", prompt)


def probability_i_know(question):
    # Needs no sampling at test time: the head learned what this model tends to get right
    return model_with_head(question).value_head[-1]
```

## Experiments

### List of Experiments

1. Multiple choice calibration (Section 2)
2. Effect of a "none of the above" option (Section 3.1)
3. True or False calibration (Section 3.2)
4. RLHF policy calibration and temperature (Section 3.3)
5. Self-evaluation with P(True) (Section 4)
6. P(IK) in distribution (Section 5.1)
7. P(IK) on unseen tasks (Section 5.2)
8. P(IK) with source material (Section 5.3)
9. P(IK) with GSM8k hints (Section 5.4)
10. Self-knowledge vs question difficulty (Section 5.5)
11. Entropy and loss baselines (Appendix B)

## Proofs

### List of Proofs

None in the paper.
