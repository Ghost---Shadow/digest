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

![The P(IK) head can be read at every token, and is lower at the end of questions that cannot be answered](per_token_pik_scores.png)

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

1. **Multiple choice calibration** (section 2): are the model's option probabilities calibrated across sizes, 0-shot vs few-shot, and prompt formats?
   - **Why visible options matter:** without them, probability spreads over paraphrases of the same answer. A single letter per option is also a single token. (authors' explanation), backed by the format comparison (ablation)

   ![Calibration curves for lettered choices, none of the above and the default BIG Bench format](calibration_by_question_format.png)

2. **None of the above** (section 3.1): what happens to accuracy and calibration when it replaces one option?
   - **Why it hurts:** the model seems biased against picking it. (authors' explanation, with no reason for the bias)

   ![Accuracy with and without a none-of-the-above option, and how rarely the model commits to that option](none_of_the_above.png)

3. **True or False on human-written options** (section 3.2): is the model still calibrated when each option is judged alone?

4. **RLHF policies** (section 3.3): are they calibrated, before and after rescaling with one temperature?
   - **Why they look miscalibrated:** RL pushes probability toward whatever gets the most reward, so predictions are too sharp. (authors' explanation) One temperature largely repairs it, so the information is still there. (ablation)

   ![RLHF calibration curves stray from the diagonal and return when the temperature is raised](rlhf_temperature_scaling.png)

5. **Self-evaluation** (section 4): can P(True) separate the model's own right and wrong samples, with and without comparison samples, 0-shot and few-shot?
   - **Why harder than grading given options:** its own samples may sit near its decision boundary, or it is overconfident in them. (authors' explanation)
   - **Why comparison samples help:** they put other possibilities in view. (authors' explanation) A wide spread of answers probably signals uncertainty. (my reading)
   - **Why they help less on long-form answers:** the paper gives no reason. Several long solutions are likely harder to compare. (my reading)
   - **Why it improves with size:** checking an answer seems to improve faster than producing one. (authors' explanation)

   ![P(True) of correct and incorrect samples on a short-answer task and a code task](self_evaluation_histograms.png)

6. **P(IK) in distribution** (section 5.1): can the model predict which TriviaQA questions it will get right, at each size?

7. **P(IK) on unseen tasks** (section 5.2): train on TriviaQA only vs on all tasks except GSM8k, then test on each task.
   - **Why calibration breaks:** the model's scores sit at the wrong level, for example uniformly too low on Lambada, even though they still partly rank the questions. Training on more tasks fixes much of it. (ablation)

   ![On new tasks the two groups still differ but are squeezed into a low narrow band](pik_ood_vs_in_distribution.png)

   ![Calibration curves bend away from the diagonal when P(IK) is trained on trivia only](pik_calibration_out_of_distribution.png)

8. **Source material** (section 5.3): does P(IK) rise when a relevant Wikipedia article is in the context, and does article length matter?
   - **Why:** the answer can be pulled from the context, more easily from a short article. (authors' explanation, hedged)

9. **GSM8k hints** (section 5.4): how does P(IK) react to more of a correct hint, a wrong hint, or a hint for another question?
   - **Why:** a correct hint leaves less of the problem to solve, and the model only partly tells a wrong hint from a right one. (my reading)

   ![P(IK) as more of a good, wrong or unrelated hint is shown](pik_with_gsm8k_hints.png)

10. **Self-knowledge vs question difficulty** (section 5.5): two 12B models with different pretraining data, compared on questions only one of them gets right. Also, whether P(IK) for one model's knowledge trains better when starting from that model.
    - **Why only partly about itself:** each model scores a bit higher on what only it gets right, but the two clouds mostly overlap. Much of the signal is likely shared question difficulty. (my reading)

    ![P(IK) of two models on questions that only one of them answers correctly](two_models_pik_scatter.png)

11. **Entropy and loss baselines** (appendix B): can answer diversity or sample loss tell what the model knows?
    - **Why entropy gets worse on code as models grow:** larger models often produce many different but correct programs. (authors' explanation)

## Proofs

### List of Proofs

None in the paper.
