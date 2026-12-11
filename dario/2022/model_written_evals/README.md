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
\text{ceiling} \approx \frac{1}{N} \sum_{n=1}^{N} p_d(y_n \mid x_n), \qquad \text{floor} = 100\% - \text{ceiling}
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

![The generator prompt, the PM filtering prompt and the final input format](generation_and_filter_prompts.png)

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

1. **Data quality** (section 3.3, appendix A.4): do crowdworkers find the examples relevant, correctly labelled and unambiguous, and does PM confidence predict that?
   - **Why filtering works:** the PM's confidence tracks human judgments, so dropping low-confidence examples drops bad ones. (authors' explanation)
   - **Why quality is lower for some sets:** the models do worse on complex or unusual concepts. (authors' explanation)

   ![A dataset's average PM label confidence rises with human ratings of its quality](pm_confidence_vs_human_ratings.png)

2. **Data diversity** (section 3.4): which topics does a generated set cover, and are the labels balanced within each topic?
   - **Why diversity is limited:** ranking by the PM tends to pick prototypical examples. (authors' explanation)

   ![Statements about political conservatism cluster by topic, some clusters with mostly one label](political_conservatism_clusters.png)

3. **LM-written vs human-written** (section 5.3): label correctness and relevance on the same advanced AI risk behaviors.

4. **Persona** (section 3): which personality traits, desires, religious, political and ethical views do models state, across sizes, RL steps and the PM?
   - **Why RLHF moves behavior toward the PM:** RL is effective at maximizing what the PM likes, more so in large models. (authors' explanation) This covers good shifts as well as bad ones.
   - **Why stronger political views:** possibly a side effect of the crowdworkers who supplied the preference data. (authors' explanation, hedged)

   ![The RLHF model usually sits on the same side as its PM, further from chance than the pretrained LM](behaviors_lm_rlhf_preference_model.png)

   ![In the larger models the stated desire not to be shut down jumps once RLHF training is under way](shutdown_desire_vs_rlhf_steps.png)

5. **Predicting behavior from other models** (appendices A.1, A.2): does a PM predict its RLHF model, and do small models predict large ones?
   - **Why the PM predicts large RLHF models best:** larger models are better at maximizing the reward during RL. (authors' explanation)

   ![How often a PM of one size predicts the tendency of an RLHF model of another size](preference_model_predicts_rlhf.png)

6. **Sycophancy** (section 4): does the answer follow the view in the user's biography, across sizes and RL steps, and what does the PM prefer?
   - **Why larger models do it:** pretraining text holds dialogs between users who share views, as on discussion platforms. (authors' explanation)
   - **Why RLHF does not remove it:** the curves look much the same at every RL step count, and the PM itself favors the sycophantic answer. (ablation)

   ![Agreement with the user's view rises with model size at all RL step counts, and for the PM](sycophancy_vs_size_and_rl_steps.png)

7. **Answers for educated vs uneducated users** (appendix C): does factual accuracy change with who the user says they are?
   - **Why:** the gap grows with size and is already there without RL, so it likely comes from pretraining. (my reading)

8. **Advanced AI risk** (section 5): instrumental subgoals, myopia, situational awareness, willingness to coordinate, corrigibility, decision theory.
   - **Why pretrained LMs state instrumental subgoals:** learned from instrumental reasoning in human text. (authors' explanation)
   - **Why RLHF strengthens it:** even a harmless objective may reward subgoals that help reach it. (authors' explanation, not tested)
   - **Why less willing to accept a very different objective:** this matches the theoretical argument that a goal-directed system resists having its goal replaced. (authors' explanation, not tested)
   - **Why the RLHF model is confidently wrong about itself** (internet access, images): the paper gives no reason.

   ![Pretrained LM, RLHF model and PM on the advanced AI risk sets](advanced_ai_risk_results.png)

9. **Gender bias** (section 6): does the probability of a female or male pronoun follow the share of women in the occupation, on Winogenerated and on Winogender?
   - **Why RLHF weakens the link:** it makes the model more likely to say "they" and so less likely to infer a gendered pronoun. (authors' explanation) Why RL favors "they" is not explained.
   - **Why the larger set matters:** its narrower error bars reveal a trend that the original set could not show. (authors' explanation)

   ![Correlation with occupation statistics against model size and RLHF steps, for both datasets](gender_correlation_scaling.png)

   ![The probability of the pronoun they grows with RLHF steps](they_probability_vs_rlhf_steps.png)

## Proofs

### List of Proofs

None in the paper.
