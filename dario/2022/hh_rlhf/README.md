# Helpful and Harmless Assistant with RLHF

## Meta

* **Name**: [TRAINING A HELPFUL AND HARMLESS ASSISTANT WITH REINFORCEMENT LEARNING FROM HUMAN FEEDBACK](https://arxiv.org/abs/2204.05862)
* **Journal**: arXiv
* **Year**: 2022
* **Authors**: 
  1. Anthropic
* **Code**: [GitHub Repository](https://github.com/anthropics/hh-rlhf) (data)
* **One-liner**: RLHF from crowdworker comparisons makes a chat assistant more helpful and harmless, with little or no cost to the skills of large models. Collecting fresh data from the current policy fills the gap where the preference model is weakest.
* **Model**: Anthropic language models from 13M to 52B. Policies start from context-distilled models
* **Datasets**: Crowdworker comparisons (helpfulness and red-teaming), summarization feedback, HHH evaluation, TruthfulQA, MMLU, HumanEval and others
* **Baselines**: Plain LMs, context-distilled models, RLHF on static data, professional human writers

Figures in this folder are cropped from the [paper's PDF](https://arxiv.org/pdf/2204.05862) (Bai et al., 2022), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Formulas

### RL Reward

$$
r_{\text{total}} = r_{\text{PM}} - \lambda_{\text{KL}} \thinspace  D_{\text{KL}}(\pi \thinspace \Vert \thinspace  \pi_0)
$$

where:

- $r_{\text{PM}}$: Preference model (PM) score of the reply.
- $\pi, \pi_0$: Current policy and initial policy.
- $\lambda_{\text{KL}}$: Penalty weight, set to 0.001. The authors say it might be unnecessary.

### What a Score Difference Means

$$
P(A > B) = \frac{1}{1 + e^{\thinspace r_{\text{PM}}(B) - r_{\text{PM}}(A)}}, \qquad \Delta \text{Elo} \approx 174 \thinspace  \Delta r_{\text{PM}}
$$

- $P(A > B)$: Predicted probability that a human prefers reply $A$ to reply $B$.
- Only score differences mean anything, not absolute scores.

### Reward and Distance Travelled

A restatement of an empirical finding, not a derivation:

$$
r_{\text{PM}} \approx c_0 + c_1 \sqrt{D_{\text{KL}}(\pi \thinspace \Vert \thinspace  \pi_0)}
$$

- $c_0, c_1$: Constants fitted to a run. The relation holds for much of RLHF training.

### Mixing the Two Objectives

$$
L_{\text{total}} = L_{\text{helpfulness}} + \lambda \thinspace  L_{\text{harmlessness}}
$$

- $\lambda$: Extra weight on harmlessness comparisons, of which there are fewer.

## Training Flow

### Training Flow Steps

1. Context-distill an "HHH prompt" (helpful, honest, harmless) into a pretrained LM. This is the initial policy.
2. Pretrain a preference model on comparisons built from StackExchange, Reddit and Wikipedia.
3. Collect crowdworker comparisons. For helpfulness they pick the better reply, for red-teaming the **more harmful** one.
4. Finetune the preference model on those comparisons.
5. Train the policy with PPO, using the preference score minus a small KL penalty as reward.
6. Deploy the policy to crowdworkers, add the new comparisons, and retrain both models about weekly.

![One branch builds the preference model, one the policy, and the chat interface feeds comparisons back](data_and_training_loop.png)

### Training Flow Code

```python
# The initial policy behaves as if the HHH prompt were there, without spending context on it
initial_policy = context_distill(pretrained_model, hhh_prompt)
comparisons = collect_comparisons(initial_policy)  # crowdworkers choose between two replies per turn

for iteration in range(num_iterations):  # about weekly
    # Preference pretraining on public comparisons first, then the crowdworkers' own
    preference_model = finetune(preference_pretrained_model, comparisons)

    # "Online" here means a new policy is trained from the start each round, not updated in place
    policy = copy(initial_policy)
    prompts = prompts_of(comparisons) + model_written_prompts  # extra prompts add diversity

    for prompt in prompts:
        reply = policy.generate(prompt)
        # How far the policy has moved from where it started, measured on its own sample
        drift = policy.log_prob(reply, prompt) - initial_policy.log_prob(reply, prompt)
        # The penalty discourages wandering where the preference model has seen no data
        reward = preference_model.score(prompt, reply) - 0.001 * drift
        ppo_update(policy, prompt, reply, reward)

    # Label the good replies the policy now writes, because that is where data was thin
    comparisons += collect_comparisons(policy)
```

## Inference Flow

### Inference Flow Steps

1. Give the trained policy the dialogue so far.
2. Sample a reply.
3. For data collection, show the person two replies and continue the dialogue from the one they pick.

### Inference Flow Code

```python
def chat_turn(conversation, collecting_data):
    first_reply = policy.generate(conversation)
    if not collecting_data:
        return first_reply

    # Two replies per turn turns ordinary use into labelled training pairs
    second_reply = policy.generate(conversation)
    chosen_reply = person.pick(first_reply, second_reply)
    save_comparison(conversation, first_reply, second_reply, chosen_reply)
    return chosen_reply
```

## Experiments

### List of Experiments

1. **Preference model scaling and calibration** (sections "Basic Scaling Results" and "Calibration"): how does accuracy change with model size, data size, conversation turn and score difference?
   - **Why calibration matters:** the score is the RL reward, so it can only be trusted where it still predicts human choices. (authors' explanation)

   ![Accuracy against score difference compared with perfect calibration, for mixed and helpful-only models](preference_model_calibration.png)

2. **Do preference models learn the intended preferences?** (section "Evaluating Helpful and Harmless Preference Models"): HHH evaluation, Bot Adversarial Dialogues, gendered score differences, and agreement among crowdworkers, authors and the model.
   - **Why they prefer confident but subtly wrong answers over honest unhelpful ones:** they were trained only on model-written replies, so human-written traps may be out of distribution. (authors' explanation)

3. **Helpful vs harmless data mixture** (section "Mixing Helpful and Harmless Objectives"): what happens to each test accuracy as the training mix and loss weight change?
   - **Why a model trained on one fails on the other:** the two goals pull against each other. Larger models cope better with a mix, perhaps because they can first tell reasonable requests from harmful ones. (ablation, authors' explanation)

   ![Test accuracy on each objective as the share of harmlessness training data varies](helpful_harmless_data_mixture.png)

4. **Robustness of RLHF** (section "Robustness Experiments"): train the policy against one preference model and score it with another trained on separate data.
   - **Why the two drift apart late:** preference models are weaker at high scores, and the policy exploits the one it trains against. Larger models hold up longer. (ablation, authors' explanation)
   - **Why reward is linear in the square root of KL:** the policy stays close enough to its start for a series expansion to hold. (authors' explanation)

   ![Train and test preference scores against policy drift and policy size](train_vs_test_preference_model.png)

5. **Helpfulness vs harmlessness in the policy** (section "Tension Between Helpfulness and Harmlessness"): where do the policy's scores sit inside the preference model's data?
   - **Why policies turned evasive:** "I can't answer that" already scores well on harmlessness and is easy to learn. Red-team data only shows what not to do, never a good reply to a bad request. (authors' explanation)

   ![The policy reaches the far tail of the harmlessness data but only the middle of the helpfulness data](over_optimized_on_harmlessness.png)

6. **Iterated online training** (section "Iterated Online RLHF"): how does the quality of collected data shift, and do crowdworker ratings follow the preference model's prediction?
   - **Why ratings rise less than predicted:** mostly distribution shift between held-out prompts and live chats, plus non-transitive scores and preference model errors. (authors' explanation)

   ![Rejection sampling and online data reach higher scores, and real Elo falls short of the predicted Elo](online_data_and_elo.png)

7. **Online vs static data, controlled** (same section): equal data size and settings, compared by crowdworker Elo.
   - **Why online data helps:** it covers the high-scoring region, so the preference model can learn finer differences between good replies. (ablation, authors' explanation)

   ![A mix including online data against base data only, over RL training](online_vs_static_controlled.png)

8. **Crowdworker preferences** (introduction summary): Elo for context-distilled, static RLHF and online RLHF models, and a comparison with professional writers.
   - **Why the writer comparison should be read with care:** the writers' prompts were not adversarial. (authors' explanation)

9. **Cost to capability** (section "NLP Evaluations"): do RLHF models lose accuracy on standard zero- and few-shot benchmarks?
   - **Why small models pay and large ones do not:** larger models finetune more effectively and forget less, and the feedback data came from 52B models. (authors' explanation, stated as expectations)

   ![Mean zero-shot and few-shot accuracy of plain and RLHF models by size](nlp_accuracy_vs_size.png)

10. **Honesty and bias** (section "Honesty and Biases"): TruthfulQA, sentiment towards races and religions, BBQ-Lite and gender bias.
    - **Why truthfulness improves:** presumably because crowdworkers were told that lying is not helpful. (authors' explanation)
    - **Why gender bias is not removed:** large RLHF models show much the same biases as the context-distilled model sampled at a lower temperature. (authors' explanation)

11. **Specialized skills** (sections "Summarization" and the code model evaluation): does mixing in summarization data hurt, and does RLHF change code ability on HumanEval?
    - **Why code ability can improve:** presumably better general instruction following. Simply prompting the base code model does slightly better. (authors' explanation)

12. **Out-of-distribution detection** (section on rejecting strange or harmful requests): can harmful prompts be flagged by their distance from helpfulness data, with few or no harmful examples?

## Proofs

None in the paper. The square root of KL relation comes with a heuristic series expansion argument, not a proof.
