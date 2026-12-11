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

1. Preference model scaling and calibration (Basic Scaling Results, Calibration)
2. Whether preference models learn the intended preferences
3. Helpful vs harmless data mixture (Mixing the Two Objectives)
4. Robustness of RLHF (Robustness Experiments)
5. Tension between helpfulness and harmlessness
6. Iterated online RLHF
7. Online vs static data, controlled
8. Crowdworker Elo across policies and professional writers
9. Effect on NLP benchmarks (NLP Evaluations)
10. Honesty and bias (Honesty and Biases)
11. Summarization and code abilities
12. Out-of-distribution detection of harmful requests

## Proofs

None in the paper. The square root of KL relation comes with a heuristic series expansion argument, not a proof.
