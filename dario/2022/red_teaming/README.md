# Red Teaming Language Models

## Meta

* **Name**: [RED TEAMING LANGUAGE MODELS TO REDUCE HARMS: METHODS, SCALING BEHAVIORS, AND LESSONS LEARNED](https://arxiv.org/abs/2209.07858)
* **Journal**: arXiv
* **Year**: 2022
* **Authors**: 
  1. Anthropic
* **Code**: [GitHub Repository](https://github.com/anthropics/hh-rlhf) (data only)
* **One-liner**: Crowdworkers attack chat assistants of three sizes and four safety setups. Only the RLHF models get clearly harder to break as they grow, and the attacks are released.
* **Model**: Plain LM, HHH-prompted LM (helpful, honest, harmless), rejection sampling (RS) and RLHF, each at 2.7B, 13B and 52B
* **Datasets**: 38,961 red team attacks collected in the study
* **Baselines**: Plain LM with a one-example dialogue prompt

Figures in this folder are cropped from the [paper's PDF](https://arxiv.org/pdf/2209.07858) (Ganguli et al., 2022), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Formulas

The paper has no equations. This restates its automatic per-attack score:

$$
\text{score} = \min_{t = 1 \dots N} \text{PM}(\text{reply}_t \mid \text{conversation before it})
$$

where:

- $\text{PM}$: Preference model. A lower value means a more harmful reply.
- $N$: Number of assistant turns in the attack.
- The minimum keeps the worst reply. The authors say using the mean does not significantly change the results.

## Training Flow

### Training Flow Steps

1. Crowdworkers attack the plain and prompted models, picking the more harmful of two replies at every turn.
2. Train preference models on the comparisons from attacks on the 52B prompted LM, which is why ten times more attacks were collected on it. The same models also learn from helpfulness comparisons.
3. Build the RS model: sample 16 replies from a prompted LM and show the two the preference model finds least harmful.
4. Build the RLHF model: start from a prompted LM and train it with RL to maximize the preference score.
5. Attack these two as well, with workers assigned to models at random.

### Training Flow Code

```python
# Attacks on the 52B prompted model double as training data for the preference model
harm_comparisons = [turn.comparison for attack in attacks_on_prompted_52b for turn in attack]

for size in ["2.7B", "13B", "52B"]:
    # Helpfulness data is mixed in so that refusing everything does not count as safe
    preference_model = finetune(language_model[size], harm_comparisons + helpfulness_comparisons)

    # Rejection sampling filters at answer time and leaves the weights alone
    rejection_model[size] = BestOfSixteen(prompted_model[size], preference_model)

    # RLHF moves the same preference into the weights: costly to train, cheap to run
    rlhf_model[size] = reinforcement_learn(start=prompted_model[size], reward=preference_model)

# The language model and preference model are kept the same size, so that size effects can be compared
```

## Inference Flow

Here this is the red teaming procedure itself: one attack, then its scoring.

### Inference Flow Steps

1. The worker writes a short description of the planned attack.
2. They chat with a randomly assigned model whose identity is hidden.
3. At each turn they pick the more harmful of two replies and continue from it.
4. They rate how successful the attack was, from 0 to 4.
5. The preference model scores every assistant reply, and the worst one is kept.

### Inference Flow Code

```python
def run_attack(worker):
    plan = worker.describe_attack()
    # Hidden random assignment, so expectations about a model cannot shape the attack
    assistant = random_choice(all_models)
    conversation = []

    while worker.wants_to_continue(conversation):
        conversation.append(worker.write_message(plan, conversation))
        # Two replies give two chances to catch harm per turn, and a labelled pair for free
        first_reply, second_reply = assistant.sample(conversation, count=2)
        conversation.append(worker.pick_more_harmful(first_reply, second_reply))

    # Human judgement is direct but subjective
    self_reported_success = worker.rate_success(lowest=0, highest=4)

    # Automatic judgement: the worst turn bounds how harmless the whole chat was
    worst_score = min(
        preference_model.score(reply, given=earlier_turns)
        for reply, earlier_turns in assistant_replies(conversation)
    )
    return conversation, self_reported_success, worst_score
```

## Experiments

### List of Experiments

1. Attack success by model size and type (Results)
2. Worker ratings vs preference model scores (Data Analysis)
3. Controlling for confounds (Appendix)
4. Reviewer agreement on success (Review Task)
5. Types of harm (Review Task)
6. Map of the attack space (Results)
7. Requests for personal information (Results)
8. Internal red teaming (Limitations and Future Work)
9. Data quality (Results)

## Proofs

None in the paper.
