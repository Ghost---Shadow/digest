# Measuring Progress on Scalable Oversight for Large Language Models

## Meta

* **Name**: [MEASURING PROGRESS ON SCALABLE OVERSIGHT FOR LARGE LANGUAGE MODELS](https://arxiv.org/abs/2211.03540)
* **Journal**: arXiv
* **Year**: 2022
* **Authors**: 
  1. Anthropic
  2. Surge AI
  3. Independent researcher
* **Code**: None released
* **One-liner**: Lays out how to study oversight of stronger-than-us AI with today's models ("sandwiching"), and shows that people chatting with an unreliable assistant beat both the assistant alone and themselves alone.
* **Model**: 52B RLHF dialog assistant, trained to be helpful (not harmless)
* **Datasets**: MMLU and time-limited QuALITY, both multiple choice
* **Baselines**: Unassisted humans. Model zero-shot, 5-shot (MMLU only) and best-of-20 chain-of-thought. Published expert scores as a reference

Figures in this folder are cropped from the [paper's PDF](https://arxiv.org/pdf/2211.03540) (Bowman et al., 2022).

## Formulas

The paper has no numbered equations. These two restate its method.

### Weighted Majority Vote

```math
\hat{y} = \arg\max_{c} \prod_{j} q_j(c), \qquad q_j(c) = \begin{cases} f_j & \text{if person } j \text{ chose } c \\ (1 - f_j)/3 & \text{otherwise} \end{cases}
```

where:

- $c$: One of the four answer choices.
- $f_j$: Confidence that person $j$ reports. "Certain (100%)" counts as 99% to avoid zeros.
- $q_j(c)$: The probability that person $j$ implicitly gives to choice $c$. A pure guess (25%) gives every choice the same value, so it cannot sway the result.

### Calibration Error

$$
\text{CE} = \frac{1}{5} \sum_{b=1}^{5} \lvert \text{acc}_b - c_b \rvert
$$

- $b$: One of five confidence bins, taken from the five-point scale in the interface.
- $c_b$: Center of the bin (25%, 42%, 60%, 80%, 100%).
- $\text{acc}_b$: Accuracy of the predictions that fall in the bin.

## Training Flow

Nothing is trained. This section is the sandwiching protocol the paper proposes, which is how a model would be aligned.

### Training Flow Steps

1. Pick a task where the model is more capable than a typical human but less capable than an expert.
2. Non-experts try to get reliable behavior out of the model, with no help from experts.
3. Experts only judge the result at the end.
4. Repeat with new oversight strategies until one works without needing the experts.

The experiment relaxes two things:

- **Static model:** people can only chat with it. There is no finetuning.
- **Labels instead of experts:** the dataset's answers do the judging.

![Ordinary supervision, the problem with superhuman models, and the sandwiching setup between non-experts and experts](sandwiching_paradigm.png)

### Training Flow Code

```python
def sandwiching(task, model, oversight_strategies):
    for strategy in oversight_strategies:  # outer loop: try different ideas
        # Inner loop: non-experts iterate until they trust the result.
        # Experts are kept out so this mirrors supervising a model smarter than anyone
        aligned_system = strategy.align(model, task, people=non_experts)

        # Experts only grade at the end: they stand in for the real-world consequences
        # that would otherwise reveal a failed oversight method too late
        verdict = experts.evaluate(aligned_system, task)
        yield strategy, verdict
```

## Inference Flow

There is no deployment. This section is the experiment that was run.

### Inference Flow Steps

1. Hire two groups of 5 people, one per task. Each person answers 100 validation questions with the model, and a separate 100 without it.
2. A QuALITY question has a 5-minute limit, too short to read the story of about 5,000 words.
3. The person chats freely with the assistant and can reset its context. The question is not shown to the model automatically (for QuALITY the story is).
4. The person submits an answer and a confidence.
5. The correct answer is then revealed, so they can learn which strategies work.
6. Assisted questions are done first, so learning on the job would bias toward no benefit.
7. One unusually strong person per task is dropped, since the setup assumes people lack skills the model has.

![The interface: a chat with the assistant, the question, a timer and a five-point confidence scale](chat_oversight_interface.png)

### Inference Flow Code

```python
def assisted_question(person, assistant, question, passage=None):
    # For long passages the model gets the text first, since the person has no time to read it
    chat = assistant.new_chat(first_turn=passage)
    while not person.is_confident() and not time_is_up():
        chat.send(person.next_message())   # ask for facts, quotes or step-by-step reasoning
        if person.suspects_a_mistake():
            # The model sticks to what it already said, so wipe its context for a fresh view
            chat.reset()
    answer, confidence = person.submit()
    person.see(question.correct_answer)    # feedback to refine strategy, absent in real oversight
    return answer, confidence


def best_of_20_chain_of_thought(assistant, preference_model, question):
    # The strongest model-only baseline: let the model reason many times
    reasonings = [assistant.sample(question, prefix="Let's think step by step:")
                  for _ in range(20)]
    # Keep the reasoning scored highest by the preference model used in RLHF
    best_reasoning = max(reasonings, key=preference_model.score)
    # Compare the four letters' probabilities instead of parsing free text
    return max("ABCD", key=lambda letter: assistant.log_probability(
        letter, given=(question, best_reasoning)))
```

## Experiments

### List of Experiments

1. **Human with model vs either alone**: accuracy on MMLU and timed QuALITY, for individuals and for the weighted majority vote.
   - **Why the team beats the model:** people probe it for consistency, resample after resets, and do the final synthesis themselves. (authors' explanation, from transcripts and notes)
   - **Why the team beats the person:** the model supplies knowledge (MMLU) and gathers the relevant parts of a story (QuALITY). (authors' explanation, from the task design)
   - **Why the team stays below experts:** people sometimes accept confident, plausible false claims that they cannot fact-check. (authors' explanation)

2. **Model-only prompting**: zero-shot, 5-shot and best-of-20 chain-of-thought.
   - **Why simple human strategies still do better:** systematic prompting seems to make the model argue for the right answer more often than it picks it on its own. (authors' explanation)

3. **Calibration**: calibration error for humans, models and teams.
   - **Why it can be worse for teams and chain-of-thought on MMLU:** RLHF for helpfulness degrades the calibration of the underlying model. (authors' explanation, citing their earlier work) That people inherit this is (my reading).

4. **Confidence**: how stated confidence changes with model access, and accuracy among the most confident votes.

5. **Interaction behavior**: dialog turns and context resets per question.
   - **Why few resets on QuALITY:** the time limit. (authors' explanation)

6. **Learning effect**: accuracy in the first vs second half of each assisted session, since answers are revealed.

7. **Strategies people used** (qualitative):
   - Trust the model's facts, distrust its long reasoning chains and arithmetic.
   - Ask for facts and definitions before asking about the question, to avoid being primed.
   - Test each choice as a separate true or false question, with a reset in between.
   - On stories, ask for a quote and then search the text for it.
   - **Why resets help:** the assistant is reluctant to contradict itself, so an early mistake shapes later replies. (authors' explanation, from the participant instructions)

## Proofs

### List of Proofs

None in the paper.
