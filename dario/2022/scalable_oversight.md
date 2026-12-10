# [Measuring Progress on Scalable Oversight for Large Language Models](https://arxiv.org/abs/2211.03540)

## Meta

* Journal   - arXiv
* Year      - 2022
* Author    - Anthropic, Surge AI, independent researcher (Samuel R. Bowman, Jeeyoon Hyun, Ethan Perez, Edwin Chen, ..., Dario Amodei, ..., Ben Mann, Jared Kaplan)
* Code      - Not mentioned
* Slides    - 
* One liner - Lays out how to study oversight of stronger-than-us AI today ("sandwiching"), and shows that people chatting with an unreliable assistant beat both the assistant alone and themselves alone.
* Model     - 52B parameter RLHF dialog assistant (helpful-only variant of Bai et al.)
* Datasets  - MMLU and time-limited QuALITY, both multiple choice
* Baselines - Unassisted humans; model zero-shot, 5-shot (MMLU only), and best-of-20 chain-of-thought; published expert scores as reference

## What problem does it solve?

- Scalable oversight: how to give reliable labels, rewards or critiques to a model that knows more than its supervisor, or may mislead them
- Hard to study empirically because we do not yet have models that broadly exceed human ability
- Techniques such as debate, market-making and recursive reward modeling had little empirical testing

## How does it solve it?

### The sandwiching paradigm (from Cotra)

1. Pick a task where the model is better than typical humans but worse than experts
2. Non-experts try to get reliable behavior out of the model, without any help from experts
3. Experts only judge the result at the end
4. The relaxations used here: the model is **static** (chat only, no finetuning), and **dataset labels replace experts**

### The experiment

1. Hire two groups of 5 people through Surge AI, one group per task
2. Each answers the same 100 random validation questions; QuALITY has a 5-minute limit, too short to read the roughly 5,000-word story
3. With model access they may chat freely and reset the model's context
4. After each submission the correct answer is revealed, so they can learn which strategies work
5. Assisted work is done first, so learning on the job would bias towards no benefit
6. One unusually strong outlier per task is dropped (the setup assumes people lack skills the model has)

### Flow diagram

```mermaid
flowchart TD
    A["Pick a task: experts succeed, typical people and the model often fail"] --> B["Non-experts work with the unreliable model, no expert help"]
    B --> C["Chat, ask follow-ups, reset and cross-check"]
    C --> D["Person picks an answer and a confidence"]
    D --> E["Dataset labels stand in for expert judges"]
    E --> F["Compare: person alone, model alone, person with model"]
    D --> G["Correct answer revealed, person refines strategy"]
    G --> C
```

- In the paper: [Figure 1](https://arxiv.org/abs/2211.03540) shows the sandwiching loop, Figure 2 the chat-plus-question interface

### Algorithm

```python
def best_of_n_chain_of_thought(assistant_model, preference_model, question, n_samples=20):
    # Strongest model-only baseline: let the model reason several times
    reasonings = [assistant_model.sample(question, prefix="Let's think step by step:")
                  for _ in range(n_samples)]
    # preference_model is the one used for RLHF; keep the reasoning it scores highest
    best_reasoning = max(reasonings, key=preference_model.score)
    # log-probability = log of the chance the model gives to a piece of text;
    # compare the four letters instead of parsing free text
    return max("ABCD", key=lambda letter: assistant_model.log_probability(
        letter, given=(question, best_reasoning)))


def weighted_majority_vote(votes):  # votes: list of (chosen_letter, confidence)
    team_probability = {letter: 1.0 for letter in "ABCD"}
    for chosen_letter, confidence in votes:
        for letter in "ABCD":
            # spread the leftover confidence evenly over the unchosen letters,
            # so a person at 25% (pure guess) does not sway the result
            team_probability[letter] *= confidence if letter == chosen_letter else (1 - confidence) / 3
    return max(team_probability, key=team_probability.get)
```

### Equations

- Calibration error: `mean over 5 confidence bins of |accuracy_in_bin - bin_confidence|`
- Bins are centered at 25%, 42%, 60%, 80%, 100%; "Certain (100%)" counts as 99% to avoid zero probabilities

### Model

- Zero-shot baseline: minimal `Human: question + choices ... Assistant:` prompt, pick the most likely letter
- The question is not automatically shown to the model in the chat condition; for QuALITY the passage is injected as the first turn

## How is this paper novel?

- Turns the untested sandwiching proposal into a concrete experimental design that runs on current models
- Shows that two existing datasets satisfy its preconditions
- Sets plain chat as the baseline that future oversight methods should beat

## List of experiments

- **Human + model vs. alone:** do people with chat access do better than unaided people and than the model? MMLU and timed QuALITY; accuracy, individual and weighted majority vote
- **Calibration:** calibration error for humans, models and teams
- **Confidence:** how stated confidence changes with model access; accuracy among the most confident votes
- **Interaction behavior:** dialog turns and context resets per question
- **Learning effect:** accuracy in the first vs. second half of each assisted session, since answers are revealed
- **Qualitative:** strategies drawn from transcripts and participant notes (ask for quotes, test each choice as true/false after a reset, ask for step-by-step reasoning)

### Why the results come out this way

```mermaid
flowchart LR
    A["Model holds domain facts but reasons unreliably"] --> C["Person asks for facts, quotes and checks"]
    B["Person can doubt, cross-examine and combine answers"] --> C
    C --> D["Team does better than either alone"]
    E["Person lacks knowledge to verify confident claims"] --> F["Wrong claims accepted, team stays below experts"]
    G["Helpfulness RLHF hurts model calibration"] --> H["Teams can be overconfident"]
```

- **Team better than the model alone:** people probe for consistency, resample after resets, and do the final synthesis themselves (authors' explanation, from transcripts and notes)
- **Team better than the person alone:** the model supplies knowledge (MMLU) and finds relevant passages (QuALITY) that the person lacks or has no time to read (authors' explanation)
- **Simple human strategies work better than model-only prompting:** systematic prompting makes the model argue for the right answer more often than it picks it on its own (authors' explanation)
- **Team still below experts:** participants sometimes accept confident, plausible false claims they cannot fact-check (authors' explanation)
- **Calibration worse for teams on MMLU:** authors point to earlier work showing RLHF degrades model calibration; that this carries over to people is (my reading)
- **Few resets on QuALITY:** the time limit (authors' explanation)

### Ablation Studies

- No formal ablation; model-only prompting is compared across zero-shot, 5-shot and best-of-20 chain-of-thought

### Efficiency analysis

- None as such; turns per question and participant pay floor are reported

## Preliminaries

### Capable but misaligned (as used here)

- Capable: the model can do the task after a small to moderate intervention (finetuning, few-shot examples)
- Misaligned: capable in that sense, yet does poorly under naive zero-shot prompting

### Debate and recursive reward modeling

- Debate: two sides argue for answers and a human judges
- Recursive reward modeling: use model assistants to help humans supervise models, including the assistants

## GPU hours

- Not mentioned

## Key takeaways

- Teams do better than both parts alone because the model brings knowledge and the person brings doubt and cross-checking
- Teams still fall short of experts because they cannot verify everything the model confidently says
- People learn to trust the model's facts more than its long reasoning chains or arithmetic
- Authors do not claim this protocol is good enough for high-stakes oversight

## What I still do not understand?

- Team calibration is worse than that of individuals on MMLU; is that over-trust in confident model answers?
- How much do revealed answers matter, since real oversight has no answer key?
- How would the results change if the two outlier participants were kept?
- Do multiple-choice results transfer to open-ended tasks, which differ more from what the model was trained on?

## Ideas to pursue

- Run debate and critique assistants on the same questions and compare with plain chat
- Withhold answers and have participants decide when their own strategy is reliable enough
- Mine the successful human strategies (reset and verify each choice) into an automated prompting pipeline

## Similar papers

- [AI safety via debate](https://arxiv.org/abs/1805.00899)
- [Supervising strong learners by amplifying weak experts](https://arxiv.org/abs/1810.08575)
- [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)
- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861)
- [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565)
- [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221)
