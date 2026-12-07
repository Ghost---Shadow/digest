# [US20260161893A1: Adapting outputs of generative models](https://patents.google.com/patent/US20260161893A1/en)

## Meta

* Patent    - US20260161893A1 (Published Application; pending in Google Patents)
* Year      - 2026 (Published Jun 11, 2026; Filed Dec 9, 2024)
* Assignee  - Google LLC
* Inventors - Florian Nils Hartmann, Matthew Sharifi
* One liner - Uses a second generative model to produce adaptation information for a provisional output from a first model, then feeds that information back to the first model to generate adapted output.
* Model     - First generative model + second generative model that generates adaptation information
* Datasets  - User input, provisional generated output, and adaptation instructions or criteria
* Baselines - Single-model generation without a separate adaptation pass

## What problem does it solve?

- A first model may produce a provisional response that needs a specific change, such as adapting wording or content to a user's request
- Asking one model to both produce the initial output and determine how to adapt it can conflate generation with the separate task of proposing the adaptation

## How does it solve it?

### Claimed two-model adaptation flow

1. Provide input to a **first generative model** and receive provisional output
2. Determine that the provisional output includes an instruction to adapt at least part of it
3. Send the relevant portion of the provisional output to a **second generative model**
4. Have the second model generate information describing how to adapt the provisional output
5. Provide that adaptation information to the first model and receive adapted output

### Algorithm (conceptual model-mediated revision)

```python
provisional = first_model.generate(user_input)

if requests_adaptation(provisional):
    adaptation = second_model.propose_adaptation(provisional)
    final_output = first_model.adapt(provisional, adaptation)
else:
    final_output = provisional

return final_output
```

### Model

- Two generative models with separate roles: one supplies adaptation information, while the other generates the original and adapted content

## How is this patent novel?

- Separates the generation of adaptation guidance from the application of that guidance to the initial output
- The models may execute on different devices or on the same device, according to the disclosed embodiments

## List of experiments / claimed validation

- The published application describes system and method embodiments for adapting provisional generative output; no standard benchmark results are reported in the patent summary

### Ablation Studies

- Not reported in the public patent summary

### Efficiency analysis

- Adds a second-model pass when adaptation is requested; no quantitative latency or quality comparison is reported in the patent summary

## Preliminaries

### Output revision vs. recursive self-improvement

- This is a per-output revision pathway. The disclosed flow adapts generated content; it does not describe updating model weights, training data, or the model's future capabilities from the revision

### Model role separation

- One model proposes adaptation information and another applies it, creating an explicit interface between critique/guidance and revision

## GPU hours

- Not mentioned in the patent disclosure.

## Key takeaways

- Google's June 2026 application (`US20260161893A1`) describes a simple two-model critique-and-revision pattern for generated content
- The separation of proposer and editor roles is relevant to agent design, while the patent itself does not claim a persistent self-improvement loop

## What I still do not understand?

## Ideas to pursue

- Compare separate-model adaptation guidance with same-model self-critique, measuring whether the second model produces edits that improve task success without introducing factual drift

## Similar papers & patents

- [US20260161265A1: Agent control using vision and language models](https://patents.google.com/patent/US20260161265A1/en)
- [US20260017525A1: Validating Autonomous Artificial Intelligence Agents Using Generative AI](https://patents.google.com/patent/US20260017525A1/en)
- [US12641043B2: Automating task generation and execution using autonomous agents](https://patents.google.com/patent/US12641043B2/en)
