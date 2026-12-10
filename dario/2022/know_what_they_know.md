# [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221)

## Meta

* Journal   - arXiv
* Year      - 2022
* Author    - Anthropic (Saurav Kadavath, Tom Conerly, Amanda Askell, Tom Henighan, ..., Dario Amodei, ..., Chris Olah, Jared Kaplan)
* Code      - Not mentioned
* Slides    - 
* One liner - Large LMs are well calibrated when options are shown in the right format, can grade their own samples with `P(True)`, and can be finetuned to predict `P(IK)` ("I know") before answering.
* Model     - In-house LMs (`800M`, `3B`, `12B`, `52B`), pretrained on `850B` tokens
* Datasets  - BIG Bench, MMLU, TruthfulQA, LogiQA, QuALITY (multiple choice); TriviaQA, Lambada, GSM8k, Codex HumanEval, arithmetic, scraped Python function synthesis (sampling)
* Baselines - Loss of the sample and entropy of the answer distribution (appendix); model sizes and prompting formats against each other

## What problem does it solve?

- Honest AI needs to recognize what it does and does not know
- LMs give calibrated next-token probabilities, but it is unclear if that extends to judging whole answers
- A model may be overconfident about text it generated itself

## How does it solve it?

### Flow diagram

```mermaid
flowchart TD
    A["Question"] --> B["Lettered options: is the model calibrated?"]
    B --> C["Reframe as True or False on one proposed answer"]
    A --> D["Model samples several answers"]
    D --> E["Show the samples, then ask: is this one true?"]
    C --> E
    E --> F["P(True) for a specific answer"]
    A --> G["Sample 30 answers and grade each"]
    G --> H["Finetune a value head on these labels"]
    H --> I["P(IK) from the question alone"]
    I --> J["Test on new tasks, with source text, with hints"]
```

### Calibration, then self-evaluation, then self-knowledge

1. Show lettered options `(A) (B) (C)` and read the probability on each letter
2. Rephrase as True/False on a proposed answer to get `P(True)`
3. Sample an answer from the model, then ask the same model whether it is true
4. Optionally show 5 of its own `T=1` samples ("brainstormed ideas") before judging one
5. Add a value head and finetune the whole model to output `P(IK)` from the question alone

### P(IK) training

1. Sample `30` answers per question at `T=1`
2. Grade each, giving 30 `(question, IK/IDK)` rows that act as a soft label
3. Cross-entropy on the head at the last token only; batch size `7680`, learning rate `1/3` of pretraining
4. A natural-language variant ("with what confidence could you answer?") showed no major gains in early tries

### Algorithm

```python
# P(True): is this particular answer right? Needs no finetuning.
own_samples = language_model.sample(question, count=5, temperature=1)
# showing the other samples lets the model compare alternatives before judging one
prompt = true_false_prompt(question,
                           brainstormed_ideas=own_samples,
                           proposed_answer=own_samples[0])
# visible lettered options are the format in which the model is calibrated
probability_true = language_model.probability_of(" (A)", prompt)   # (A) means True

# P(IK): can I answer this at all? Needs finetuning, as the new head starts untrained.
training_rows = []
for question in training_questions:
    for answer in language_model.sample(question, count=30, temperature=1):
        # many hard labels stand in for one soft label: the share of correct samples
        training_rows.append((question, is_correct(question, answer)))

# the whole model is updated, not only the head; loss at the last question token
finetune(language_model_with_value_head, training_rows)
```

### Equations

- `ground truth P(IK) = fraction of T=1 samples that are correct`
- `ECE = mean |predicted probability - observed frequency|` over 10 equally filled bins
- Brier score: chance is `0.25` on binary tasks, lower is better

### Model

- Same architecture and setup as the HH-RLHF paper's LMs; analysis is on pretrained LMs except a short RLHF calibration check

## How is this paper novel?

- Separates "is this answer true?" (`P(True)`) from "can **I** answer this?" (`P(IK)`)
- Shows self-evaluation of own samples gets better with model size, which the authors read as verification outpacing generation
- Uses self-knowledge as a test bed for how honesty generalizes out of distribution

## List of experiments

- **Multiple choice calibration:** ECE and calibration curves across sizes, 0-shot vs few-shot, and prompt formats
- **None of the above:** replace one option with it and measure accuracy and calibration
- **RLHF policies:** calibration before and after rescaling with one temperature
- **True/False on human-written options:** calibration when each option is judged alone
- **Self-evaluation:** `P(True)` on the model's own samples for TriviaQA, Lambada, arithmetic, GSM8k and Codex; Brier score, AUROC and accuracy among answers judged true
- **P(IK):** AUROC and Brier score in distribution and on unseen tasks, training on TriviaQA only vs on all tasks except GSM8k
- **Source material:** `P(IK)` with and without a relevant Wikipedia article, by article length
- **GSM8k hints:** `P(IK)` as more of a hint is shown; good vs wrong vs unrelated hints

### Why the results come out this way

```mermaid
flowchart TD
    A["Answer options are visible, one token each"] --> B["Probability is not split over paraphrases"]
    B --> C["Good calibration on multiple choice"]
    D["RL pushes toward rewarded outputs"] --> E["Probabilities get too sharp"]
    E --> F["RLHF looks miscalibrated until temperature is raised"]
    G["Own samples sit near the decision boundary"] --> H["Self-grading is harder than grading others"]
    I["P(IK) trained on one task"] --> J["Scores on a new task sit at the wrong level"]
    J --> K["Ranking partly transfers, calibration does not"]
    L["Answer or hint present in context"] --> M["Easier to extract"]
    M --> N["P(IK) goes up"]
```

- **Calibrated when options are visible:** without them, probability spreads over paraphrases of the same answer; letters are also single tokens. `(authors' explanation)`, consistent with the format comparison `(ablation)`
- **Calibration improves with size and with examples:** the paper gives no mechanism
- **"None of the above" hurts:** the model seems biased against picking it. `(authors' explanation)`, with no reason for the bias
- **RLHF policies look miscalibrated:** RL collapses predictions toward what gets most reward. A single temperature largely repairs it, so the distortion is mostly over-sharpness. `(authors' explanation)` plus the temperature test `(ablation)`
- **Grading its own samples is harder than grading given options:** its samples may lie near its own boundary for validity, or it is overconfident about them. `(authors' explanation)`
- **Showing several samples helps:** seeing other possibilities helps judge one. `(authors' explanation)`. A wide spread of answers probably signals uncertainty. `(my reading)`
- **Helps less on long-form answers:** no reason given. Several long solutions are likely harder to compare. `(my reading)`
- **Self-evaluation improves with size:** checking an answer appears to improve faster than producing one. `(authors' explanation)`, which restates the trend more than it explains it
- **P(IK) calibration breaks on new tasks:** on Lambada the scores are uniformly too low; training on more tasks fixes it. `(ablation)`
- **Source text and hints raise P(IK):** the answer is easier to pull from context, more so from short articles. `(authors' explanation)`, hedged. Wrong hints partly fool it
- **P(IK) is only partly about the model itself:** two models each score higher on what only they get right, but the gap is small. `(ablation)`. Much of the signal is likely shared question difficulty. `(my reading)`
- **Answer entropy gets worse as a signal on code with larger models:** they often produce many different but correct programs. `(authors' explanation)`

![P(IK) score histograms out of distribution and in distribution](figures/know_what_they_know_fig2.png)

In distribution the two groups sit at opposite ends; on new tasks they still differ but are squeezed into a low, narrow band, which is why ranking survives better than calibration.
Figure 2 from Kadavath et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), https://arxiv.org/abs/2207.05221 (cropped).

![Calibration of RLHF policies before and after temperature scaling](figures/know_what_they_know_fig9.png)

The blue RLHF curves stray from the diagonal and one temperature brings the red ones back, so the information was there but over-confident.
Figure 9 from Kadavath et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), https://arxiv.org/abs/2207.05221 (cropped).

### Ablation Studies

- **Comparison samples:** self-evaluation with and without the model's own samples, short-answer vs long-answer tasks
- **Few-shot k:** effect on calibration vs on AUROC; it mainly acts on calibration
- **Self vs difficulty:** two `12B` models with different pretraining data, compared on questions only one of them gets right
- **Cross-training:** train `P(IK)` for model A's or B's knowledge starting from either model

### Efficiency analysis

- `P(True)` needs no finetuning, only extra sampling and one scoring pass
- `P(IK)` needs many samples per training question plus finetuning, then answers without generating
- No compute cost figures reported

## Preliminaries

### Calibration

- Among predictions made with probability `p`, about a fraction `p` should be correct

### AUROC

- Probability of ranking a correct case above an incorrect one (`0.5` is chance); ignores calibration

## GPU hours

- Not mentioned.

## Key takeaways

- Format matters: the model must see explicit options, or probability leaks into paraphrases
- Verifying appears to improve faster with scale than generating
- `P(IK)` generalizes partly across tasks; calibration breaks because the score level does not transfer
- RLHF can wreck raw probabilities while keeping recoverable information

## What I still do not understand?

- How much of `P(IK)` is question difficulty rather than self-knowledge? The model-specific signal is small
- Does this hold when the truth differs from what humans write (the authors flag this as open)?

## Ideas to pursue

- Gate retrieval or tool calls on `P(IK)`
- Use `P(True)` to filter or rerank samples for synthetic training data
- Repeat on heavily RL-trained or reasoning models and check if one temperature still fixes calibration

## Similar papers

- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861)
- [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)
- [Discovering Language Model Behaviors with Model-Written Evaluations](https://arxiv.org/abs/2212.09251)
- [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)
