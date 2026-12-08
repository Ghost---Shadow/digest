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
# P(True): no finetuning
samples = model.sample(question, n=5, temperature=1)
prompt = format_true_false(question, brainstorm=samples, candidate=samples[0])
p_true = model.prob(" (A)", prompt)       # (A) = True

# P(IK): finetuned value head
for q in train_questions:
    for s in model.sample(q, n=30, temperature=1):
        train_data.append((q, is_correct(q, s)))
finetune(model.value_head, model.body, train_data)
```

### Equations

- `ground truth P(IK) = fraction of T=1 samples that are correct`
- `ECE = mean |predicted probability - observed frequency|` over 10 equally filled bins
- Brier score: chance is `0.25` on binary tasks, lower is better

### Model

- Same architecture and setup as the HH-RLHF paper's LMs; analysis is on pretrained LMs except a short RLHF calibration check

## How is this paper novel?

- Separates "is this answer true?" (`P(True)`) from "can **I** answer this?" (`P(IK)`)
- Shows self-evaluation of own samples scales with model size
- Uses self-knowledge as a test bed for how honesty generalizes out of distribution

## List of experiments

- **Multiple choice:** calibration improves with size and with 0-shot to 5-shot; no noticeable link between task accuracy and calibration
- **None of the above:** replacing an option with it hurts accuracy and calibration, even 20-shot
- **RLHF policies:** look badly miscalibrated, largely fixed by a single temperature `T=2.5`
- **Self-evaluation:** answers with `P(True) > 0.5` are much more accurate than average, and the gap grows with size; zero-shot calibration is poor, few-shot is good

`52B` P(IK), `AUROC / Brier`:

| Eval | Trained on TriviaQA only | Trained on all except GSM8k |
|---|---|---|
| TriviaQA | 0.864 / 0.151 | 0.873 / 0.145 |
| Mixed arithmetic | 0.928 / 0.194 | 0.987 / 0.042 |
| Lambada | 0.606 / 0.431 | 0.853 / 0.108 |
| Python func. synth. | 0.687 / 0.164 | 0.881 / 0.109 |
| GSM8k | 0.624 / 0.200 | 0.752 / 0.121 |

- **Source material:** a relevant Wikipedia article raises `P(IK)` (one example `18% -> 78%`); shorter articles raise it more
- **GSM8k hints:** more of the hint raises `P(IK)`; good hints score above bad ones (models are partly fooled); irrelevant hints lower it

### Ablation Studies

- **Comparison samples:** big help on short-answer tasks, less on Codex and GSM8k
- **Few-shot k:** mainly improves calibration, not AUROC
- **Self vs difficulty:** two `12B` models with different pretraining data give `P(IK)` about `6%` higher on questions only they get right
- **Cross-training:** predicting model B's knowledge is better starting from B (`0.872` vs `0.846` AUROC); for model A's data both starts tie (`0.863`)

### Efficiency analysis

- `P(True)` needs no finetuning, only extra sampling and one scoring pass
- `P(IK)` needs 30 samples per training question plus finetuning, then answers without generating
- No compute cost figures reported

## Preliminaries

### Calibration

- Among predictions made with probability `p`, about a fraction `p` should be correct

### AUROC

- Probability of ranking a correct case above an incorrect one (`0.5` is chance); ignores calibration

## GPU hours

- Not mentioned.

## Key takeaways

- Format matters: the model must see explicit options to be calibrated
- Verifying appears to improve faster with scale than generating
- `P(IK)` generalizes partly across tasks, but calibration breaks out of distribution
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
