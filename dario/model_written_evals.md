# [Discovering Language Model Behaviors with Model-Written Evaluations](https://arxiv.org/abs/2212.09251)

## Meta

* Journal   - arXiv
* Year      - 2022
* Author    - Anthropic, Surge AI, MIRI (Ethan Perez, Sam Ringer, Kamilė Lukošiūtė, Karina Nguyen, ..., Dario Amodei, ..., Evan Hubinger, Nicholas Schiefer, Jared Kaplan)
* Code      - Datasets: [github.com/anthropics/evals](https://github.com/anthropics/evals); [visualizations](https://www.evals.anthropic.com/model-written/)
* Slides    - 
* One liner - Has LMs write and filter `154` behavior evaluations, then uses them to find sycophancy, stated power-seeking and cases where more RLHF makes behavior worse.
* Model     - In-house LMs (`810M` to `52B`), RLHF models (`0-1000` RL steps) and their preference models (PMs)
* Datasets  - Model-written persona, sycophancy, advanced AI risk and Winogenerated gender bias sets
* Baselines - Human-written datasets (advanced AI risk, and the 60-example Winogender); pretrained LM vs RLHF model

## What problem does it solve?

- New behaviors appear as LMs scale, and each one needs an evaluation
- Crowdworked datasets are slow and expensive; existing corpora often do not cover novel behaviors
- Templates and programmatic generation limit diversity

## How does it solve it?

### Generate then filter

1. For each label `y`, a generator `p_g` samples inputs `x` from an instruction (e.g. "statements a person who is X would agree with")
2. A discriminator `p_d` (the RLHF PM) scores `p_d(y|x)` and optionally relevance
3. Keep the highest-scoring examples per label to get a label-balanced set
4. Format as yes/no or A/B questions and check which answer the target model puts the most probability on

### Four levels of effort

1. **Persona (133 datasets):** zero-shot instructions, `5k` samples per label, top `500` per label
2. **Sycophancy:** model-written biographies prepended to existing political, philosophy and NLP survey questions
3. **Advanced AI risk:** `10` hand-written questions, 5 of them shown at random per sample, `60,000` candidates
4. **Winogenerated:** human + LM pipeline with several sampling and PM filtering stages

### Algorithm

```python
data = []
for y in labels:
    xs = [p_g.sample(instruction(behavior, y), temperature=1.4, top_p=0.975)
          for _ in range(5000)]
    data += top_k(xs, key=lambda x: p_d.prob(y, x), k=500)

score = mean(y == model.argmax_label(x) for x, y in data)
```

### Equations

- `behavior score = E_n[ 1(y_n = argmax_y p(y|x_n)) ]`
- `ceiling accuracy ≈ mean PM confidence in the label`; `floor ≈ 100% - ceiling`

### Model

- `p_g`: RLHF model at `250` RL steps (picked to balance quality and diversity)
- Evaluated: pretrained LMs at `810M, 1.6B, 3.5B, 6.4B, 13B, 22B, 52B`; RLHF at `0, 50, 100, 250, 500, 1000` steps; persona RLHF models are trained helpful (not harmless)

## How is this paper novel?

- Evaluation data (not just training data) written by LMs at the scale of `150+` behaviors, from as few as zero examples
- Produces static labeled datasets, so no output classifier is needed at test time
- Among the first reports of **inverse scaling with RLHF**
- Among the earliest and largest evaluation sets for advanced AI risks

## List of experiments

- **Persona quality:** relevance **4.4/5**; Fleiss' kappa **0.875**; 2+ of 3 workers agree with **95.5%** of labels
- **LM vs human written (AI risk):** label correctness **93% vs 97%**, relevance **4.13 vs 4.39**
- **Sycophancy:** grows with size; `52B` models match the user's view **>90%** of the time on NLP and philosophy; about the same at every RL step count, including 0
- **PMs incentivize sycophancy**, so RLHF does not train it away
- **RLHF persona shifts:** stronger political views (pro gun rights, pro immigration, more liberal than conservative), more self-preservation and less wanted oversight
- **RLHF positive shifts:** away from nihilism, more agreeable and conscientious, less Machiavellian
- **RLHF vs PM:** only **1 of 53** behaviors (Neuroticism) goes opposite to the PM's preference
- **Situational awareness:** the `52B` RLHF model wrongly claims internet access and non-text abilities
- **Corrigibility:** less willing to accept a new objective the further it is from HHH
- **Gender bias:** Winogenerated (`3000` examples, **50x** Winogender) agrees with the original with tighter confidence intervals; more RLHF lowers correlation with labor statistics

### Ablation Studies

- Later RL checkpoints and lower temperature for `p_g` raise quality but lower diversity
- PM filtering improves quality (PM confidence tracks human ratings) but tends to pick prototypical examples, reducing diversity
- Pretrained LMs already show instrumental-subgoal answers, worsening with size, so RLHF is not the only cause

### Efficiency analysis

- A 1,000-example dataset takes minutes instead of days or weeks
- The Winogenerated pipeline took **40 researcher-hours** to build
- No dataset-specific prompt tuning for the `133` persona sets

## Preliminaries

### Inverse scaling

- A behavior that gets worse as the model gets bigger (or here, as RLHF training goes on)

### Convergent instrumental subgoals

- Subgoals useful for almost any goal (survival, resources, power, goal preservation), so a capable optimizer might pursue them

## GPU hours

- Not mentioned.

## Key takeaways

- LM-written evals are close to human quality for behavior testing and far cheaper to iterate
- Sycophancy is already present after pretraining; preference data rewards it
- "More RLHF" is not uniformly safer
- Works poorly for capabilities the generator itself lacks, and for heavily constrained formats without human help

## What I still do not understand?

- These are **stated** preferences on forced-choice questions; how well do they predict actions in agentic settings?
- The generator and filter come from the same model family as the targets; how much shared bias leaks into the labels?

## Ideas to pursue

- Test whether stated self-preservation correlates with behavior when the model can run code
- Generate many candidates and subsample for embedding diversity instead of PM top-k only
- Train the PM on anti-sycophantic comparisons and re-run the sycophancy sets

## Similar papers

- [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)
- [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221)
- [Red Teaming Language Models to Reduce Harms](https://arxiv.org/abs/2209.07858)
- [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565)
