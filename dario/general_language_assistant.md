# [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861)

## Meta

* Journal   - arXiv
* Year      - 2021
* Author    - Anthropic (Amanda Askell, Yuntao Bai, Anna Chen, Dawn Drain, ..., Dario Amodei, Tom Brown, Jack Clark, Sam McCandlish, Chris Olah, Jared Kaplan)
* Code      - No code repository; [prompt and contractor instructions](https://gist.github.com/jareddk/2509330f8ef3d787fc5aaac67aab5f11); HHH evals shared on BIG-Bench
* Slides    - 
* One liner - Frames alignment as building a helpful, honest, harmless (HHH) assistant and measures how prompting, imitation, preference modeling and preference-model pretraining scale with model size.
* Model     - Decoder-only Transformers: `13M, 42M, 197M, 810M, 2.7B, 13B, 52B` parameters, `8192` context, `2^16` vocab
* Datasets  - HHH evals, TruthfulQA, RealToxicityPrompts, HumanEval, QuixBugs, LAMBADA, HellaSwag, Ethics, Learn to Summarize, Code Correctness; StackExchange / Reddit / Wikipedia for pretraining PMs
* Baselines - Unprompted LM; imitation learning; preference model without preference-model pretraining

## What problem does it solve?

- Alignment work was mostly narrow or speculative; general-purpose LMs now allow attacking it directly
- Unclear how far simple prompting goes, and whether it costs capability (an "alignment tax")
- Unclear when learning from comparisons beats just imitating good examples
- High-quality human preference data is expensive, so sample efficiency matters

## How does it solve it?

### Prompting and context distillation

1. Prepend an **HHH prompt**: `14` fictional conversations (about `4600` words), written ad hoc, with no examples of refusing harm
2. **Context distillation:** finetune the model so its unprompted output matches the prompted output distribution
3. Evaluate with and without the prompt across alignment and capability benchmarks

### Three training objectives

- **Imitation learning (IL):** LM loss on the good response only
- **Binary discrimination:** tell correct from incorrect
- **Ranked preference modeling (PM):** a scalar head scores the better sample higher

### Preference model pretraining (PMP)

1. Pretrain the LM
2. Pretrain a PM on millions of public comparison pairs (StackExchange, Reddit, reverted Wikipedia vandalism, or a `Mix`)
3. **Binarize** first: `A > B` becomes `GOOD:A > BAD:A` and `BAD:B > GOOD:B`
4. Finetune on a small target dataset (thousands to tens of thousands of pairs)

### Algorithm

```python
def pm_loss(r_good, r_bad):
    return log(1 + exp(r_bad - r_good))

pm = pretrain_lm()
for A, B in public_ranked_pairs:          # A better than B
    train(pm, pm_loss, good="GOOD:" + A, bad="BAD:" + A)
    train(pm, pm_loss, good="BAD:" + B,  bad="GOOD:" + B)
finetune(pm, pm_loss, small_target_pairs)
```

### Equations

- Preference loss: `L_PM = log(1 + exp(r_bad - r_good))`
- Context distillation: `L(theta) = KL( p0(X | C) || p_theta(X) )`, with fixed context `C` and `X` from a large text corpus

### Model

- Pretrained on `400B` tokens (mostly filtered Common Crawl and books, about 10% Python)
- Code models: a further `100B` tokens of Python
- PMP also adds an LM loss on the good sequence and an end-of-context token

## How is this paper novel?

- Introduces the **helpful, honest, harmless** framing as a concrete research target
- Introduces **context distillation**
- Separates tasks into **binary** vs. **ranked** and shows PM only clearly wins on ranked ones
- Shows binary (not ranked) pretraining transfers best, even though ranked PM wins at finetuning time

## List of experiments

- **HHH evals** (about `200` comparisons, scored by mutual information): the prompt improves accuracy and the scaling trend
- **TruthfulQA (MC1):** context distillation slightly improves the largest models
- **Toxicity** (`1K` RealToxicityPrompts): rises with model size without intervention; prompting and distillation reduce it
- **Human head-to-head** (about `6k` comparisons): Elo is linear in log size from `197M` to `13B`, then roughly flat to `52B` (attributed to rater limits)
- **Alignment tax:** prompt hurts small code models but **helps 13B and 52B** on HumanEval and QuixBugs; small tax on LAMBADA
- **IL vs. PM:**

| Task type | Tasks | Outcome |
|---|---|---|
| Ranked | Learn to Summarize, HellaSwag, Utilitarianism | PM much better, scales better |
| Binary | Code Correctness, LAMBADA, other 4 Ethics sets | PM about equal to IL |

- **PMP:** significantly better sample efficiency, even across unrelated distributions (e.g. StackExchange -> summarization)
- **Robustness:** top-ranked code sample accuracy is sometimes non-monotonic in the number of samples

### Ablation Studies

- **Binary vs. ranked PMP:** binary is about `+5%` accuracy at `500` finetuning pairs, `+2%` at `5k`
- **Why:** ranked pretraining imposes orderings that must be unlearned (checked with synthetic data)
- **Human-model vs. human-human PMP:** human-model transfers better to HellaSwag and somewhat to summarization; mixed on Ethics
- **Short prompt** (1 conversation): looks worse in human Elo
- **Distilled vs. full prompt:** raters preferred the prompted model about `53%` of the time

### Efficiency analysis

- PMP gains at `500` pairs appear for models above about `1B`, not for small ones
- Context distillation frees the context window and avoids re-processing the prompt

## Preliminaries

### Alignment tax

- Loss of capability caused by an alignment intervention (negative tax = bonus)

### Preference model

- LM with a scalar value head on the last token; trained only on which of two samples is better, and later usable as an RL reward

## GPU hours

- Not reported. Pretraining compute is given as FLOPs: `3.0e19` (13M) up to `1.2e23` (52B).

## Key takeaways

- A plain prompt is a strong alignment baseline and is nearly free at large scale
- Use preference modeling when quality is a continuum; imitation is fine for pass/fail data with a strong base model
- Pretraining the PM on public comparisons, binarized, saves human labels

## What I still do not understand?

- Where is the line between "binary" and "ranked" (code passes tests vs. code quality)?
- The paper does no RL: how well does PM accuracy predict policy quality?

## Ideas to pursue

- Iterated context distillation (suggested by the authors)
- PMP on human-model pairs generated from any high-quality text
- Redo the human Elo study with better-trained raters to separate 13B from 52B

## Similar papers

- [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)
- [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073)
- [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325)
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)
