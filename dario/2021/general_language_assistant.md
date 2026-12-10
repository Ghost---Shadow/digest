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

### Flow diagram

```mermaid
flowchart TD
    A["Pretrained LMs of many sizes"] --> B["Add HHH prompt"]
    B --> C["Context distillation into the weights"]
    B --> D["Alignment and capability evals"]
    C --> D
    A --> E["Imitation learning on good answers"]
    A --> F["Preference modeling on pairs"]
    E --> G["Compare on ranked and binary tasks"]
    F --> G
    A --> H["Pretrain preference model on binarized public pairs"]
    H --> I["Finetune on small target dataset"]
    I --> J["Compare with no pretraining"]
```

- In the paper: Figure 1 shows the two-response chat interface used for testing and feedback ([arXiv](https://arxiv.org/abs/2112.00861))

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
def preference_loss(score_of_better, score_of_worse):
    # only the gap between the two scores matters: loss is small when "better" scores far higher
    return log(1 + exp(score_of_worse - score_of_better))

# a pretrained LM with an extra head that outputs one number (the quality score) for a piece of text
preference_model = add_score_head(pretrained_language_model)

# Preference model pretraining (PMP) on large public data, e.g. StackExchange answers
for better_text, worse_text in public_ranked_pairs:
    # "binarize": teach good-vs-bad labels instead of the dataset's own ordering of texts,
    # because a learned ordering would have to be unlearned on the target task
    train(preference_model, preference_loss,
          better="GOOD:" + better_text, worse="BAD:" + better_text)  # better text should be called good
    train(preference_model, preference_loss,
          better="BAD:" + worse_text, worse="GOOD:" + worse_text)    # worse text should be called bad

# the target data is expensive human feedback, so only a small set is needed after PMP
finetune(preference_model, preference_loss, small_target_pairs)
```

### Equations

- Preference loss: `L_PM = log(1 + exp(r_bad - r_good))`, where `r` is the model's score for a sample
- Context distillation: `L(theta) = KL( p0(X | C) || p_theta(X) )`, where `p0` is the original model, `C` the fixed prompt, `X` text from a large corpus and `p_theta` the model being trained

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

- **Does the prompt improve alignment, and does that scale?**
  - Setup: about `200` author-written HHH comparisons; TruthfulQA (MC1)
  - Compared: plain LM, prompted LM, context-distilled LM; metric: choice accuracy (mutual information scoring)
- **Does it reduce toxicity?** `1K` RealToxicityPrompts (half toxic), automated toxicity detector, same three variants
- **Do people prefer it?** head-to-head chats rated by contractors (about `6k` comparisons), fitted Elo, across sizes, short vs. full prompt
- **Is there an alignment tax?** HumanEval, QuixBugs and LAMBADA with and without the prompt
- **When does preference modeling beat imitation?**
  - Ranked tasks: Learn to Summarize, HellaSwag, Utilitarianism
  - Binary tasks: Code Correctness, LAMBADA, the other four Ethics sets
  - Metric: accuracy as model size grows
- **Can the model rank its own samples?** pick the best of many generated code or LAMBADA answers using IL log-probabilities vs. PM scores
- **Does PM pretraining save finetuning data?** accuracy and loss against number of finetuning pairs, with and without PMP, per public source

### Why the results come out this way

```mermaid
flowchart LR
    A["Larger models learn better from context"] --> B["Prompt helps more as size grows"]
    C["Small models are confused by a long prompt"] --> D["Capability drops only for small models"]
    E["Ranked data holds a whole quality ordering"] --> F["Preference modeling beats imitation"]
    G["Base model already saw lots of similar data"] --> H["Imitation is already strong on binary tasks"]
    I["Ranked pretraining fixes an ordering"] --> J["Must be unlearned on a new task"]
    J --> K["Binary pretraining transfers better"]
    L["Crowd raters miss fine differences"] --> M["Human Elo flattens at the largest sizes"]
```

- **The prompt helps larger models more, even on harm it never demonstrates:** larger models infer the intended persona from context more efficiently (authors' explanation)
- **The prompt hurts small models' coding but not large ones:** small models are presumably confused by it (authors' explanation). Why large code models actually improve with it is not explained
- **Small cost on LAMBADA:** no reason given. Formatting changes move this benchmark far more than the prompt does
- **Toxicity rises with size unprompted, and the prompt reduces it:** no reason given. Bigger models may imitate a toxic context, or a polite one, more faithfully (my reading)
- **Distillation works unlike plain finetuning on the prompt:** finetuning teaches the model to expect text like the prompt, while distillation keeps the data distribution and conditions on the prompt (authors' explanation, toy counting experiment)
- **Human preference stops improving at the largest sizes:** the raters, not the models, are the limit (authors' explanation)
- **Preference modeling clearly beats imitation on ranked tasks:** imitation must either learn only from the very best examples, leaving little data, or copy many mediocre ones (authors' explanation)
- **Little gain on binary tasks:** the imitation baseline is already very strong, since code models saw much Python and LAMBADA matches pretraining. A related math study that favored verifiers had far less data (authors' explanation)
- **PMP saves data even across unrelated domains:** public data likely carry general human-preference signal (my reading). The paper does not explain why the benefit grows with size
- **Binary pretraining transfers better than ranked:** a ranked ordering learned earlier has to be "unscrambled" later (ablation: synthetic rankings transfer worse the more they are scrambled)
- **Human-vs-model pretraining pairs help HellaSwag and summarization:** those targets contain model-written text (authors' explanation, stated as a suspicion)
- **Ranking code by PM score can get worse with more samples:** the authors call it a robustness failure and give no cause

- In the paper: Figure 2 shows the prompt's effect on HHH and coding evals by size, Figure 3 the gain of PM over imitation on ranked vs. binary tasks, Figure 18 binary vs. ranked PMP, Figure 33 the synthetic scrambling test ([arXiv](https://arxiv.org/abs/2112.00861))

### Ablation Studies

- **Binary vs. ranked PMP:** finetuning accuracy as the number of target pairs grows
- **Synthetic symbol rankings:** pretrain on increasingly scrambled or binarized orderings, finetune on the original, compare sample efficiency with no pretraining
- **Human-model vs. human-human PMP:** transfer when the "bad" sample is model-written instead of human-written
- **Short prompt** (1 conversation) vs. full prompt: human Elo
- **Context distillation** vs. finetuning on the prompt vs. full prompting: HHH evals

### Efficiency analysis

- Measured how the PMP benefit varies with model size at very small finetuning sets
- Context distillation is proposed to free the context window and avoid re-processing the prompt

## Preliminaries

### Alignment tax

- Loss of capability caused by an alignment intervention (negative tax = bonus)

### Preference model

- LM with a scalar value head on the last token; trained only on which of two samples is better, and later usable as an RL reward

## GPU hours

- Not reported. Pretraining compute is given as FLOPs: `3.0e19` (13M) up to `1.2e23` (52B).

## Key takeaways

- A plain prompt is a strong alignment baseline, and nearly free at large scale because big models are not confused by it
- Use preference modeling when quality is a continuum, since the ordering is information imitation throws away
- Pretrain the PM on public comparisons, binarized so it learns useful features without a rigid ordering

## What I still do not understand?

- Where is the line between "binary" and "ranked" (code passes tests vs. code quality)?
- The paper does no RL: how well does PM accuracy predict policy quality?

## Ideas to pursue

- Iterated context distillation (suggested by the authors)
- PMP on human-model pairs generated from any high-quality text
- Redo the human Elo study with better-trained raters to separate the largest models

## Similar papers

- [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)
- [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073)
- [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325)
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)
