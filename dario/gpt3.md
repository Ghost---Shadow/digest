# [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)

## Meta

* Journal   - NeurIPS (2020) / arXiv (2020)
* Year      - 2020
* Author    - OpenAI (Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, ..., Sam McCandlish, Alec Radford, Ilya Sutskever, Dario Amodei)
* Code      - [github.com/openai/gpt-3](https://github.com/openai/gpt-3) (linked in the paper for overlap examples)
* Slides    - 
* One liner - Scaling an autoregressive LM to 175B parameters makes it able to pick up new tasks from a few examples in the prompt, without any gradient updates.
* Model     - GPT-3 175B, plus 125M, 350M, 760M, 1.3B, 2.7B, 6.7B and 13B variants
* Datasets  - Filtered Common Crawl, WebText2, Books1, Books2, Wikipedia (training); over two dozen NLP datasets plus synthetic tasks (evaluation)
* Baselines - Fine-tuned SOTA models (BERT, RoBERTa, T5, RAG), unsupervised NMT (XLM, MASS, mBART), smaller GPT-3 sizes

## What problem does it solve?

- Fine-tuning needs thousands to hundreds of thousands of labeled examples for each new task
- Fine-tuning a large model on a narrow distribution invites spurious correlations and poor out-of-distribution behavior
- Humans learn most language tasks from a short instruction or a handful of examples
- GPT-2 showed in-context task specification could work, but results were far below fine-tuning

## How does it solve it?

### Training flow

1. Filter Common Crawl with a logistic regression quality classifier and fuzzy-deduplicate documents (MinHashLSH)
2. Add curated corpora and sample higher-quality data more often than its size would suggest
3. Train 8 model sizes for 300B tokens each on 2048-token sequences
4. Adam (`beta1 = 0.9`, `beta2 = 0.95`), gradient clipping at 1.0, weight decay 0.1, cosine LR decay, batch size ramp-up

| Dataset | Tokens | Weight in mix | Epochs in 300B tokens |
|---|---|---|---|
| Common Crawl (filtered) | 410B | 60% | 0.44 |
| WebText2 | 19B | 22% | 2.9 |
| Books1 | 12B | 8% | 1.9 |
| Books2 | 55B | 8% | 0.43 |
| Wikipedia | 3B | 3% | 3.4 |

### Inference

1. **Zero-shot:** natural language instruction only
2. **One-shot:** instruction plus one demonstration
3. **Few-shot:** `K` demonstrations, typically 10 to 100, as many as fit in 2048 tokens
4. Multiple choice: compare likelihood of each completion; free-form: beam search (width 4, length penalty 0.6)

### Algorithm

```python
def in_context(lm, instruction, demos, query, k):
    prompt = instruction + "".join(f"{x} -> {y}\n" for x, y in demos[:k])
    prompt += f"{query} ->"
    return lm.complete(prompt)  # forward passes only, weights frozen
```

### Model

- GPT-2 architecture with alternating dense and locally banded sparse attention
- 175B: 96 layers, `d_model = 12288`, 96 heads of size 128, `d_ff = 4 * d_model`
- Batch size 3.2M tokens, learning rate `0.6e-4`
- Model parallelism across both width and depth

## How is this paper novel?

- 10x more parameters than any previous non-sparse language model
- Systematic zero/one/few-shot study across 8 sizes, treating pre-training as the outer loop of meta-learning
- Shows the gap between zero-shot and few-shot often **grows** with model size
- Detailed test-set contamination study and a broader impacts analysis (misuse, bias, energy)

## List of experiments

| Task (metric) | Zero-shot | One-shot | Few-shot | Reference SOTA |
|---|---|---|---|---|
| LAMBADA (acc) | 76.2 | 72.5 | **86.4** | 68.0 |
| TriviaQA closed-book (acc) | 64.3 | 68.0 | **71.2** | 68.0 (RAG, open-domain) |
| Natural Questions (acc) | 14.6 | 23.0 | 29.9 | 44.5 (RAG) |
| CoQA (F1) | 81.5 | 84.0 | 85.0 | 90.7 |
| Winogrande XL (acc) | 70.2 | 73.2 | 77.7 | 84.6 |
| Fr-En (BLEU) | 21.2 | 33.7 | **39.2** | 35.0 (supervised) |
| En-Fr (BLEU) | 25.2 | 28.3 | 32.6 | 45.6 (supervised) |
| 2-digit addition (acc) | 76.9 | 99.6 | **100.0** | - |
| 3-digit addition (acc) | 34.2 | 65.5 | 80.4 | - |

- **SuperGLUE few-shot:** **71.8** vs fine-tuned BERT-Large 69.0 and SOTA 89.0
- **PTB zero-shot:** perplexity **20.5** vs previous 35.8
- **SAT analogies:** **65.2%** few-shot vs 57% average college applicant
- **News detection:** humans identify 175B articles with only **52%** accuracy (86% on a deliberately bad control)
- **Weak spots:** WiC at chance (49.4), ANLI, QuAC, RACE; cannot reverse words
- **Bias:** 83% of 388 occupations are more likely followed by a male identifier

### Ablation Studies

- **Model size:** mostly smooth scaling in all three settings; arithmetic jumps sharply from 13B to 175B
- **Number of examples `K`:** larger is usually but not always better; few-shot LAMBADA hurts the smallest model by almost 20%
- **Contamination:** most benchmarks change negligibly on "clean" subsets; PIQA and Winograd results are flagged
- A filtering bug left benchmark overlaps in the training data; retraining was too expensive, so Wikipedia LM tasks and CBT are not reported

### Efficiency analysis

- 175B used **3,640 petaflop/s-days** (`3.14e23` flops) vs tens for GPT-2 1.5B
- Generating 100 pages costs on the order of **0.4 kWh**
- Cross-entropy follows the scaling-law power law over two more orders of magnitude, with at most a slight bend

## Preliminaries

### In-context learning

- The "inner loop": adaptation happens in the activations during the forward pass over one sequence; pre-training is the "outer loop"
- The paper stays agnostic on whether the model learns a new task or recognizes one seen in training

### Scaling laws

- Loss falls as a power law in compute when model size and data are chosen well, so GPT-3 trains a very large model on relatively few tokens

## GPU hours

- Not reported in GPU hours; trained on V100 GPUs on a Microsoft cluster, 3,640 petaflop/s-days for 175B

## Key takeaways

- Few-shot prompting can substitute for fine-tuning on many tasks, and gets better with scale
- Results are uneven: tasks that compare two snippets remain near chance
- Contamination analysis should be standard for web-trained models
- Authors expect pure self-supervised prediction to hit limits and suggest human feedback, RL and other modalities

## What I still do not understand?

- Is few-shot learning really learning at test time, or task recognition? (listed as open by the authors)
- Why does one-shot fill-in-the-blank do worse than zero-shot on LAMBADA? (authors only guess that several examples are needed to see the pattern)
- How much does sparse attention matter compared with dense attention at this scale?

## Ideas to pursue

- Probe the mechanism behind in-context learning (see induction heads)
- Test whether retrieval-based selection of demonstrations beats random `K` examples
- Distill the 175B model into task-specific small models

## Similar papers

- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)
- [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)
- [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325)
