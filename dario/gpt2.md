# [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

## Meta

* Journal   - OpenAI technical report
* Year      - 2019
* Author    - OpenAI (Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever)
* Code      - [github.com/openai/gpt-2](https://github.com/openai/gpt-2) (the paper footnote points to code for the small model)
* Slides    - 
* One liner - A 1.5B Transformer trained only to predict web text (WebText) starts doing downstream NLP tasks zero-shot, with no fine-tuning or architecture changes.
* Model     - GPT-2 (1542M parameters), plus 117M, 345M and 762M variants
* Datasets  - WebText (training); LAMBADA, CBT, Winograd Schema, CoQA, CNN/Daily Mail, WMT-14 En-Fr, Natural Questions, PTB, WikiText, enwik8, text8, 1BW (evaluation)
* Baselines - Prior SOTA per language modeling dataset; supervised and unsupervised task-specific systems

## What problem does it solve?

- Supervised systems are narrow experts: brittle to changes in data distribution and task specification
- The dominant recipe (pre-train, then fine-tune) still needs a labeled dataset for every task
- Explicit multitask training would need many (dataset, objective) pairs, which is hard to scale by hand
- Question: can a language model learn tasks from the demonstrations that occur naturally in text?

## How does it solve it?

### Training flow

1. Scrape outbound Reddit links with at least 3 karma (a human quality filter)
2. Extract text with Dragnet and Newspaper; de-duplicate, clean, and remove Wikipedia
3. Result is WebText: slightly over 8 million documents, 40 GB of text (links up to Dec 2017)
4. Tokenize with a byte-level BPE (no merges across character categories, with an exception for spaces)
5. Train four decoder-only Transformers on next-token prediction

### Inference

1. Specify the task purely through the text prompt; no gradient updates
2. Summarization: append `TL;DR:` and sample 100 tokens with top-k (`k = 2`), keep the first 3 sentences
3. Translation: prompt with `english sentence = french sentence` pairs, then `english sentence =`, decode greedily
4. CoQA: document + conversation history + `A:`, greedy decoding
5. Multiple choice (CBT, Winograd): pick the option the model assigns the highest probability

### Algorithm

```python
lm = train_lm(webtext, objective="next_token")

def zero_shot(task_hint, x, decode):
    prompt = format_as_text(task_hint, x)   # task, input and output are all just tokens
    return decode(lm, prompt)               # no weight updates

summary = zero_shot("TL;DR:", article, top_k(k=2, max_tokens=100))
```

### Equations

- Chain rule factorization: `p(x) = prod_i p(s_i | s_1, ..., s_{i-1})`
- Argument: the supervised objective is the unsupervised objective evaluated on a subset of the sequence, so they share the global minimum

### Model

| Parameters | Layers | `d_model` |
|---|---|---|
| 117M | 12 | 768 |
| 345M | 24 | 1024 |
| 762M | 36 | 1280 |
| 1542M | 48 | 1600 |

- Follows GPT, with pre-LayerNorm and an extra final LayerNorm
- Residual layer weights scaled by `1/sqrt(N)` at init (`N` = number of residual layers)
- Vocabulary 50,257; context 1024 tokens; batch size 512

## How is this paper novel?

- Frames zero-shot task performance as unsupervised multitask learning, with natural language as the task specification
- Quality-filtered, multi-domain web corpus instead of a single domain
- Shows many tasks only beat trivial baselines once model capacity is large enough
- Includes an n-gram overlap (Bloom filter) analysis of train/test contamination

## List of experiments

| Dataset (metric) | Prior SOTA | GPT-2 1.5B |
|---|---|---|
| LAMBADA (perplexity) | 99.8 | **8.63** |
| LAMBADA (accuracy) | 59.23 | **63.24** |
| CBT common nouns (accuracy) | 85.7 | **93.30** |
| CBT named entities (accuracy) | 82.3 | **89.05** |
| PTB (perplexity) | 46.54 | **35.76** |
| WikiText-2 (perplexity) | 39.14 | **18.34** |
| 1BW (perplexity) | **21.8** | 42.16 |

- **Winograd Schema:** **70.70%**, 7% over prior SOTA (only 273 examples)
- **CoQA:** **55 F1** without the 127,000+ training QA pairs; matches or beats 3 of 4 baselines; BERT-based SOTA nears the 89 F1 of humans
- **Summarization (CNN/DM, average ROUGE):** 21.40, barely above 3 random sentences (20.98); Lede-3 is 31.55
- **Translation:** **5 BLEU** En-Fr, **11.5 BLEU** Fr-En (best unsupervised MT: 33.5), from only about 10MB of French in WebText
- **Natural Questions:** **4.1%** exact match; 63.1% on the 1% most confident answers

### Ablation Studies

- **Model size:** performance improves roughly log-linearly with capacity across tasks
- **No `TL;DR:` hint:** average ROUGE drops by 6.4 points
- **LAMBADA stop-word filter:** accuracy 52.66% -> 63.24%
- **Invertible de-tokenizers:** gain 2.5 to 5 perplexity
- **Overlap:** LM test sets share 1-6% of 8-grams with WebText (average 3.2%); excluding overlaps moves LAMBADA only from 8.6 to 8.7 perplexity

### Efficiency analysis

- No compute or runtime analysis reported
- All four models still underfit WebText; held-out perplexity kept improving with more training time

## Preliminaries

### Byte Pair Encoding (BPE)

- Greedily merges frequent symbol pairs, interpolating between word-level and character-level modeling
- Working on bytes needs only a 256-symbol base vocabulary yet can encode any Unicode string

### Zero-shot task transfer

- The model is evaluated on a task with no task-specific parameter updates; here the prompt may still contain example pairs (translation, QA)

## GPU hours

- Not mentioned

## Key takeaways

- Next-token prediction on diverse text yields measurable ability on tasks never explicitly trained
- Capacity matters: the smallest model does not beat a most-common-answer baseline on Natural Questions
- Strong on language modeling, weak in practice on summarization, translation and factual QA
- GPT-2 often uses retrieval heuristics on CoQA (e.g. answers a "who" question with a name from the document)

## What I still do not understand?

- Learning rates were manually tuned per model, but optimizer, training steps and compute are not given
- How much of the gain comes from WebText quality versus model size? The two are not separated
- "Zero-shot" translation and QA use example pairs in context, so what counts as zero-shot?

## Ideas to pursue

- Hold size fixed and ablate the karma filter to measure the value of data curation
- Sweep the number of in-context example pairs (this became the focus of GPT-3)
- Replace n-gram overlap with fuzzy de-duplication and re-measure contamination

## Similar papers

- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)
- [Fine-Tuning Language Models from Human Preferences](https://arxiv.org/abs/1909.08593)
