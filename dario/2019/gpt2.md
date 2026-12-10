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

### Flow diagram

```mermaid
flowchart TD
    A["Reddit outbound links with enough karma (human quality filter)"] --> B["Extract text, de-duplicate, drop Wikipedia"]
    B --> C["WebText corpus"]
    C --> D["Byte-level BPE tokens"]
    D --> E["Decoder-only Transformer trained only on next-token prediction"]
    E --> F["Write the task as plain text: a hint or example pairs"]
    F --> G["Model continues the text"]
    G --> H["Read the continuation as the answer (no weight updates)"]
```

- In the paper: [Figure 1](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) shows zero-shot performance against model size on several tasks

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
# one objective for everything: no task labels are needed, so any web text is training data
language_model = train_language_model(webtext, objective="next_token")

def solve_without_training(task_hint, task_input, decoding_strategy):
    # task, input and answer are all just text, so the same weights serve every task
    prompt = format_as_text(task_hint, task_input)
    return decoding_strategy(language_model, prompt)  # weights stay frozen

# the hint "TL;DR:" is what tells the model that a summary should come next
summary = solve_without_training("TL;DR:", article, top_k_sampling(k=2, max_tokens=100))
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

| Task | Question | Metric | Compared with |
|---|---|---|---|
| LAMBADA, CBT, PTB, WikiText, enwik8, text8, 1BW | Does web-text training transfer to standard LM benchmarks with no fine-tuning? | perplexity, bits per byte/char, accuracy | prior SOTA per dataset |
| Winograd Schema (273 examples) | Can it resolve ambiguities that need common sense? | accuracy | prior SOTA, smaller GPT-2s |
| CoQA | Conversational reading comprehension without the 127,000+ training QA pairs | F1 | supervised baselines, humans |
| CNN/Daily Mail | Does a `TL;DR:` hint make it summarize? | ROUGE | neural baselines, Lede-3, random 3 sentences, no hint |
| WMT-14 En-Fr, both directions | Can it translate from example pairs alone? | BLEU | unsupervised MT, word-by-word lexicon |
| Natural Questions | How much factual knowledge can it produce, and is its confidence calibrated? | exact match | most-common-answer baseline, retrieval-based QA |
| 8-gram overlap | Is performance explained by memorizing training data? | overlap rate | overlap within the benchmarks' own splits |

### Why the results come out this way

```mermaid
flowchart LR
    A["Diverse web text holds natural task demonstrations"] --> B["Predicting it requires inferring the task"]
    C["More model capacity"] --> B
    B --> D["Tasks work zero-shot and improve with size"]
    E["Task hint or example pairs in the prompt"] --> F["Selects the task behaviour"]
    F --> D
    G["Sentences in 1BW are shuffled"] --> H["Long-range structure is gone"]
    H --> I["Still behind prior work on 1BW"]
    J["Model does not know LAMBADA wants a final word"] --> K["Predicts valid but non-final words"]
    K --> L["Stop-word filter improves accuracy"]
    M["Very strong English LM, little French in the corpus"] --> N["Translation into English works better than into French"]
```

- **Tasks work without fine-tuning.** A large enough model trained on varied text starts to infer the tasks demonstrated in it, because that helps next-token prediction `(authors' explanation)`. WebText really does contain translation examples. Data quality and diversity are never ablated against model size, so their share is untested.
- **Bigger models are better on nearly every task, and some tasks only beat trivial baselines at the larger sizes.** Capacity is a major factor `(authors' explanation)`, seen across the four sizes `(ablation)`.
- **Large gains on PTB and WikiText-2.** These have very little training data of their own, so a model that has read far more text has the advantage `(my reading)`.
- **Behind prior work on 1BW.** It is the largest dataset and its preprocessing is destructive: shuffling sentences removes all long-range structure `(authors' explanation, "likely")`.
- **LAMBADA accuracy was held back by format.** Most errors were valid continuations that were not the last word `(authors' explanation)`; a stop-word filter helps `(ablation)`.
- **The task hint matters for summarization.** Removing `TL;DR:` makes summaries much worse, so plain language can switch on a behaviour `(ablation)`.
- **Summaries are still weak.** The paper gives no reason; it only notes that they lean on recent content and mix up details.
- **Translation works at all despite filtering out non-English pages.** A small amount of French survived in WebText `(authors' explanation)`. Into English is better because the model can lean on its strong English `(authors' explanation)`.
- **CoQA trails supervised systems.** Answers often come from simple retrieval heuristics, such as replying to "who" with a name from the document `(authors' explanation)`.
- **Contamination is not the main story.** Dropping overlapping test examples barely changes LAMBADA `(ablation)`, though overlap gives a small, consistent benefit.
- In the paper: [Figure 4](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) shows WebText train and test perplexity falling together as models grow, and Figure 5 shows that samples overlap less with training data than held-out articles do

### Ablation Studies

- **Model size:** every task is run on all four sizes
- **Task hint:** summarization with and without `TL;DR:`
- **Stop-word filter:** LAMBADA with and without it, and with answers restricted to words in the context
- **Invertible de-tokenizers:** LM benchmarks scored with tokenization artifacts removed
- **Overlap:** LAMBADA and CoQA re-examined by how much each example overlaps WebText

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
- Capacity matters: QA and translation only beat trivial baselines once the model is large enough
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
