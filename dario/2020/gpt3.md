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

### Flow diagram

```mermaid
flowchart TD
    A["Filtered Common Crawl, WebText2, Books, Wikipedia"] --> B["Sample the higher-quality sets more often"]
    B --> C["Pre-train autoregressive Transformers at eight sizes (outer loop)"]
    C --> D["Freeze the weights"]
    D --> E["Zero-shot: instruction only"]
    D --> F["One-shot: instruction and one demonstration"]
    D --> G["Few-shot: instruction and K demonstrations"]
    E --> H["Forward pass reads the context and completes it (inner loop)"]
    F --> H
    G --> H
    H --> I["Compare across sizes and tasks, then check test-set contamination"]
```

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
def solve_in_context(language_model, instruction, demonstrations, query, num_demonstrations):
    prompt = instruction
    # demonstrations show the answer format, which an instruction alone may leave ambiguous
    for example_input, example_output in demonstrations[:num_demonstrations]:
        prompt += f"{example_input} -> {example_output}\n"
    prompt += f"{query} ->"  # leave the answer open so completing the text means solving the task
    return language_model.complete(prompt)  # forward passes only: all adaptation is in activations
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

All language tasks compare zero-, one- and few-shot across the 8 sizes.

| Group | Tasks | Metric | Compared with |
|---|---|---|---|
| Language modeling and cloze | PTB, LAMBADA, HellaSwag, StoryCloze | perplexity, accuracy | prior SOTA |
| Closed-book QA | Natural Questions, WebQuestions, TriviaQA | accuracy | fine-tuned closed-book and retrieval-based systems |
| Translation | English with French, German, Romanian | BLEU | unsupervised and supervised NMT |
| Common sense and ambiguity | PIQA, ARC, OpenBookQA, Winograd, Winogrande | accuracy | fine-tuned models |
| Reading comprehension | CoQA, DROP, QuAC, SQuAD 2.0, RACE | F1, accuracy | fine-tuned baselines, humans |
| Benchmark suites | SuperGLUE, ANLI | accuracy | fine-tuned BERT/RoBERTa |
| Synthetic | arithmetic, word scrambling, SAT analogies | exact answer | smaller GPT-3 sizes, average college applicant (SAT) |
| News writing | can people tell model articles from human ones? | human accuracy | deliberately weak control model |
| Bias | gender, race and religion probes | word associations | smaller models |

### Why the results come out this way

```mermaid
flowchart LR
    A["More capacity"] --> B["More knowledge held in the weights"]
    B --> C["Better closed-book QA"]
    A --> D["Better use of the context"]
    D --> E["Gap between zero-shot and few-shot often grows"]
    F["Demonstrations show the answer format"] --> G["Model infers exactly one word is wanted"]
    G --> H["Few-shot beats zero-shot on LAMBADA"]
    I["Model reads left to right only"] --> J["Cannot go back and compare two texts (conjecture)"]
    J --> K["Near chance on WiC and ANLI"]
    L["Training data mostly English"] --> M["Strong English LM"]
    M --> N["Better translating into English than out of it"]
```

- **Most tasks improve smoothly with size.** For closed-book QA, capacity may translate directly into knowledge absorbed in the weights `(authors' explanation)`.
- **The few-shot advantage often grows with size.** Larger models may be better meta-learners `(authors' explanation, "perhaps")`.
- **Few-shot helps LAMBADA.** A plain LM also gives probability to other valid continuations; fill-in-the-blank examples tell it a single final word is wanted `(authors' explanation)`.
- **One-shot is worse than zero-shot on LAMBADA.** One example may not be enough to recognize the pattern `(authors' explanation, "perhaps")`.
- **WebQuestions and Natural Questions gain a lot from examples.** Their question and answer style looks out-of-distribution until demonstrated; Natural Questions also asks for very fine-grained Wikipedia facts `(authors' explanation)`.
- **Translation is lopsided.** Into English is strong because the model is a strong English LM; English to Romanian is poor, possibly because the byte-level BPE tokenizer was built for English `(authors' explanation)`.
- **Weak on sentence comparison and some reading tasks.** The architecture is one-directional, with no looking back or re-reading `(authors' explanation, never tested with a bidirectional model)`.
- **Arithmetic improves sharply only at the largest size.** The paper gives no reason for the jump. It argues the answers are not memorized: few test sums appear in the training data, and errors look like missed carries `(authors' explanation)`.
- **Word unscrambling works with examples but rarely without.** So it seems to be learned at test time `(authors' explanation, not confirmed)`. No model can reverse words, and no reason is given.
- **People struggle to spot generated news, more so as models grow.** The model is trained to match the distribution of human writing `(authors' explanation)`.
- **Contamination mostly changes little.** Even the largest model barely overfits its training set `(authors' explanation)`. The PIQA drop on clean examples also appears in a much smaller model, suggesting easier examples rather than memorization `(ablation)`.
- **Gender, race and religion bias.** Internet-trained models reflect the stereotypes in their data `(authors' explanation)`.
- In the paper: [Figure 1.2](https://arxiv.org/abs/2005.14165) shows the gain from in-context examples growing with size, Figure 3.2 the LAMBADA effect and Figure 3.4 the translation asymmetry

### Ablation Studies

- **Model size:** the same tasks on 8 sizes, in all three settings
- **Number of examples `K`:** varied on selected tasks. More is usually but not always better; the few-shot LAMBADA format hurts the smallest model while helping the largest
- **Contamination:** each benchmark re-scored on a cleaned subset (Figure 4.2); PIQA and Winograd results are flagged
- **Overfitting:** training versus validation loss across sizes (Figure 4.1)
- A filtering bug left benchmark overlaps in the training data; retraining was too expensive, so Wikipedia LM tasks and CBT are not reported

### Efficiency analysis

- Training compute compared with GPT-2: far larger
- Energy to sample long documents, set against the one-off training cost
- Whether cross-entropy still follows the scaling-law power law at this size: it does, with at most a slight bend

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
- Results are uneven: tasks that compare two snippets remain near chance, plausibly because of the one-directional design
- Contamination analysis should be standard for web-trained models
- Authors expect pure self-supervised prediction to hit limits and suggest human feedback, RL and other modalities

## What I still do not understand?

- Is few-shot learning really learning at test time, or task recognition? (listed as open by the authors)
- Why do some abilities, like arithmetic, appear sharply at the largest size?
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
