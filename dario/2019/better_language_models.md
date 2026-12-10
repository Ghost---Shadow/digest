# [Better Language Models and Their Implications](https://openai.com/index/better-language-models/)

## Meta

* Journal   - OpenAI blog
* Year      - 2019
* Author    - OpenAI (Alec Radford, Jeffrey Wu, Dario Amodei, ..., Miles Brundage, Ilya Sutskever)
* Code      - [github.com/openai/gpt-2](https://github.com/openai/gpt-2) (small model and sampling code)
* Slides    - 
* One liner - Announces GPT-2 and withholds the full model as an experiment in responsible disclosure.
* Model     - GPT-2, 1.5B-parameter Transformer; smaller versions released in stages
* Datasets  - 40GB of text from 8 million web pages (outbound Reddit links with at least 3 karma)
* Baselines - Previous best results on each language benchmark, and human scores where known

## What problem does it solve?

- A model trained only to predict the next word can now write coherent long text and attempt tasks without task-specific training
- That also makes scalable fake text cheaper, and publication norms for such models did not exist
- This is the announcement and release-policy post; the technical content is in the [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (note: `gpt2.md`)

## How does it solve it?

### Flow diagram

```mermaid
flowchart TD
    A["Predict next word on diverse web text"] --> B["Coherent text and untrained task skills"]
    B --> C["Useful applications"]
    B --> D["Cheap deceptive or abusive text"]
    D --> E["Release small model, hold back full one"]
    E --> F["Staged release and partner access"]
    F --> G["Study misuse and detection before next stage"]
```

- In the post: no process diagram; it shows samples and a benchmark table

### Proposal

1. **Capability claim:** zero-shot state of the art on several language modeling benchmarks; rudimentary reading comprehension, translation, QA and summarization, still behind specialised systems
2. **Admitted failures:** repetition, wrong world knowledge, abrupt topic changes; good samples can take several tries, more on unfamiliar topics
3. **Benefits foreseen:** writing assistants, dialogue agents, unsupervised translation, speech recognition
4. **Misuse foreseen:** misleading news, impersonation, abusive or fake social posts, spam and phishing
5. **Release:** only a much smaller model, sampling code and the paper; no dataset, training code or full weights
6. **Governments:** should monitor the societal impact and diffusion of AI and measure capability progress
7. **Update (May 2019):** staged release; 345M made public, 762M and 1.5B shared with partners; dataset of model outputs released for detection and bias research

### Model

- A direct scale-up of GPT, with more than 10x the parameters and data
- Sampling in the post uses top-k truncation

## How is this paper novel?

- A major lab deliberately holding back a model over misuse risk, and saying it is not sure that is right
- Introduces staged release and partnership-based sharing as publication practices
- Treats model release as a policy decision that the research community should debate

## List of experiments

- Blog post; the measurements come from the GPT-2 paper
- **Zero-shot benchmarks:** Winograd Schema, LAMBADA, Children's Book Test, PTB, WikiText, enwik8, text8; accuracy, perplexity or bits per character; compared with previous best and humans
- **Prompted tasks (examples):** CoQA, Natural Questions, CNN/Daily Mail summarization, WMT-14 French to English
- **Samples:** hand-picked completions from human-written prompts

### Why the results come out this way

```mermaid
flowchart TD
    A["Diverse web pages"] --> B["Contain natural demonstrations of many tasks"]
    B --> C["Next-word training picks up those tasks"]
    D["Human-curated links"] --> E["Higher data quality"]
    E --> C
    F["Topic common in the data"] --> G["Better samples"]
```

- **Tasks appear without task training:** diverse text already contains demonstrations of them, so predicting the next word teaches them (authors' explanation)
- **Better than domain-specific models on their own domains:** scale and data diversity are the post's account; no isolating test is shown (my reading)
- **Sample quality depends on the topic:** the model does better on subjects heavily represented in the data (authors' explanation)
- **Still behind specialised systems:** the authors expect more compute, data and fine-tuning to help; not tested in the post (authors' explanation)
- **Repetition, wrong world facts, topic jumps:** the post gives no reason

### Ablation Studies

- None (blog post)

### Efficiency analysis

- None (blog post)

## Preliminaries

### Zero-shot

- The model gets no training on the task's data; the task is only posed through the prompt

### Staged release

- Publish a family of model sizes over time, studying use and misuse after each step

## GPU hours

- Not mentioned

## Key takeaways

- Next-word prediction on diverse web text yields many task skills without task training
- The authors expect further gains from more compute and data
- Others could reproduce the model; withholding was meant to buy time for discussion, not to prevent it forever
- The authors say research in these areas cannot be controlled without slowing AI as a whole

## What I still do not understand?

- What evidence would have counted as the release experiment succeeding or failing?
- Where should the size threshold sit, given that 345M and 1.5B differ mainly in ease of coherent generation?

## Ideas to pursue

- Compare detection difficulty of generated text across the released sizes using the output dataset
- Define measurable release criteria and apply them retrospectively to the stages

## Similar papers

- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [The Malicious Use of Artificial Intelligence](https://arxiv.org/abs/1802.07228)
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [Predictability and Surprise in Large Generative Models](https://arxiv.org/abs/2202.07785)
