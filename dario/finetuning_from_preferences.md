# [Fine-Tuning Language Models from Human Preferences](https://arxiv.org/abs/1909.08593)

## Meta

* Journal   - arXiv
* Year      - 2019
* Author    - OpenAI (Daniel M. Ziegler, Nisan Stiennon, Jeffrey Wu, Tom B. Brown, Alec Radford, Dario Amodei, Paul Christiano, Geoffrey Irving)
* Code      - [github.com/openai/lm-human-preferences](https://github.com/openai/lm-human-preferences) (offline case, 124M model only)
* Slides    - 
* One liner - Fine-tunes GPT-2 with PPO against a reward model learned from human comparisons, with a KL penalty to keep the text natural.
* Model     - `GPT-2 774M` (36 layers, 20 heads, width 1280) for policy and reward model
* Datasets  - BookCorpus (style continuation), TL;DR (Reddit) and CNN/Daily Mail (summarization); Scale AI labels
* Baselines - Zero-shot, supervised fine-tuning, lead-3, RL on a sentiment classifier, reference summaries

## What problem does it solve?

- Many language goals (positive, vivid, good summary) are only defined by human judgment
- Programmatic rewards such as ROUGE or BLEU are poor proxies
- Earlier preference learning had mostly been applied to simulated environments, not language

## How does it solve it?

### Training flow

1. Sample a context `x` and four continuations from the pretrained model `rho`
2. A human picks the best of the four
3. Train a reward model: `rho` plus a randomly initialized linear head, one epoch
4. Train the policy `pi` (initialized to `rho`) with PPO on the reward minus a KL penalty, 2M episodes
5. **Online** case: keep labeling samples from the current `pi` and retrain the reward model (20 trainings in total), each time from `rho`

### Algorithm

```python
D = [(x, ys, human_best(x, ys)) for x, ys in sample_from(rho, n=4)]
r = train_reward(init_from(rho), D)
pi = copy(rho)

for batch in range(num_ppo_batches):
    x, y = pi.sample(contexts)
    R = r(x, y) - beta * (pi.logp(y, x) - rho.logp(y, x))
    ppo_update(pi, x, y, R)

    if online and time_to_retrain(batch):
        D += label(sample_from(pi))
        r = train_reward(init_from(rho), D)
```

### Equations

- Reward model loss (negative log-likelihood of the chosen option `b`): `-E log[ exp(r(x, y_b)) / sum_i exp(r(x, y_i)) ]`
- RL reward: `R(x, y) = r(x, y) - beta * log( pi(y|x) / rho(y|x) )`
- Optimal policy under a KL constraint: `pi_opt(y|x) proportional to rho(y|x) * exp(r(x, y) / beta)`
- `beta` is either fixed or adjusted by a controller to hit a target KL

### Model

- Separate reward and policy networks; sharing them caused overfitting problems they could not fix
- Style tasks: excerpt of 32-64 tokens, generate 24; summaries: input truncated to 500 tokens, up to 75 generated

## How is this paper novel?

- Combines generative pretraining with preference-based reward learning for language
- Initializes the reward model from the language model so it already understands text
- Uses KL-to-pretrained as regularizer and as part of the task (coherence and topicality come from the KL term)
- Studies online vs offline human data collection

## List of experiments

- **Mock sentiment:** 20k-60k simulated comparisons get nearly as far as RL directly on the classifier

| Human evaluation | Win rate |
|---|---|
| Sentiment, 5k offline vs zero-shot | **88%** |
| Descriptiveness, 5k offline vs zero-shot | **86%** |
| Sentiment, 5k human vs mock classifier reward | **77%** |
| TL;DR, 60k online vs supervised | **97%** |
| CNN/DM, 60k online vs supervised | **80%** |
| TL;DR / CNN/DM, 60k online vs reference | **96% / 84%** |
| TL;DR / CNN/DM, 60k online vs lead-3 | 45% / 40% |

- ROUGE average (TL;DR / CNN/DM): supervised + 60k **12.48 / 31.60**, supervised 11.88 / 31.08, 60k RL only 11.23 / 28.73
- **Smart copiers:** the 60k models copy whole sentences 71% (TL;DR) and 98% (CNN/DM) of the time, but skip preambles
- Accuracy judged by authors (30 each): 60k RL **26/30 and 29/30**, supervised 8/30 and 19/30, zero-shot 6/30 and 6/30

### Ablation Studies

- **Online vs offline:** no real difference on style tasks; online wins on summarization (64% TL;DR, 65% CNN/DM)
- **Label count:** style results similar for 5k, 10k and 20k
- **No KL penalty:** gibberish that the sentiment classifier scores as 99.97% positive
- **Label count for summaries:** ROUGE improves up to 60k, human evaluation is noisy (60k loses to 30k on TL;DR)

### Efficiency analysis

- Style tasks need very little data (5k comparisons); summarization used up to 60k
- Four-way comparisons let a labeler amortize the cost of reading the context
- Online collection needs a complex interleaved system; the authors recommend **batched** collection instead

## Preliminaries

### PPO

- Policy gradient method that clips the update so the new policy stays close to the one that collected the data

### KL control

- Penalizing divergence from a pretrained model keeps RL in the region where text is fluent and the reward model is valid

## GPU hours

- Not mentioned.

## Key takeaways

- RLHF works on language models, and the KL penalty is essential
- A model optimizes what labelers actually check, not what the instructions meant (copying)
- Label quality is the bottleneck: authors agree with each other only ~60% on 4-way choices
- A sign-flip bug that also flipped the KL term produced fluent, maximally bad text overnight

## What I still do not understand?

- The introduction says online beats offline 71% on TL;DR, but Table 5 says 64%. Which run is which?
- How much of the preference over reference summaries is labelers using copying as a shortcut for accuracy?

## Ideas to pursue

- Add an explicit faithfulness label and see if abstraction survives without losing accuracy
- Run the batched collection loop the authors propose with active learning for query choice

## Similar papers

- [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)
- [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325)
- [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
