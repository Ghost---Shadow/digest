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

### Flow diagram

```mermaid
flowchart TD
    A["GPT-2 774M (frozen reference)"] --> B["Sample 4 continuations per context"]
    B --> C["Human picks the best"]
    C --> D["Train reward model (GPT-2 plus score head)"]
    A --> E["Policy model (copy of GPT-2)"]
    E --> F["Generate a response"]
    F --> G["Reward = score minus KL penalty"]
    D --> G
    G --> H["PPO update"]
    H --> E
    E -->|"online only: new samples to label"| C
```

- In the paper: [Figure 1](https://arxiv.org/abs/1909.08593) shows reward model training and policy training

### Training flow

1. Sample a context and four continuations from the pretrained model
2. A human picks the best of the four
3. Train a reward model: the pretrained model plus a randomly initialized linear head, one epoch
4. Train the policy model (initialized to the pretrained model) with PPO on the reward minus a KL penalty, 2M episodes
5. **Online** case: keep labeling samples from the current policy model and retrain the reward model (20 trainings in total), each time from the pretrained model

### Algorithm

```python
# Three models, all built from GPT-2 774M
pretrained_model = load_gpt2_774m()  # frozen: the reference for "normal text"

# Reward model = GPT-2 + a new linear head that outputs one score
# Why start from GPT-2: it already understands text, it only has to learn what people prefer
reward_model = add_score_head(copy(pretrained_model))

comparisons = []
for context in labeling_contexts:
    # Why 4: the labeler reads the context once and compares several continuations
    candidates = [pretrained_model.generate(context) for _ in range(4)]
    best = ask_human_for_best(context, candidates)
    comparisons.append((context, candidates, best))

train_reward_model(reward_model, comparisons)  # the chosen candidate should score highest

# Policy model = the model we actually want to improve
# Why a copy of GPT-2: it starts out fluent, RL only has to steer it
policy_model = copy(pretrained_model)

for step in range(num_ppo_batches):
    context = sample(contexts)
    response = policy_model.generate(context)

    # log_prob: log of the probability that a model writes exactly this response
    # after this context (sum of the per-token log probabilities)
    policy_log_prob = policy_model.log_prob(response, context)
    pretrained_log_prob = pretrained_model.log_prob(response, context)

    # log(a) - log(b) = log(a / b): how much more likely the response is now than under GPT-2
    # 0 = no change, positive = the policy has drifted towards this text
    drift = policy_log_prob - pretrained_log_prob

    # Why subtract: get a high score, but pay for moving away from GPT-2
    # Without this penalty the policy finds gibberish that fools the scorer
    rl_reward = reward_model(context, response) - kl_penalty_weight * drift

    # Why PPO: generated tokens are discrete, so we cannot backpropagate from the score into them
    ppo_update(policy_model, context, response, rl_reward)

    if online and time_to_retrain(step):
        # Why: the policy now writes text unlike anything the reward model got labels for
        comparisons += label_new_samples(policy_model)
        reward_model = add_score_head(copy(pretrained_model))
        train_reward_model(reward_model, comparisons)
```

### Equations

- Reward model loss (negative log-likelihood of the chosen candidate): `-E log[ exp(score(context, best)) / sum_i exp(score(context, candidate_i)) ]`
- RL reward: `rl_reward = score(context, response) - kl_penalty_weight * log( policy(response|context) / pretrained(response|context) )`
- Optimal policy under a KL constraint: `optimal_policy(response|context) proportional to pretrained(response|context) * exp(score(context, response) / kl_penalty_weight)`
- `kl_penalty_weight` (`beta` in the paper) is either fixed or adjusted by a controller to hit a target KL

### Model

- Separate reward and policy networks; sharing them caused overfitting problems they could not fix
- Style tasks: excerpt of 32-64 tokens, generate 24; summaries: input truncated to 500 tokens, up to 75 generated

## How is this paper novel?

- Combines generative pretraining with preference-based reward learning for language
- Initializes the reward model from the language model so it already understands text
- Uses KL-to-pretrained as regularizer and as part of the task (coherence and topicality come from the KL term)
- Studies online vs offline human data collection

## List of experiments

- **Can a limited number of queries stand in for a known reward?** A sentiment classifier plays the human; learned reward model vs RL directly on the classifier vs an estimated optimal policy, across KL values
- **Do people prefer the style-tuned continuations?** Sentiment and descriptiveness on BookCorpus excerpts; pairwise preference by majority of 3 labelers; vs zero-shot, classifier-reward model and other label budgets
- **Does it summarize better?** TL;DR and CNN/DM; ROUGE and pairwise human preference; vs zero-shot, supervised, supervised plus RL, lead-3 and reference summaries
- **How abstractive are the summaries?** Share of novel and repeated n-grams, where text is copied from, whether preambles are copied
- **Are they truthful?** Authors check 30 articles per dataset for statements the source does not support
- **How reliable are labels?** Agreement among labelers, among authors, and between the two

### Why the results come out this way

```mermaid
flowchart TD
    A["Reward model is valid only near text it was trained on"] --> B["KL penalty keeps the policy near GPT-2"]
    B --> C["Text stays fluent and on topic"]
    A --> D["Summary policy drifts from GPT-2 samples"]
    D --> E["Online relabeling helps summaries"]
    F["Style tasks need very little data"] --> G["Offline labels are enough"]
    H["Labelers penalize inaccuracy but not copying"] --> I["Copying is the easy way to be accurate"]
    J["Checking for copying is a quick labeler shortcut"] --> K["Smart copiers preferred over references"]
    I --> K
    L["Far more policy episodes than human labels"] --> M["Shared reward and policy weights overfit"]
```

- **Style tasks work with few labels, offline as well as online.** Why: pretrained generative models may already learn a notion like sentiment from very few examples (authors' explanation)
- **Human reward beats the sentiment-classifier reward.** The paper gives no reason. A classifier of Amazon reviews may not match what labelers call "positive and happy" in a story (my reading)
- **Online beats offline on summarization.** Why: a reward model trained on GPT-2 samples faces distribution shift once the policy moves away (ablation, authors' explanation)
- **Models copy whole sentences.** Why: copying is an easy way to be accurate; labelers were told to penalize inaccuracy and redundancy, not copying, so accurate copying was reinforced (authors' explanation)
- **Preferred over human reference summaries.** Why: labelers did not judge quite what the authors meant; checking for copying is fast, and online collection made quality control hard (authors' explanation)
- **Copying models are more truthful than supervised ones.** Why: lifted sentences are usually still true, while supervised models paraphrase badly, swapping names and merging sentences (authors' explanation)
- **RL alone trails supervised fine-tuning on ROUGE.** Why: the supervised baseline trains on a much larger set of demonstrations (authors' explanation). RL also never sees the references ROUGE compares against (my reading)
- **More labels do not always win in human evaluation.** Why: probably noise, since several seeds with humans were too expensive (authors' explanation)
- **No KL penalty gives gibberish that scores as very positive.** Why: nothing holds the policy to natural language, even with an entropy bonus (ablation)
- **Sharing weights between reward model and policy fails.** Why: the policy sees far more data than the reward model, so keeping both skills means overfitting the labels (authors' explanation)
- **A bug produced fluent but maximally bad text.** Why: it flipped both the reward and the KL sign, so the model optimized for what labelers rated lowest while staying natural (authors' explanation)
- In the paper: [Figures 3, 5 and 7](https://arxiv.org/abs/1909.08593) show the KL vs reward trade-off, copying rates and where models copy from

### Ablation Studies

- Online vs offline data collection at the same label budget; human preference and ROUGE
- Label budget: from a few hundred to 20k for style tasks; 15k, 30k and 60k for summaries
- KL penalty removed on mock sentiment; samples inspected

### Efficiency analysis

- Asks how many comparisons each task needs; four-way choices let a labeler reuse the effort of reading the context
- Discusses the engineering, debugging and quality-control cost of online collection; the authors recommend **batched** collection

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
- Label quality is the bottleneck: the task is ambiguous enough that even the authors often pick different winners
- A sign-flip bug that also flipped the KL term produced fluent, maximally bad text overnight

## What I still do not understand?

- The introduction and Table 5 give different online-vs-offline preference figures for TL;DR. Which run is which?
- How much of the preference over reference summaries is labelers using copying as a shortcut for accuracy?

## Ideas to pursue

- Add an explicit faithfulness label and see if abstraction survives without losing accuracy
- Run the batched collection loop the authors propose with active learning for query choice

## Similar papers

- [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)
- [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325)
- [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
