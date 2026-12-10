# [Supervising strong learners by amplifying weak experts](https://arxiv.org/abs/1810.08575)

## Meta

* Journal   - arXiv
* Year      - 2018
* Author    - OpenAI (Paul Christiano, Buck Shlegeris, Dario Amodei)
* Code      - Not mentioned
* Slides    - 
* One liner - Build a training signal for hard tasks by letting a weak expert split questions into subquestions that copies of the current model answer, then train the model to imitate the combined system.
* Model     - Transformer encoder-decoder with symbol copying for the agent; Transformer decoder for the human predictor
* Datasets  - 5 synthetic algorithmic tasks (permutation powering, sequential assignments, wildcard search, shortest path, union find)
* Baselines - Supervised learning from ground truth labels

## What problem does it solve?

- Learning needs a training signal: an algorithm, human labels or human judgments
- Some tasks are "beyond human scale" (policy decisions, science, securing large networks): a person can neither demonstrate nor judge them
- Easy-to-measure proxies can be optimized into pathological behavior (Goodhart's law)

## How does it solve it?

### The flow

1. A human `H` answers a question by asking subquestions
2. The current agent `X` answers each subquestion
3. `H` combines the subanswers; the whole system is `Amplify^H(X)`
4. `X` is trained by supervised learning to predict that system's answer
5. A human predictor `H'` learns to imitate `H`, so the real expert is needed far less
6. Repeat: as `X` improves, the amplified system improves, and `X` chases it

### Flow diagram

```mermaid
flowchart TD
    A["Question"] --> B["Human H splits it into subquestions"]
    B --> C["Copies of agent X answer each one"]
    C --> D["H combines the subanswers"]
    D --> E["Transcript"]
    E --> F["Train H' to imitate the human's decisions"]
    F --> G["H' with X produces an answer for a new question"]
    G --> H["Train X to predict that answer directly"]
    H --> C
```

- In the paper: [Figure 1](https://arxiv.org/abs/1810.08575) is the schematic of this loop (arXiv non-exclusive licence, so not copied)

### Algorithm

The paper runs these four loops in parallel; shown here one after another.

```python
answerer = TransformerModel()           # X: (context, question) -> answer
human_imitator = TransformerDecoder()   # H': predicts what the human would ask or conclude next

def amplify(decomposer, context, question):
    transcript = [question]
    for _ in range(num_subquestions):
        subquestion = decomposer.next_question(transcript)    # sees only the transcript, not the whole context
        # slowly averaged copy of the model, so the training target does not jump around
        subanswer = averaged(answerer).answer(context, subquestion)  # primitive lookups get the true answer
        transcript += [subquestion, subanswer]
    final_answer = decomposer.conclude(transcript)
    return final_answer, transcript

while training:
    context, question = sample_task(difficulty)
    # the expert (here a hand-coded algorithm) is consulted to show HOW to decompose, not the final truth
    _, transcript = amplify(human_expert, context, question)
    train(human_imitator, predict=transcript)   # keep updating: subanswers change as the model changes

    context, question = sample_task(difficulty)
    target_answer, _ = amplify(human_imitator, context, question)   # cheap stand-in for the expert
    train(answerer, input=(context, question), output=target_answer)

    if accuracy(answerer, recent_targets) >= 0.85:
        difficulty += 1   # curriculum on instance size, needed even for plain supervised learning
```

### Equations

- No key formulas; the core relation is `X_new = supervised_fit(Amplify^H'(X_current))`
- Example decomposition: `permutation^(2k)(x) = permutation^k(permutation^k(x))`

### Model

- The context is a set of facts; no position encoding because the set is unordered
- Output symbols are generated or copied from the context (pointer-network style)
- One context encoding is shared across many questions to speed up training

## How is this paper novel?

- Like Expert Iteration / AlphaZero, but with no external reward or objective: the task is defined only by how the human decomposes and recombines
- No ground truth is assumed, unlike prior algorithm learning
- The learned model is not recursive; decomposition only generates training data, one step at a time
- Differs from debate: each subquestion goes to an independent copy of the agent, not to a debater defending an answer

## List of experiments

- **Amplification vs supervised learning:** accuracy against number of training questions on the 5 tasks
- **Training dynamics:** raw model vs amplified system on permutation powering, split by recursion depth
- **Expert cost:** number of calls to the decomposition oracle per task

### Why the results come out this way

```mermaid
flowchart TD
    A["Decomposition plus current model beats the model alone"] --> B["Target is slightly smarter than the model"]
    B --> C["Model imitates it and improves"]
    C --> A
    D["Deep question needs several correct shallow answers"] --> E["Deeper levels are learned later"]
    F["Targets must be generated by running the system"] --> G["Extra computation per question"]
    H["Decomposing is simpler than solving"] --> I["Far fewer expert examples needed"]
```

- **Amplification solves the tasks, at worst somewhat more slowly than supervised learning on ground truth.** Why: the amplified system stays a bit ahead of the model, so imitating it keeps moving the model to harder questions (authors' explanation)
- **The raw model always trails the amplified system.** Why: it is trained to imitate that system (authors' explanation)
- **Deeper questions are learned later.** Why: answering at depth `d+1` needs several correct answers at depth `d`, so errors stack (authors' explanation)
- **Sawtooth drops in the depth curves.** Why: the curriculum raises the difficulty (authors' explanation)
- **More computation per question than supervised learning.** Why: each target needs several calls to the model and the human predictor (authors' explanation)
- **Far fewer expert demonstrations than supervised labels.** Why: only the decomposition has to be learned from the expert, which is a much simpler behavior (authors' explanation)
- **Task differences (wildcard search lags more, sequential assignments ends above the baseline).** Why: the paper gives no reason
- In the paper: [Figures 2 and 3](https://arxiv.org/abs/1810.08575) show accuracy curves against the supervised baseline and by recursion depth

### Ablation Studies

- None reported (the appendix notes that early experiments motivated the weight averaging)

### Efficiency analysis

- Training steps and computation per question relative to supervised learning
- Examples needed from the decomposition expert vs labels needed by supervised learning

## Preliminaries

### Expert Iteration

- A stronger "expert" built from the current model (usually by search) produces targets; the model imitates it; repeat

### Polyak averaging

- Use a running average of recent weights, similar in role to a target network in Q-learning

## GPU hours

- Not mentioned

## Key takeaways

- Supervision can be bootstrapped from the ability to decompose, which is easier than solving the whole task
- Key assumption: a human coordinating several copies of the model does better than one copy
- The collaboration need not be efficient, it only has to help at all
- The experiments use a hand-coded decomposer, so they say nothing about whether humans can decompose real tasks (stated by the authors)

## What I still do not understand?

- What if a task has insights that cannot be split into subquestions?
- Do errors or value mistakes in the imitator compound over many iterations?
- How should the question distribution be built so that it covers every needed subquestion?

## Ideas to pursue

- Learn a reward model from the amplified system and use RL instead of imitation (suggested by the authors)
- Use a language model as the decomposer on real document question answering
- Train the questioner adversarially to expose wrong subanswers (the hybrid with debate)

## Similar papers

- [AI safety via debate](https://arxiv.org/abs/1805.00899)
- [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741)
- [Measuring Progress on Scalable Oversight for Large Language Models](https://arxiv.org/abs/2211.03540)
- [Thinking Fast and Slow with Deep Learning and Tree Search](https://arxiv.org/abs/1705.08439)
