# [Learning a Natural Language Interface with Neural Programmer](https://arxiv.org/abs/1611.08945)

## Meta

* Journal   - ICLR
* Year      - 2017
* Author    - UMass Amherst, Google Brain, OpenAI (Arvind Neelakantan, Quoc V. Le, Martín Abadi, Andrew McCallum, Dario Amodei)
* Code      - [github.com/tensorflow/models/tree/master/neural_programmer](https://github.com/tensorflow/models/tree/master/neural_programmer)
* Slides    - 
* One liner - A neural network with built-in table operations learns to answer questions over tables from answers alone.
* Model     - Neural Programmer: LSTM question encoder, RNN history, selector over 15 operations and table columns, 4 steps
* Datasets  - WikiTableQuestions (11,321 train / 2,831 dev / 4,344 test)
* Baselines - Information retrieval system, simple and full semantic parsers (Pasupat & Liang), sequence-to-sequence, pointer network

## What problem does it solve?

- Querying databases needs programming skill; we want to ask in natural language
- Semantic parsers need hand-written grammars or pruning rules per domain
- Neural networks struggle with discrete operations such as counting and row selection
- Only question-answer pairs are available (no gold programs), about 10K of them, and test tables are unseen

## How does it solve it?

### Flow

1. An LSTM reads the question
2. For 4 steps, choose an **operation** and a **column**, using the question, an attention over it, and the history of past choices
3. A **row selector** (which rows are in play) carries information between steps
4. The result is a **scalar answer** (a count) or a **lookup answer** (table cells)
5. Train with soft (probability-weighted) choices; use hard choices at test time
6. When it is ambiguous how the answer arose, penalize only the closest explanation

### Flow diagram

```mermaid
flowchart TD
    A["Question and table"] --> B["Run soft program for 4 steps"]
    B --> C["Scalar answer and lookup answer"]
    D["Gold answer only"] --> E["Loss on the most plausible route"]
    C --> E
    E --> F["Backpropagate through operation and column choices"]
    F --> B
```

Architecture of one step:

```mermaid
flowchart LR
    Q["Question LSTM"] --> S["Selector"]
    H["History RNN"] --> S
    Q --> T["Attention over question"]
    H --> T
    T --> S
    S --> O["Operation probabilities"]
    S --> K["Column probabilities"]
    O --> X["Apply all operations to the table"]
    K --> X
    X --> R["Row selector and answers"]
    O --> H
    K --> H
    R --> X
```

- In the paper: [Figure 1](https://arxiv.org/abs/1611.08945) shows the network with its operations and row selector

### Algorithm

```python
def run_program(question, table, question_lstm, history_rnn, selector, number_of_steps=4):
    question_vectors = question_lstm(question)
    row_selector = ones(table.number_of_rows)  # start with every row in play
    history = zeros(history_rnn.size)
    for step in range(number_of_steps):
        focus = attention(history, question_vectors)  # which words matter now
        operation_probability, column_probability = selector(question_vectors[-1], history, focus)
        # soft choice: run every operation and weight by probability, so gradients can flow
        scalar_answer = operation_probability["count"] * row_selector.sum()
        lookup_answer = operation_probability["print"] * outer(row_selector, column_probability)
        # select, argmax, greater than, next, reset, etc. each propose a new set of rows
        row_selector = weighted_sum_of_row_operations(
            table, row_selector, operation_probability, column_probability)
        history = history_rnn(history, operation_probability, column_probability)  # remember choices
    return scalar_answer, lookup_answer


def loss(scalar_answer, lookup_answer, target, table):
    # divide by row count because counts grow with table size
    scalar_loss = 0.5 * (scalar_answer - target.number) ** 2 / table.number_of_rows
    # an answer string may sit in several cells; credit only the cell the model likes most
    lookup_loss = sum(min(-log(lookup_answer[cell]) for cell in table.cells_equal_to(item))
                      for item in target.items)
    lookup_loss += mean_over_all_cells(-log(1 - lookup_answer[wrong]) for wrong in non_answer_cells)
    lookup_loss *= 50.0  # the two losses are on very different scales
    if target.is_number and table.contains(target.number):
        return soft_minimum(scalar_loss, lookup_loss)  # either route could be the right one
    return scalar_loss if target.is_number else lookup_loss
```

- Large scalar losses are not backpropagated, since they destabilize training

### Equations

- `scalar_answer[t] = P(count) * number_of_selected_rows`
- `lookup_answer[t][row][column] = P(column) * P(print) * row_selector[t-1][row]`
- `row_selector[t] = sum over operations of P(operation) * (that operation's row output)`

### Model

- Operations: count, select, most frequent entry, argmax, argmin, `>`, `<`, `>=`, `<=`, first, last, previous, next, print, reset (also the no-op)
- 256-dim vectors, Adam, batch 20, gradient clipping, early stopping
- Heavy regularization: weight decay, dropout (including recurrent and word dropout), rare words replaced by an unknown token
- A boolean feature marks columns containing a phrase from the question

## How is this paper novel?

- First weakly supervised end-to-end neural model inducing programs on a real-world dataset (authors' claim)
- Extends Neural Programmer from synthetic data, where answer positions were marked, to ambiguous real answers
- No domain grammar or rules

## List of experiments

- **Main comparison:** dev and test accuracy on WikiTableQuestions against the parser baselines
- **Ensemble:** 15 random initializations with averaged selection distributions; also an oracle score
- **Neural baselines:** can sequence-to-sequence or pointer networks do the task? (dev accuracy on length-filtered subsets)
- **Alternatives tried:** pretrained word vectors, language-model pretraining of the question RNN, hard selection with REINFORCE
- **Program inspection:** example induced programs and how often each operation sequence appears among correct answers
- **Error analysis:** train vs. dev/test gap, oracle vs. ensemble gap

### Why the results come out this way

```mermaid
flowchart TD
    A["Counting and comparing are built in, not learned"] --> B["Far fewer examples needed than generic networks"]
    C["Soft choices give gradient to every operation"] --> D["Training can search the program space"]
    E["Hard sampled choices rarely hit a rewarding program"] --> F["REINFORCE fails to learn"]
    G["Only about 10K weak examples"] --> H["Overfitting"]
    I["Dropout and weight decay"] --> J["Overfitting reduced, not removed"]
    H --> J
```

- **Better than sequence-to-sequence and pointer networks:** discrete operations are hard for neural networks to learn, especially from little data (authors' explanation); those baselines were also run on length-filtered subsets
- **Soft selection works, REINFORCE does not:** with millions of possible programs, sampling rarely finds a rewarding one, so parameters are rarely updated (authors' explanation, "probably")
- **Pretrained word vectors do not help:** unsupervised vectors put words like "maximum" and "minimum" close together, which is harmful here (authors' explanation, "possible")
- **Match feature helps a lot:** the column needed is often not named in the question, so cell matches are the clue (ablation; authors' explanation)
- **Dropout and weight decay help a lot:** the dataset is small (ablation; authors' explanation)
- **Anonymizing matched phrases helps a little:** intended to prevent overfitting (ablation; authors' explanation)
- **Ensemble better than a single model, still short of the oracle:** seeds make different errors that averaging only partly exploits (my reading)
- **Train better than dev and test:** overfitting despite regularization; the authors expect more data to help, with a limit set by unanswerable questions found in earlier work (authors' explanation)

### Ablation Studies

- Dev accuracy without phrase anonymization, without the column match feature, and without dropout and weight decay

### Efficiency analysis

- Only training time and hardware are reported; no comparison

## Preliminaries

### Weak supervision

- Only the final answer is labeled; the program that produced it is hidden

### Soft attention-style selection

- Instead of picking one option (not differentiable), take the probability-weighted average of all options

## GPU hours

- About 1 day on one Tesla K80 per model (so roughly 24 GPU hours; the 15-model ensemble is about 15 times that by my estimate)

## Key takeaways

- Built-in discrete operations give the sample efficiency that generic sequence models lack here
- Differentiable soft selection lets the network compete with an engineered parser without a grammar
- Regularization matters a lot because the data is small, and overfitting remains
- Induced programs are sometimes longer than needed, or right only for the table at hand

## What I still do not understand?

- Where do the comparison pivot values come from? This paper does not say
- How would it scale to longer programs? Tables with 100 or more rows were already left out of training for memory
- How much does the model understand column names it never saw, as opposed to matching cell strings?

## Ideas to pursue

- Combine soft selection with search over hard programs to avoid soft-mixture artifacts
- Use today's pretrained encoders for the question and column names
- Compare with an LLM that writes SQL or code, on the same 10K examples

## Similar papers

- [Neural Programmer: Inducing Latent Programs with Gradient Descent](https://arxiv.org/abs/1511.04834)
- [Compositional Semantic Parsing on Semi-Structured Tables](https://arxiv.org/abs/1508.00305)
- [Neural Symbolic Machines](https://arxiv.org/abs/1611.00020)
