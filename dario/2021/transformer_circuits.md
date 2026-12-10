# [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)

## Meta

* Journal   - Transformer Circuits Thread
* Year      - 2021
* Author    - Anthropic (Nelson Elhage, Neel Nanda, Catherine Olsson, ..., Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, Chris Olah)
* Code      - [PySvelte](https://github.com/anthropics/PySvelte) (visualization library); Garcon probing tool described in a [separate article](https://transformer-circuits.pub/2021/garcon/index.html)
* Slides    - 
* One liner - Rewrites attention-only transformers as a sum of end-to-end paths with separate QK and OV circuits, then reverse engineers 0, 1 and 2 layer models and finds induction heads.
* Model     - 0, 1 and 2 layer decoder-only attention-only transformers (typically 12 heads with `d_head = 64`; one example with 32 heads and `d_head = 128`)
* Datasets  - Training data as described in Kaplan et al.; probes on the first paragraph of Harry Potter and repeated random token sequences
* Baselines - None in the usual sense (analysis paper); compares 0, 1 and 2 layer models

## What problem does it solve?

- Large language models show behaviours (including harmful ones) that creators discover long after training
- Circuit-style reverse engineering had been done for vision models (Distill Circuits thread on InceptionV1), but not for transformers
- The usual "keys, queries, values, concatenate heads" description is efficient to compute but hard to interpret

## How does it solve it?

### Reframing the transformer

1. Drop MLP layers (also ignore biases and layer norm) to get "attention-only" toy models
2. Treat the **residual stream** as a linear communication channel with no privileged basis; every layer reads and writes subspaces of it
3. Treat each attention head as independent and additive
4. Split each head into a **QK circuit** (where to attend) and an **OV circuit** (what effect attending has)
5. **Path expansion:** multiply out the product of layers into a sum of end-to-end token-to-logit paths
6. Read behaviour directly from the weight matrices of each path

### Flow diagram

```mermaid
flowchart TD
    A["Attention-only transformer: no MLPs, biases or layer norm"] --> B["Residual stream as a shared linear channel"]
    B --> C["Split each head into QK (where to look) and OV (what to move)"]
    C --> D["Path expansion: sum of token-to-logit paths"]
    D --> E["Zero layers: direct path only"]
    D --> F["One layer: direct path plus one path per head"]
    D --> G["Two layers: heads can compose through Q, K or V"]
    F --> H["Read skip-trigrams and copying from the weights"]
    G --> I["Measure composition between head weights"]
    I --> J["Find induction heads"]
    J --> K["Test them on repeated random tokens"]
```

### Architecture diagram (the two-layer induction circuit)

```mermaid
flowchart LR
    T["Token embeddings"] --> P["Previous-token head (layer 1)"]
    T --> Q["Query of induction head (layer 2)"]
    P -->|"K-composition"| K["Key of induction head"]
    Q --> A["Attention: where to look"]
    K --> A
    A --> O["OV circuit copies the attended token"]
    T --> O
    O --> L["Logits"]
    T -->|"direct path: bigrams"| L
```

### Algorithm (marginal effect of n-th order virtual-head terms)

```python
def marginal_loss_by_composition_order(model, tokens, max_order):
    # Freeze where heads look: only V-composition (what gets moved) is under test, not Q or K
    frozen_attention = run(model, tokens).attention_patterns

    # Heads write nothing to the residual stream, but we keep what they would have written
    previous_pass = run(model, tokens, attention=frozen_attention, head_writes=zeros)
    loss_up_to_order = [previous_pass.loss]  # order 0: the direct path alone

    for order in range(1, max_order + 1):
        # Replaying the last pass's head outputs lets information travel exactly one head deeper
        current_pass = run(model, tokens, attention=frozen_attention,
                           head_writes=previous_pass.head_outputs)
        loss_up_to_order.append(current_pass.loss)
        previous_pass = current_pass

    # The drop from one depth to the next is what that order of terms is worth
    return [shallower - deeper
            for shallower, deeper in zip(loss_up_to_order, loss_up_to_order[1:])]
```

### Equations

- Head: `h(x) = (A ⊗ W_O W_V) x`, with `A = softmax(x^T W_Q^T W_K x)`
- Zero layers: `T = W_U W_E` (can only model bigram statistics)
- One layer: `T = Id ⊗ W_U W_E + sum_h A^h ⊗ (W_U W_OV^h W_E)`
- QK circuit `W_E^T W_QK^h W_E` and OV circuit `W_U W_OV^h W_E` are both `[n_vocab, n_vocab]`
- Two layers add virtual heads: `sum_{h1,h2} (A^h2 A^h1) ⊗ (W_U W_OV^h2 W_OV^h1 W_E)`
- K-composition score: `||W_QK^h2 W_OV^h1||_F / (||W_QK^h2||_F ||W_OV^h1||_F)` (Q and V variants are analogous)

### Model

- `d_model = n_heads * d_head`, context of 2048 tokens, dense attention
- Positional signal is added just before `W_Q` and `W_K` (similar to Press et al.), not to the residual stream

## How is this paper novel?

- End-to-end mechanistic account of attention heads from weights, not just descriptions of attention patterns
- Names three kinds of composition: **Q, K** (change where a head attends) and **V** (creates "virtual attention heads")
- Identifies **induction heads**: `[a][b] … [a] → [b]`
- The authors say most of the maths is not itself new; the contribution is using it for interpretability

## List of experiments

- **Zero layer:** what can the direct embedding-to-unembedding path represent?
- **One layer:** which token triples does each head act on? Read the largest entries of the expanded QK and OV matrices
  - Examples: Python `def … ( → self`, LaTeX `left … \ → right`, `keep … in → mind`
  - How many heads are copying? Summarised by the sign of the OV eigenvalues
- **Two layer:** which heads compose, and through Q, K or V? Composition scores between layer 1 and layer 2 weights
  - Do the suspected induction heads still work on repeated sequences of completely random tokens?
  - Do their QK and OV circuits have the signature the theory predicts (positive eigenvalues)?

### Why the results come out this way

```mermaid
flowchart LR
    A["Zero layers: nothing moves between positions"] --> B["Only bigram statistics"]
    C["One attention layer"] --> D["QK picks a source, OV boosts outputs"]
    D --> E["Skip-trigrams, often copying"]
    D --> F["Bugs: no true three-way interaction"]
    G["Two attention layers"] --> H["Previous-token head feeds later keys"]
    H --> I["Key now describes the token before"]
    I --> J["Induction heads continue repeats"]
    G --> K["Little V-composition learned"]
    K --> L["Virtual heads add little"]
```

- **Zero-layer models can only learn bigrams**: no information moves between positions, so the best they can do is approximate which token follows the current one. (authors' explanation)
- **One-layer models act as skip-trigram tables, much of it copying**: a head picks an earlier source token and raises likely outputs; the QK circuit only attends where copying that token would be plausible. (authors' explanation, from expanded weights)
- **They make predictable mistakes** (boosting `keep … in bay`): the rule is factored into QK and OV, which cannot express a three-way interaction. (authors' explanation)
- **Two-layer models get a far stronger form of in-context learning**: a previous-token head writes into the keys of a later head, so the query "current token" matches positions that came *after* it before, and OV copies them. Evidence is composition scores, eigenvalue signs and success on random tokens, not a head knockout. (authors' explanation)
- **Only K-composition shows up**: the authors speculate that a couple of induction heads out-compete some skip-trigram heads while other kinds of composition do not. (authors' explanation, speculative)
- **Virtual heads matter little here**: little V-composition was seen, and removing second-order terms confirms it. The paper does not say why the model skips V-composition. (ablation)
- **Second-layer heads matter more than first-layer heads**: the paper gives no reason. Likely because only they can build on another head's output. (my reading)

Original figures are not copied (no licence is stated on the page):

- In the paper: the [induction heads section](https://transformer-circuits.pub/2021/framework/index.html#induction-heads) shows attention on repeated random tokens (figures are unnumbered)
- In the paper: [how induction heads work](https://transformer-circuits.pub/2021/framework/index.html#how-induction-heads-work) shows how a shifted key lets the query find the next token

### Ablation Studies

- **Term importance (two-layer model):** how much loss reduction comes from the direct path, from individual heads and from virtual heads, in turn?
- **By layer:** are the individual-head terms of layer 1 or layer 2 more worth studying?
- Method: rerun with frozen attention patterns and replayed head outputs, so only V-composition depth changes

### Efficiency analysis

- Expanded OV/QK matrices are `[n_vocab, n_vocab]` (vocabulary around 50,000) but only rank 64 or 128, so eigenvalues and norms can be computed from the small factors

## Preliminaries

### Virtual weights

- Because the residual stream is linear, any two layers are implicitly connected by the product of one layer's output weights and the other's input weights

### Eigenvalues as a copying test

- A positive eigenvalue of the OV circuit means some set of tokens raises its own logits
- Strong evidence of copying, but the authors say it is not proof

## GPU hours

- Not mentioned.

## Key takeaways

- One layer = lookup tables of skip-trigrams; two layers = something closer to an algorithm
- Depth matters through composition: induction heads need at least two attention layers
- MLP layers hold most of a standard transformer's parameters and are not covered; the authors call this a major weakness
- A published correction: a library bug affected the composition diagram; there is more composition than first shown

## What I still do not understand?

- How to summarize billion-entry OV/QK matrices without hunting for large entries
- How much loss do the skip-trigram bugs actually cost?
- Do virtual attention heads matter much more in large models?

## Ideas to pursue

- Compute Q/K/V composition scores on a small open model and check whether the induction heads fall out of weights alone
- Matrix decomposition of OV circuits to find token clusters
- Variant of the term-importance algorithm that isolates Q or K composition (suggested in the paper)

## Similar papers

- [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)
- [Toy Models of Superposition](https://arxiv.org/abs/2209.10652)
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
