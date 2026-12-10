# [The Urgency of Interpretability](https://darioamodei.com/post/the-urgency-of-interpretability)

## Meta

* Journal   - Essay (darioamodei.com)
* Year      - 2025
* Author    - Anthropic (Dario Amodei)
* Code      - None
* Slides    - 
* One liner - Argues that we must be able to look inside AI models before they become overwhelmingly powerful, and that the field now has a realistic path if it hurries.
* Model     - None (essay; discusses Claude 3 Sonnet and others)
* Datasets  - None
* Baselines - None

## What problem does it solve?

- Generative models are "grown more than built" (a phrase credited to Chris Olah), so nobody can say why they act as they do
- This opacity blocks ruling out deception or power-seeking, finding jailbreaks, use in settings that legally need explanations, extracting scientific insight, and judging model welfare
- Capability is advancing faster than interpretability

## How does it solve it?

### Argument flow

1. AI progress cannot be stopped but can be steered ("We can't stop the bus, but we can steer it")
2. History of mechanistic interpretability: neurons for concepts in vision models, circuits in language models, then **superposition** as the reason most neurons are mixtures
3. **Sparse autoencoders** recover cleaner "features" (over 30 million found in Claude 3 Sonnet, likely a small fraction of what is there)
4. Features can be turned up to steer behavior (Golden Gate Claude), and chains of features form **circuits** that trace reasoning (Dallas, then Texas, then Austin)
5. Goal: a reliable "MRI for AI" that audits models for deception, power-seeking, jailbreak weaknesses and cognitive limits
6. Actions: more researchers and lab investment; light-touch transparency rules on safety testing; chip export controls to buy time

### Flow diagram

```mermaid
flowchart LR
    A["Trained model"] --> B["Neurons mix many concepts"]
    B --> C["Sparse autoencoder"]
    C --> D["Interpretable features"]
    D --> E["Circuits (reasoning steps)"]
    E --> F["Audit for hidden problems"]
    F --> G["Fix with training"]
    G --> H["Audit again"]
```

### Model

- Methods are applied to language models. Autointerpretability uses another AI system to label the features
- Anthropic's stated goal is that interpretability can reliably detect most model problems by 2027

## How is this paper novel?

- Frames interpretability as a race with a deadline set by capability progress
- Says interpretability should work like a held-out **test set**, while RLHF, constitutional AI and scalable supervision are the training set
- Connects chip export controls to safety research: a lead buys the time the science needs

## List of experiments

- None run for this essay
- Cited auditing game, setup only: one team planted an alignment flaw in a model, other teams tried to find it, some using interpretability tools ([Auditing Hidden Objectives](https://www.anthropic.com/research/auditing-hidden-objectives))

### Why the results come out this way

The author's explanations of the field's findings, not new measurements.

```mermaid
flowchart TD
    A["More concepts than neurons"] --> B["Superposition"]
    B --> C["Single neurons look incoherent"]
    C --> D["Sparse autoencoders separate features"]
    E["Deception is the thing being tested for"] --> F["Behavior tests alone are weak evidence"]
    G["Training against the probe leaks into the model"] --> H["Keep interpretability held out"]
```

- Neurons are hard to read. WHY: the model packs more concepts than it has neurons by overlapping them (authors' explanation, supported by toy model work)
- Sparse autoencoders give cleaner units. WHY: they search for combinations of neurons that are only rarely active together, matching how concepts occur (authors' explanation of superposition; the sparsity detail is my reading)
- Behavior alone cannot rule out deception. WHY: a deceptive model is by definition one whose behavior misleads (authors' explanation)
- No solid real-world evidence of dangerous deception exists yet. WHY: possibly because current tools cannot catch a model in the act; lab demonstrations use artificial setups (authors' explanation)
- Do not train on interpretability signals. WHY: the model would learn to satisfy the probe, and repeated use leaks information even without direct training (authors' explanation)

### Ablation Studies

- None (essay)

### Efficiency analysis

- None (essay)

## Preliminaries

### Superposition

- Representing many features as overlapping directions in a smaller set of neurons, at the price of some interference

### Sparse autoencoder

- A small network trained to rebuild a model's internal activations using only a few active units out of a very large dictionary

## GPU hours

- None (essay)

## Key takeaways

- The bottleneck is time: the science is moving, but powerful AI may arrive first
- An audit tool keeps its value only if it is not used as a training target
- The author suggests interpretability could also supply the evidence that would justify slowing down

## What I still do not understand?

- How anyone would know the audit is complete when only a small fraction of features is found
- Whether circuits found by hand on short prompts describe behavior over long agentic tasks
- What error rate would count as "reliably detect"

## Ideas to pursue

- Run repeated auditing games with different planted flaws and measure which tools find which kinds
- Test how fast a probe stops working once its signal is used to select checkpoints

## Similar papers

- [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)
- [Toy Models of Superposition](https://arxiv.org/abs/2209.10652)
- [We Must Pace the Frontier](https://darioamodei.com/post/we-must-pace-the-frontier)
