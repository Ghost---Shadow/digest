# [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162)

## Meta

* Journal   - arXiv
* Year      - 2018
* Author    - OpenAI, Johns Hopkins University (Sam McCandlish, Jared Kaplan, Dario Amodei, and the OpenAI Dota Team)
* Code      - Not mentioned
* Slides    - 
* One liner - A cheap statistic of the gradients, the noise scale, predicts the largest batch size that is still worth using.
* Model     - Small CNNs, ResNet-32, ResNet-50, LSTM, autoencoder and VAE, A2C Atari agents, PPO Dota agents
* Datasets  - MNIST, SVHN, CIFAR-10, ImageNet, One Billion Word, Atari games, Dota 1v1 and 5v5
* Baselines - Critical batch size measured directly by exhaustive batch-size sweeps

## What problem does it solve?

- Usable batch size differs hugely between tasks (thousands for ImageNet, millions for Dota) with no explanation
- Practitioners find it by trial and error
- Unclear how to trade total compute against training time

## How does it solve it?

### Flow diagram

```mermaid
flowchart TD
    A["Quadratic model of one noisy gradient step"] --> B["Noise scale: gradient variance / squared gradient"]
    B --> C["Measure it during one ordinary run"]
    D["Sweep batch sizes, tune learning rate for each"] --> E["Count steps and examples to reach each goal"]
    E --> F["Fit trade-off curve, get critical batch size"]
    C --> G["Compare predicted with measured"]
    F --> G
```

- In the paper: [Figure 1](https://arxiv.org/abs/1812.06162) shows the time vs compute Pareto frontier
- In the paper: [Figure 4](https://arxiv.org/abs/1812.06162) shows noise scale against critical batch size across tasks

### Experimental flow

1. Derive, from a quadratic approximation of the loss, how much one noisy gradient step can improve the loss
2. This gives the noise scale: roughly gradient variance divided by squared gradient size
3. Measure it during one ordinary training run
4. Separately, train each task at many batch sizes, tuning a constant learning rate per batch size
5. Record optimizer steps and examples needed to reach each performance level, fit the trade-off curve, read off the critical batch size
6. Compare the predicted and measured batch sizes

### Algorithm

```python
# model: any network trained with data parallelism (ResNet, LSTM, RL agent, ...)
# each device computes a gradient on its own small batch, then devices average them

average_true_gradient_squared = MovingAverage()
average_gradient_variance = MovingAverage()

for step in training_steps:
    device_gradients = [gradient(model, device.next_batch()) for device in devices]
    shared_gradient = mean(device_gradients)

    # norms before and after averaging come almost free
    small_batch_norm = mean(squared_norm(g) for g in device_gradients)
    big_batch_norm = squared_norm(shared_gradient)

    # a measured norm = true signal + variance / batch size,
    # so two batch sizes are enough to solve for both unknowns
    true_gradient_squared = (
        (big_batch_size * big_batch_norm - small_batch_size * small_batch_norm)
        / (big_batch_size - small_batch_size))
    gradient_variance = (
        (small_batch_norm - big_batch_norm)
        / (1 / small_batch_size - 1 / big_batch_size))

    # one step is very noisy, so smooth both parts BEFORE dividing
    average_true_gradient_squared.add(true_gradient_squared)
    average_gradient_variance.add(gradient_variance)
    noise_scale = average_gradient_variance.value / average_true_gradient_squared.value

    optimizer.step(shared_gradient)

    # optional adaptive schedule: grow the batch with the square root of the noise scale,
    # which spreads examples over training so no reshuffle would save more steps
    big_batch_size = sqrt(time_versus_compute_preference * noise_scale)
```

### Equations

- Full noise scale: `B_noise = tr(H Σ) / (G^T H G)`; `G` true gradient, `Σ` per-example gradient covariance, `H` Hessian
- Simple noise scale (assumes `H` is a multiple of identity): `B_simple = tr(Σ) / |G|^2`
- Best achievable progress per step: `ΔL(B) = ΔL_max / (1 + B_noise / B)`
- Trade-off curve: `(S / S_min - 1) * (E / E_min - 1) = 1`; `S` steps, `E` examples
- Critical batch size: `B_crit = E_min / S_min`; training there costs twice the minimum steps and twice the minimum examples
- Temperature: noise scale is roughly proportional to `1 / T`, with `T` roughly `learning_rate / batch_size` for plain SGD at small batch

### Model

- The theory does not depend on the architecture
- Parameter count cancels out of the noise scale; size matters only through reaching a lower loss

## How is this paper novel?

- One measurable quantity that predicts batch-size limits across supervised, generative and RL training
- A closed-form shape for the time vs compute Pareto frontier
- Explains why the useful batch size grows during training

## List of experiments

- **Predicted vs measured:** noise scale against critical batch size for classification, language modeling, autoencoder, VAE, Atari and Dota 1v1 (Dota 5v5 only has a lower bound from the batch size used)
- **Optimal learning rate:** how it changes with batch size, SGD vs Adam and RMSProp
- **Pareto frontiers:** steps vs examples to reach fixed loss, error or game score
- **Simple vs full noise scale:** on SVHN with SGD, using line searches
- **Growth over training:** noise scale and critical batch size at different performance levels
- **Model size:** LSTMs of width 512, 1024, 2048 at equal loss and equal data
- **Temperature:** changing learning rate and batch size mid-training and watching the noise scale
- **Adaptive batch size:** SVHN, compared with fixed batch runs

### Why the results come out this way

```mermaid
flowchart TD
    A["Small batch"] --> B["Gradient mostly noise"]
    B --> C["Adding examples improves the step: near linear speedup"]
    D["Batch above noise scale"] --> E["Gradient already close to the true one"]
    E --> F["Extra examples wasted"]
    G["Training progresses"] --> H["True gradient shrinks, noise stays"]
    H --> I["Useful batch size grows"]
    J["Diverse or stochastic task"] --> K["Examples disagree more"]
    K --> I
```

- **Returns on batch size stop:** averaging helps only while noise dominates the gradient (authors' explanation, derivation); the fitted trade-off curve matching the sweeps supports it
- **Useful batch grows during training:** the gradient gets smaller near the minimum while the noise stays about the same (authors' explanation)
- **Harder tasks allow larger batches:** examples are less correlated; for Dota 5v5 over 1v1 they suspect more diverse situations (authors' explanation)
- **VAE allows larger batches than the plain autoencoder:** the VAE adds randomness (ablation)
- **Larger LSTMs end with a larger noise scale:** only because they reach lower loss; at equal loss size makes little difference (ablation)
- **Lowering the learning rate raises the noise scale:** parameters settle closer to the minimum, so the gradient is small relative to its variance (authors' explanation); changing the rate mid-run shows the effect (ablation) and a toy quadratic model reproduces it
- **Full noise scale predicts better than the simple one:** it includes curvature (authors' explanation)
- **Prediction-to-measurement ratio differs by task type:** the authors say they cannot explain it
- **Adaptive batch size helps more than theory says:** perhaps learning-rate warm-up or steadier gradient noise (authors' explanation, untested)

### Ablation Studies

- Train-set vs test-set performance as the target
- VAE vs plain autoencoder, to add extra stochasticity

### Efficiency analysis

- Time-efficiency and compute-efficiency regimes on either side of the critical batch size
- Theoretical and observed gains from adaptive batch size

## Preliminaries

### Data parallelism

- Split one batch over many devices and average the gradients; helps only while a bigger batch gives a better step

### Pareto frontier

- The set of runs where you cannot cut steps without using more examples, or the reverse

## GPU hours

- Not mentioned

## Key takeaways

- Below the critical batch size, doubling the batch nearly halves the steps; far above it, compute is wasted
- A cheap run is enough to estimate the useful batch size roughly, because the statistic comes from gradient noise itself
- Harder, more diverse tasks have larger noise scales
- A badly tuned learning rate gives a misleading noise scale
- The theory is local and says nothing about generalization

## What I still do not understand?

- Why the ratio of noise scale to critical batch size differs between task types (the authors say they cannot explain it)
- Why adaptive batch size helped more than the theory predicts
- How momentum and Adam fit a derivation made for plain gradient steps

## Ideas to pursue

- Use gradients preconditioned by Adam variances in a more principled noise scale (they report mixed results)
- Measure the noise scale for large Transformers and use it to correct compute in scaling laws
- Tune learning rate automatically by holding the noise scale constant

## Similar papers

- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [AI and Compute](https://openai.com/index/ai-and-compute/)
- [Scaling Laws for Autoregressive Generative Modeling](https://arxiv.org/abs/2010.14701)
