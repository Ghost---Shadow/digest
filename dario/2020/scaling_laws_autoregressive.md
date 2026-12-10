# [Scaling Laws for Autoregressive Generative Modeling](https://arxiv.org/abs/2010.14701)

## Meta

* Journal   - arXiv
* Year      - 2020
* Author    - OpenAI, Johns Hopkins University (Tom Henighan, Jared Kaplan, Mor Katz, ..., Dario Amodei, Sam McCandlish)
* Code      - Not mentioned
* Slides    - 
* One liner - Images, video, image-text and math follow the same kind of scaling law as language: a power law plus a constant, with a similar compute-optimal model size exponent.
* Model     - Decoder-only autoregressive Transformers (sparse attention for most, dense for math)
* Datasets  - YFCC100M images, web-scraped video, curated image-text pairs, generated math problems, ImageNet (finetuning); language results reused from earlier work
* Baselines - Language scaling laws (Kaplan et al., GPT-3); classifiers trained from scratch on ImageNet

## What problem does it solve?

- Scaling laws were established mainly for language; unclear if they hold for other data
- Unclear whether a flattening loss curve means scale has stopped helping
- Unclear whether better pretraining loss carries over to downstream tasks and to extrapolation

## How does it solve it?

### Flow diagram

```mermaid
flowchart TD
    A["Images, video, image-text, math as token sequences"] --> B["Train Transformers of many sizes with one recipe"]
    B --> C["Fit loss = constant + power law vs model size and compute"]
    C --> D["Constant: read as entropy of the data"]
    C --> E["Power-law part: read as KL gap still to close"]
    B --> F["Best size at each compute budget"]
    B --> G["Finetune image models on ImageNet"]
    B --> H["Test math models on harder problems"]
```

- In the paper: [Figure 2](https://arxiv.org/abs/2010.14701) shows optimal model size against compute for every domain
- In the paper: [Figure 11](https://arxiv.org/abs/2010.14701) shows ImageNet finetuning, pretrained against from scratch

### Experimental flow

1. Turn each domain into a token sequence: raw RGB pixels at 8x8, 16x16, 32x32; VQ codes for 64x64 images and 16-frame video; text plus pixels; math as characters
2. Train many Transformer sizes with the same recipe, with only minor hyperparameter changes between domains
3. Fit `loss = constant + power law` against model size and against compute
4. Take the best loss at each compute level to find the optimal model size
5. Read the constant as the data entropy and the power-law part as the remaining model error
6. Finetune the image models on ImageNet, and test the math models on harder problems than they trained on

### Algorithm

```python
# model: a decoder-only Transformer (GPT-like) that predicts the next token
# token: a pixel colour value, a VQ image code, a piece of text or a character

def next_token_loss(model, tokens):
    # log-probability = log of the chance the model gave to the token that really came next
    # negated and averaged, this is the cross-entropy loss in nats per token
    return -model.log_probability_of_next_token(tokens).mean()

def training_compute(non_embedding_parameters, tokens_processed):
    # 2 for multiply-and-add, 3 to cover the forward and backward passes
    return 6 * non_embedding_parameters * tokens_processed

def analyse_domain(training_runs):
    # best loss reached at each compute level, over all model sizes
    frontier = lower_convex_hull([(run.compute, run.test_loss) for run in training_runs])

    # a constant is added because real data has randomness that no model can remove
    irreducible_loss, compute_scale, loss_exponent = fit(
        lambda compute, floor, scale, exponent: floor + (scale / compute) ** exponent,
        frontier)

    # which model size sits on the frontier tells you how to spend a budget
    size_scale, size_exponent = fit_power_law(
        [(point.compute, point.model_size) for point in frontier])
    return irreducible_loss, loss_exponent, size_exponent
```

### Equations

- Scaling law: `L(x) = L_inf + (x0 / x)^a_x`, where `x` is model size, compute or (sometimes) dataset size
- Interpretation: `L = S(True) + D_KL(True || Model)`; `L_inf` estimates the entropy `S`, the rest estimates the KL divergence
- Optimal size: `N_opt ∝ C^b` with `b` about 0.7 (0.64 to 0.75 across domains)
- Hence data processed `D ∝ C^(1 - b)`, roughly `D ∝ N^0.4`
- Infogain: `I(text, image) / L(text)`, between 0 and 1; fitted as `λ * log(N / N_c)`
- Multimodal training loss: `L = 9 * L_image + L_text` (weighting picked by a scan)

### Model

- Sparse attention alternating local-banded and fixed-stride layers for images and video
- Image, video and math models use narrower feed-forward and attention layers than the language models
- Preferred aspect ratio `d_model / n_layer` is much smaller than for language, i.e. deeper models (the text says about 10 in one place and about 5 in another)
- At least 250k steps, about `5e5` tokens per batch, linear warm-up then linear decay

## How is this paper novel?

- Same functional form and nearly the same optimal-size exponent across very different data
- Splits loss into an irreducible and a reducible part, and uses it to forecast the model needed for a target
- Smooth scaling of ImageNet classification even where the generative loss looks flat
- Adds information-theoretic scaling for image-text models (mutual information, infogain)

## List of experiments

- **Model size:** does test loss follow a power law plus constant in non-embedding parameters? All domains; nats per token
- **Compute:** same question against estimated training FLOPs (PF-days), and which size is optimal at each budget
- **Aspect ratio:** loss at fixed size while varying width over depth; images, math, text-to-image
- **Context position:** loss per pixel position and per video frame
- **Image resolution and encoding:** raw pixels at three resolutions and two VQ code grids; reducible loss per image
- **Individual images:** loss percentiles and single examples across model sizes on 32x32 images
- **ImageNet finetuning:** classification loss and top-1 error vs size, pretrained compared with from scratch
- **Multimodal:** mutual information and infogain in both directions (text-to-image, image-to-text)
- **Math extrapolation:** loss and accuracy across difficulty levels, inside and outside the training range, compared at equal training loss
- **Math dataset size:** best loss vs number of training tokens, with a fixed large model

### Why the results come out this way

```mermaid
flowchart TD
    A["Larger pretrained model"] --> B["Captures more of the last few bits of the data"]
    B --> C["Downstream classification keeps improving after generative loss flattens"]
    D["Tiny model, very long context"] --> E["Hard to attend or use positions"]
    E --> F["Falls behind the power law on images and video"]
    G["Larger math model"] --> H["Lower training loss"]
    H --> I["Better extrapolation"]
    J["Optimizer needs more than one pass in small models"] --> K["Compute trend and dataset trend appear to clash"]
```

- **ImageNet finetuning keeps improving** while the generative loss levels off: semantic information sits in the last bits near the entropy floor, and pretraining acts as a strong regularizer (authors' explanation). Evidence for the effect: from-scratch models overfit where pretrained ones keep improving (ablation)
- **Smallest models do worse than the trend** on high-resolution images and video: their context is about as long as their parameter count, so they struggle to attend to it or use positional embeddings (authors' explanation, stated as speculation)
- **Larger math models extrapolate better** only because they fit the training distribution better: at equal training loss, sizes perform about the same on harder tests (ablation)
- **Text-to-image shares more information than image-to-text:** pulling meaning out of pixels needs more processing than out of text (authors' explanation, speculative)
- **Compute and dataset-size trends conflict when extrapolated:** one pass over the data does not reach the minimum loss; larger models get closer, so the compute curve should eventually bend (authors' explanation, hypothesis)
- **Same optimal-size exponent across domains, deeper models preferred for images and math:** the paper gives no reason

### Ablation Studies

- **Blank captions or images:** mutual information measured with and without finetuning on partly blanked data
- **Individual math modules:** performance per problem type and per difficulty

### Efficiency analysis

- Optimal model size and the implied number of training tokens as compute grows
- Compute-scaling vs dataset-size scaling: where the two extrapolations conflict, with learning curves for 8x8 and 16x16 images

## Preliminaries

### VQ-VAE codes

- A separate autoencoder replaces an image by a small grid of discrete codebook indices
- Here 64x64 frames become 16x16 or 32x32 codes, which shortens the sequence the Transformer must model

### KL divergence

- Extra loss paid for using the model's distribution instead of the true one; zero only if they match

## GPU hours

- Not mentioned; compute is reported in PF-days

## Key takeaways

- Scaling laws are not specific to text
- Spend a growing budget mostly on larger models, not much longer training
- A loss close to its floor can still hide large gains in useful features
- Larger math models extrapolate better mainly because they fit the training distribution better
- The extrapolated trends must break somewhere: compute scaling eventually crosses the one-epoch dataset limit

## What I still do not understand?

- Why is the optimal-size exponent so similar across domains?
- How far can the fitted constant be trusted as the true entropy when the largest models did not converge?
- They did not correct compute for critical batch size here; how much would that move the exponents?

## Ideas to pursue

- Measure the critical batch size per domain and refit the optimal-size laws
- Test the authors' hypothesis that larger models approach one-epoch training
- Check whether the same fits hold for audio or biological sequences

## Similar papers

- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162)
- [Predictability and Surprise in Large Generative Models](https://arxiv.org/abs/2202.07785)
