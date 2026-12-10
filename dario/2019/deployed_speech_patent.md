# [US10319374B2: Deployed end-to-end speech recognition](https://patents.google.com/patent/US10319374B2/en)

## Meta

* Patent    - US10319374B2 (Granted, CPC G10L15/16)
* Year      - 2019 (Granted Jun 11, 2019; US Filed Nov 21, 2016; Priority Nov 25, 2015)
* Assignee  - Baidu USA LLC
* Inventors - Bryan Catanzaro, Jingdong Chen, Mike Chrzanowski, Erich Elsen, Jesse Engel, Christopher Fougner, Xu Han, Awni Hannun, Ryan Prenger, Sanjeev Satheesh, Shubhabrata Sengupta, Dani Yogatama, Chong Wang, Jun Zhan, Zhenyao Zhu, Dario Amodei
* One liner - Make an end-to-end speech recognizer servable online: forward-only recurrent layers plus a "row convolution" that peeks slightly ahead, with language-model decoding and batched GPU serving.
* Model     - Convolution layers + recurrent layers + row convolution + fully connected, trained with CTC (the `Deep Speech 2` system)
* Datasets  - English (`11,940` h) and Mandarin (`9,400` h) speech for training; deployment experiments use the Mandarin system
* Baselines - The non-deployable research system; other matrix multiply libraries (Nervana Systems, NVIDIA cuBLAS)

## What problem does it solve?

- Bidirectional recurrent networks need the whole utterance before they can transcribe the first word, so they cannot stream
- Large networks are expensive to run once per user, and GPUs are poorly used on one request at a time
- Usual loudness (power) normalization also needs the whole utterance in advance

## How does it solve it?

### Claimed system and method flow

1. Receive audio from a user and cut it into spectrogram frames (frequency content per short time slice)
2. Pass frames through convolution layers, then recurrent layers
3. A **row convolution** layer mixes the current recurrent features with a few future ones (claims 1 and 11)
4. The network outputs a probability for each character
5. A search combines these probabilities with a language model to pick the transcription
6. Training of that network used minibatches with batch normalization on recurrent pre-activations (claim 1)
7. Claim 16 is broader: any recurrent layer whose output uses a context of future hidden states

### Flow diagram

```mermaid
flowchart TD
    A["User audio streams in"] --> B["Normalize loudness with training-set statistics"]
    B --> C["Spectrogram frames"]
    C --> D["Batch Dispatch: group chunks from many users"]
    D --> E["Convolution layers"]
    E --> F["Forward-only recurrent layers"]
    F --> G["Row convolution: small look-ahead"]
    G --> H["Character probabilities"]
    H --> I["Pruned beam search with n-gram language model"]
    I --> J["Transcription"]
```

- In the patent: [FIG. 7](https://patents.google.com/patent/US10319374B2/en) shows the row convolution with a future context of 2; FIG. 8 the unidirectional transcription method
- In the patent: FIG. 14 and 15 show batch sizes and latency under load; FIG. 16 compares multiply kernels (figures not copied: no Creative Commons licence)

### Algorithm

```python
def transcribe(audio_chunk, speech_network, ngram_language_model, train_set_stats):
    # Statistics come from the training set because the full utterance is not available yet
    audio_chunk = normalize_loudness(audio_chunk, train_set_stats)
    frames = spectrogram(audio_chunk)

    features = speech_network.convolutions(frames)
    # Forward-only: never needs audio that has not arrived
    features = speech_network.forward_recurrent_layers(features)
    # Weighted sum over the current step and a few future steps, one weight row per neuron
    features = speech_network.row_convolution(features, future_steps=19)
    char_probs = softmax(speech_network.output_layer(features))

    beams = [""]
    for probs_now in char_probs:
        # Only try the most likely characters (cumulative probability 0.99, at most 40):
        # asking the language model about every Mandarin character is too slow to deploy
        likely_chars = smallest_set_reaching(probs_now, total=0.99, max_size=40)
        beams = extend_and_rank(beams, likely_chars, probs_now, ngram_language_model)
    return beams[0]


def batch_dispatch(incoming_requests, gpu_engine):
    while True:
        # Eager: start with whatever is waiting as soon as the GPU is free,
        # instead of holding requests back to build a bigger batch
        waiting = incoming_requests.take_all()
        gpu_engine.forward(pack_into_matrix(waiting))   # half precision
```

### Equations

- Row convolution: `r[t, i] = sum over j = 1..tau+1 of W[i, j] * h[t+j-1, i]` (`tau` = future steps, `i` = neuron)
- Decoding score: `Q(text) = log p_ctc(text|audio) + alpha * log p_lm(text) + beta * word_count(text)`
- `log p` is a log-probability; `alpha` and `beta` are tuned on a development set

### Model

- Deployed Mandarin network: 5 forward-only recurrent layers of `2560` units, one row convolution (`tau = 19`), one fully connected layer of `2560` units

## How is this patent novel?

- Places the look-ahead in a cheap layer above forward-only recurrence, instead of a backward pass over the whole utterance
- Ties the model design (what it needs to see) to the serving design (how requests are batched on a GPU)
- Same specification as [US10332509B2](https://patents.google.com/patent/US10332509B2/en); the claims here cover transcription, not training

## List of experiments

- **Research vs deployed system:** character error rate (CER, character edit distance over reference length) on a held-out Mandarin set of `2,000` utterances
- **Latency under load:** median and 98th percentile time from end of utterance to transcript, as concurrent streams vary, on one Quadro K1200
- **Batching behaviour:** how often a request lands in each batch size, at `10` to `30` concurrent streams
- **Matrix multiply kernel:** speed of the custom half-precision kernel against Nervana Systems and cuBLAS, `2560x2560` matrix, batch sizes `1` to `10`
- **Character pruning:** language model lookups and CER with and without pruning

### Why the results come out this way

```mermaid
flowchart LR
    A["One request at a time"] --> B["All weights reloaded from memory for each user"]
    B --> C["Memory bandwidth limits speed"]
    D["Batch Dispatch"] --> E["Weights loaded once, shared across users"]
    E --> F["More arithmetic per byte read"]
    F --> G["Latency stays low as load rises"]
    H["Half precision weights"] --> I["Less data to stream"]
    I --> G
    J["Prune unlikely characters"] --> K["Far fewer language model lookups"]
    K --> L["Search fast enough to deploy"]
```

- Batching helps more as load rises, because work shifts into larger batches that reuse the loaded weights (authors' explanation)
- Eager batching gives lower end-user latency than waiting, though it computes less efficiently: the patent reports it proved best, with no further mechanism (authors' explanation)
- Half precision leaves accuracy unchanged because deployment never updates weights, so it is less sensitive to precision (authors' explanation)
- The custom kernel wins at small batches, which are bandwidth bound; it loses efficiency as the second matrix stops fitting in the L1 cache (authors' explanation)
- Pruning costs little accuracy: presumably most probability sits on a few characters at each step (my reading)
- The deployed system is slightly worse than the research one; the patent lists the changes (forward-only design, 16-bit, batching, pruning) but does not say which causes the gap

### Ablation Studies

- No separate removal study for the deployment parts; pruning and half precision are each checked for their effect on accuracy
- Training-side ablations (batch normalization, utterance ordering, convolution layout) are in the shared specification

### Efficiency analysis

- Measures latency, batch sizes, kernel throughput and language model lookup counts, as listed above

## Preliminaries

### CTC (Connectionist Temporal Classification)

- Network emits a character or a "blank" at every time step; the probability of a transcript sums over all alignments that collapse to it

### Beam search

- Keeps only the best few partial transcripts at each step instead of all possible ones

## GPU hours

- Not mentioned; training nodes had 8 Titan X GPUs, deployment tests used one Quadro K1200

## Key takeaways

- Deployability is an architecture constraint: a model that needs the future cannot stream
- A little future context is enough, so it can be a thin layer rather than a second recurrent direction
- Serving cost is mostly moving weights, so batching and smaller number formats pay off

## What I still do not understand?

- Why put the row convolution above all recurrent layers and not lower? The text gives no comparison
- How much of the accuracy gap comes from forward-only recurrence alone?

## Ideas to pursue

- Compare row convolution with limited-lookahead attention in a streaming Transformer
- Learn how far ahead to look per utterance, trading latency for confidence

## Similar papers

- [Deep Speech 2: End-to-End Speech Recognition in English and Mandarin](https://arxiv.org/abs/1512.02595)
- [US10332509B2: End-to-end speech recognition](https://patents.google.com/patent/US10332509B2/en)
- [US10832120B2: Multi-core optimized recurrent neural network](https://patents.google.com/patent/US10832120B2/en)
