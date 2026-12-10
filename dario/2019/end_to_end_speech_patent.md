# [US10332509B2: End-to-end speech recognition](https://patents.google.com/patent/US10332509B2/en)

## Meta

* Patent    - US10332509B2 (Granted, CPC G10L15/16)
* Year      - 2019 (Granted Jun 25, 2019; US Filed Nov 21, 2016; Priority Nov 25, 2015)
* Assignee  - Baidu USA LLC
* Inventors - Bryan Catanzaro, Jingdong Chen, Mike Chrzanowski, Erich Elsen, Jesse Engel, Christopher Fougner, Xu Han, Awni Hannun, Ryan Prenger, Sanjeev Satheesh, Shubhabrata Sengupta, Dani Yogatama, Chong Wang, Jun Zhan, Zhenyao Zhu, Dario Amodei
* One liner - Train one neural network from spectrograms to characters, made trainable by short-utterances-first ordering, batch normalization in recurrent layers and a GPU version of the CTC loss.
* Model     - 1-3 convolution layers (time, or time and frequency) + 1-7 recurrent layers (simple RNN or GRU) + fully connected, CTC output
* Datasets  - English (`11,940` h) and Mandarin (`9,400` h); tests on internal Baidu sets, WSJ, LibriSpeech, VoxForge, CHiME
* Baselines - `Deep Speech 1`; human transcribers; shallower and unnormalized variants

## What problem does it solve?

- Speech pipelines stack many hand-engineered parts and must be rebuilt for each language
- Deep recurrent networks are hard to optimize, and long utterances make early training unstable
- Utterances differ in length, and computing the loss on the CPU forces large data transfers off the GPU

## How does it solve it?

### Claimed method flow

1. Turn each labelled utterance into spectrogram frames and form minibatches
2. In at least the first epoch, visit them in increasing order of difficulty (claim 9: length). Later order is free
3. Run convolution layers and several recurrent layers, with batch normalization in at least one recurrent layer
4. Output character probabilities and compare with the transcript (claim 12: CTC loss)
5. Compute the CTC gradient on the GPU from a forward and a backward matrix (claims 12 and 17)
6. Update the weights by back-propagation

### Flow diagram

```mermaid
flowchart TD
    A["Raw audio and noisy transcripts"] --> B["Align, cut into short utterances, filter bad ones"]
    B --> C["Add noise to some utterances"]
    C --> D["First epoch: short to long (SortaGrad)"]
    D --> E["Convolutions over time and frequency"]
    E --> F["Recurrent layers with sequence-wise batch norm"]
    F --> G["Character probabilities"]
    G --> H["CTC loss and gradient on the GPU"]
    H --> I["Synchronous SGD across GPUs"]
    I --> E
```

- In the patent: [FIG. 1](https://patents.google.com/patent/US10332509B2/en) shows the architecture, FIG. 11-12 the GPU CTC passes, FIG. 13 the data pipeline (figures not copied: no Creative Commons licence)

### Algorithm

```python
def train(speech_network, utterances, epochs):
    for epoch in range(epochs):
        minibatches = make_minibatches(utterances)
        if epoch == 0:
            # Long utterances tend to give large gradients, which can blow up
            # the recurrent state while the weights are still near random
            minibatches.sort(key=longest_utterance_length)
        else:
            shuffle(minibatches)

        for audio_frames, transcripts in minibatches:
            hidden = speech_network.convolutions(audio_frames)
            for layer in speech_network.recurrent_layers:
                # Normalize only the input from below, with mean and variance over the whole
                # utterance: per-time-step statistics did not work with sequential dependence
                from_below = layer.batch_norm(layer.input_weights @ hidden)
                hidden = layer.run_over_time(from_below, layer.recurrent_weights)
            char_log_probs = log_softmax(speech_network.output_layer(hidden))
            gradient = ctc_gradient_on_gpu(char_log_probs, transcripts)  # no copy to CPU
            speech_network.backpropagate(gradient)


def ctc_gradient_on_gpu(char_log_probs, transcripts):
    results = []
    for log_probs, transcript in zip(char_log_probs, transcripts):  # one thread block each
        # Log-probabilities (log of a probability) avoid numbers underflowing to zero
        forward = forward_pass(log_probs, transcript)    # paths from the start to each cell
        backward = backward_pass(log_probs, transcript)  # paths from each cell to the end
        combined = forward + backward                    # adding logs joins the two halves
        # Each column is one time step; sum rows that carry the same character (key-value reduce)
        per_char = [sum_by_character(column, transcript) for column in combined.columns]
        results.append(turn_into_gradient(per_char, log_probs))
    return results
```

### Equations

- Sequence-wise BatchNorm: `h[t] = f(B(W @ below[t]) + U @ h[t-1])`
- `B(x) = gamma * (x - mean(x)) / sqrt(var(x) + eps) + beta`; `gamma`, `beta` are learned
- CTC loss: `-log(sum of probabilities of all frame alignments that spell the transcript)`

### Model

- Largest English recurrent models are about `100M` parameters
- English outputs characters or non-overlapping bigrams (`th, e, space, ca, t`); Mandarin about `6,000` characters

## How is this patent novel?

- Claims the training recipe: difficulty-ordered first epoch plus recurrent batch normalization
- Claims a way to compute CTC entirely on the GPU, which removes the transfer bottleneck
- Handles two very different languages with the same design, learning from data what was hand-built
- Sister patent [US10319374B2](https://patents.google.com/patent/US10319374B2/en) claims the deployed transcription side

## List of experiments

- **Depth and BatchNorm:** error on dev and train with `1` to `7` recurrent layers at fixed parameter count
- **SortaGrad:** sorted vs unsorted first epoch, with and without BatchNorm
- **Cell type:** simple RNN vs GRU across depths and model sizes
- **Convolution layout:** `1-3` layers, 1D vs 2D, on regular and noisy dev sets
- **Stride and output units:** unigrams vs bigrams, with and without a language model
- **Language model, data size, model size:** effect on word error rate (WER, word edit distance over reference length) or character error rate (CER)
- **Benchmarks:** against `Deep Speech 1` and humans on read, accented, noisy and Mandarin speech

### Why the results come out this way

```mermaid
flowchart LR
    A["Long utterances first"] --> B["Large gradients"]
    B --> C["Unstable recurrent state"]
    D["Short utterances first"] --> E["Stable early training"]
    F["Bigram outputs"] --> G["Shorter output sequence"]
    G --> H["Larger stride and fewer recurrent steps"]
    I["More and varied data"] --> J["Covers more accents and noise"]
    J --> K["Lower error"]
    L["Bigger model"] --> M["Uses more of the patterns in the data"]
    M --> K
```

- SortaGrad improves training stability and error, because long utterances tend to have larger gradients and can make RNN states explode early (authors' explanation, with ablation)
- BatchNorm helps deep networks more than shallow ones: shown by ablation, no reason given
- GRU beats the simple RNN at small size; the authors point to long-term dependencies in speech (authors' explanation). The reversal at large size has no stated reason
- 2D convolution helps, mostly on noisy data (ablation). Frequency convolution is meant to model variation between speakers (authors' explanation); the noise gain itself is not explained
- Bigrams tolerate larger strides because the output sequence is shorter (authors' explanation)
- The language model helps less as the network deepens, hypothesized to be because the network learns an implicit language model (authors' explanation)
- The language model helps English more than Mandarin because one Chinese character carries more information than one English letter (authors' explanation)
- Accented speech improves with more accented training data and a model able to use it (authors' explanation)
- Only part of the data gets added noise because too much makes optimization harder (authors' explanation)
- Humans still do better on noisy speech: no reason given

### Ablation Studies

- BatchNorm on or off, SortaGrad on or off, convolution layout, stride and bigrams, language model on or off

### Efficiency analysis

- Time per epoch with CTC on GPU vs CPU, all-reduce time against OpenMPI, and weak scaling across GPUs
- CTC on the CPU used up interconnect bandwidth, which limited scaling; hence the GPU version (authors' explanation)

## Preliminaries

### CTC (Connectionist Temporal Classification)

- Adds a "blank" symbol and sums over all alignments, so no per-frame labels are needed

### All-reduce

- Every GPU ends up with the sum of all GPUs' gradients; here done with a ring-based exchange

## GPU hours

- Not reported; training takes 3 to 5 days on nodes with 8 Titan X GPUs

## Key takeaways

- Much of "end-to-end works" is optimization craft: ordering, normalization, fast loss computation
- Data quality filtering is part of the method, since failed alignments feed wrong labels
- Scaling data and model together is what removes hand-engineering

## What I still do not understand?

- Is SortaGrad's benefit only about gradient size, or also easier alignment learning on short clips?
- How broad would "difficulty metric" be read beyond utterance length?

## Ideas to pursue

- Compare SortaGrad with gradient clipping and warm-up on modern speech models
- Try other difficulty metrics (noise level, current loss) and see which controls stability

## Similar papers

- [Deep Speech 2: End-to-End Speech Recognition in English and Mandarin](https://arxiv.org/abs/1512.02595)
- [US10319374B2: Deployed end-to-end speech recognition](https://patents.google.com/patent/US10319374B2/en)
- [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162)
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
