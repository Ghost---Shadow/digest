# [Deep Speech 2: End-to-End Speech Recognition in English and Mandarin](https://arxiv.org/abs/1512.02595)

## Meta

* Journal   - ICML 2016 ([PMLR 48](https://proceedings.mlr.press/v48/amodei16.html)) / arXiv (2015)
* Year      - 2015
* Author    - Baidu Research (Dario Amodei, Rishita Anubhai, Eric Battenberg, Carl Case, ..., Jun Zhan, Zhenyao Zhu; alphabetical)
* Code      - Not mentioned
* Slides    - 
* One liner - Scales a spectrogram-to-characters CTC network (deeper RNNs, more data, HPC training) to near or above crowdworker accuracy on several benchmarks, in English and Mandarin.
* Model     - 2D convolutions + 7 bidirectional simple RNN layers + fully connected, `100M` parameters (best English)
* Datasets  - Train: `11,940` h English, `9,400` h Mandarin; test: WSJ, LibriSpeech, VoxForge, CHiME, internal Baidu sets
* Baselines - Deep Speech 1 (DS1); Amazon Mechanical Turk transcribers and Mandarin human labelers

## What problem does it solve?

- Classic ASR pipelines stack many hand-engineered parts (features, acoustic, pronunciation and language models, speaker adaptation)
- These are hard to build and tune, especially for a new language, and often need per-application systems
- Larger end-to-end models and datasets are slow to train and hard to serve with low latency

## How does it solve it?

### Flow diagram

```mermaid
flowchart LR
    A["Long raw recordings"] --> B["Align, segment and filter"]
    B --> C["Add noise to some utterances"]
    C --> D["Train with CTC, short utterances first"]
    D --> E["Synchronous SGD on 8 or 16 GPUs"]
    E --> F["Beam search with n-gram language model"]
    F --> G["Transcript"]
    D --> H["Unidirectional variant for online use"]
    H --> I["Batch Dispatch serving on GPU"]
    I --> F
```

### Architecture diagram

```mermaid
flowchart TD
    A["Spectrogram"] --> B["1 to 3 convolution layers (time, or time and frequency), strided"]
    B --> C["Stack of bidirectional RNN or GRU layers"]
    C --> D["Fully connected layer"]
    D --> E["Softmax over characters or bigrams, plus blank"]
    E --> F["CTC loss"]
    G["Sequence-wise BatchNorm"] --> C
    H["Online model: forward-only RNNs, then row convolution"] --> D
```

- In the paper: [Figure 1](https://arxiv.org/abs/1512.02595) shows the network, and [Figure 3](https://arxiv.org/abs/1512.02595) the row convolution reading a few future time steps

### Training flow

1. Input: spectrogram of power-normalized audio
2. 1-3 convolution layers (time, or time + frequency), with striding
3. Stack of recurrent layers (simple RNN or GRU) with sequence-wise BatchNorm
4. Fully connected layer, softmax over graphemes + blank (about `6000` characters for Mandarin)
5. CTC loss, trained from scratch with no frame alignments
6. **SortaGrad:** first epoch goes from short to long utterances, then random order
7. Add noise to `40%` of utterances
8. Synchronous SGD on 8 or 16 GPUs, Nesterov momentum `0.99`, 20 epochs

### Inference

1. Beam search combining the CTC network with an external 5-gram language model (beam `500` English, `200` Mandarin)
2. For online use: forward-only RNNs + **row convolution** to peek at a little future context
3. **Batch Dispatch:** batch concurrent user streams, starting the next batch as soon as the previous one ends
4. 16-bit arithmetic and pruned beam search

### Algorithm

```python
# SortaGrad: short utterances have smaller, safer gradients, so start with them
minibatches = sort_by_longest_utterance(minibatches)

for epoch in range(20):
    for audio_clips, transcripts in minibatches:
        # noise on a minority of clips: robustness without making optimization too hard
        augmented_clips = add_noise_to_some(audio_clips, fraction=0.4)
        # striding cuts the number of time steps, so the recurrent layers are cheaper
        features = convolution_layers(spectrogram(augmented_clips))

        for layer in recurrent_layers:
            # normalize only the input from the layer below, with statistics over the
            # whole sequence; normalizing each time step did not help optimization
            normalized_input = sequence_batch_norm(layer.input_weights @ features)
            features = layer.run_over_time(normalized_input, layer.recurrent_weights)

        character_probabilities = softmax(output_layer(features))
        # CTC sums over every alignment, so no frame-level labels are needed
        loss = ctc_loss(character_probabilities, transcripts)

        # synchronous updates: reproducible, so bugs are easier to find
        gradients = all_reduce(backpropagate(loss))
        nesterov_sgd_step(gradients)

    shuffle(minibatches)   # the length ordering is only for the first epoch
```

### Equations

- CTC: `L = -log sum_{l in Align(x,y)} prod_t p(l_t | x)`
- Sequence-wise BatchNorm: `h_t = f(B(W h_t^{l-1}) + U h_{t-1})`
- Decoding: `Q(y) = log p_ctc(y|x) + alpha * log p_lm(y) + beta * word_count(y)`
- Row convolution: `r_{t,i} = sum_{j=1}^{tau+1} W_{i,j} h_{t+j-1,i}`

### Model

- Clipped ReLU `min(max(x,0),20)`
- English outputs non-overlapping bigrams (`the cat` -> `th, e, space, ca, t`) so stride 3 still works
- Deployed Mandarin model: 5 forward-only recurrent layers of `2560` units, row convolution (`tau=19`), one FC layer

## How is this paper novel?

- Shows BatchNorm on very deep simple RNNs improves final generalization, not just convergence speed
- SortaGrad curriculum, bigram outputs and row convolution
- One recipe for two very different languages with essentially no expert language knowledge
- Full stack: custom all-reduce, GPU CTC, memory allocator and serving kernels

## List of experiments

- **English benchmarks:** WER of DS2, DS1 and Turkers on WSJ eval'92/'93, LibriSpeech clean/other, four VoxForge accent groups and CHiME clean/real/simulated noise, with no per-test-set tuning
- **Internal Baidu test (`3,300` utterances):** DS2 vs DS1 on mixed accented, noisy, spontaneous and conversational speech
- **Mandarin architectures:** CER on a dev set and a noisy test set while adding recurrent layers, BatchNorm and 2D convolution
- **Mandarin vs humans:** a group of 5 labelers on `100` utterances, one labeler on `250`
- **Model size and data size:** WER on regular and noisy dev sets as each is scaled
- **Systems:** multi-GPU scaling, all-reduce and CTC implementations, serving latency, deployed vs research model accuracy

### Why the results come out this way

```mermaid
flowchart TD
    A["HPC training: runs take days"] --> B["More architectures tried"]
    B --> C["Deeper, larger models"]
    D["More hours of varied speech"] --> E["Lower error as data grows"]
    C --> E
    F["BatchNorm and SortaGrad"] --> G["Deep RNNs optimise stably"]
    G --> C
    H["Deep RNNs on large data"] --> I["Strong implicit language model"]
    I --> J["External language model adds less"]
    K["Real noise and accents"] --> L["Less like the training conditions"]
    L --> M["Still behind humans"]
```

- **DS2 beats DS1:** more data, more capacity (mostly depth) and faster iteration. `(authors' explanation)`, with each factor supported by its own sweep `(ablation)`
- **More data keeps helping:** probably because it covers more speakers, noise, rooms and microphones. `(authors' explanation)`, a stated hypothesis they could not test
- **BatchNorm helps deep nets and hurts shallow ones:** deep RNNs are hard to optimize, and normalizing shields each layer from shifting input statistics. The paper does not explain the harm to shallow ones. `(authors' explanation)` plus the depth sweep `(ablation)`
- **SortaGrad helps:** long utterances give large gradients under a fixed learning rate and can blow up the RNN state early. `(authors' explanation)`, offered as a suspicion
- **GRU beats simple RNN at small size:** speech has long-term dependencies that gating can hold. `(authors' explanation)`
- **Simple RNN does slightly better at large size:** no reason given, and the two compared nets also differ in convolution layers. `(my reading)`
- **2D convolution helps most on noisy speech:** convolving over frequency models speaker-to-speaker spectral variation compactly. `(authors' explanation)`, citing earlier work
- **Bigrams tolerate longer strides:** CTC needs a time step per output symbol, and bigrams mean fewer symbols. `(authors' explanation)`
- **Language model helps less for deeper nets:** the network has learned more language itself. `(authors' explanation)`, a hypothesis
- **Language model helps less in Mandarin:** one Chinese character carries more information than one English letter. `(authors' explanation)`
- **Forward-only with row convolution holds up:** only a little future context is needed, and the recurrent layers already supply good features. `(authors' explanation)`, a conjecture
- **Wider gap to humans on real than simulated noise:** no reason given. Training augments by adding noise to audio, which resembles the simulated case more. `(my reading)`

- In the paper: [Figure 2](https://arxiv.org/abs/1512.02595) shows training curves with and without BatchNorm for a shallow and a deep net

### Ablation Studies

- **BatchNorm:** with and without, across recurrent depth at a fixed parameter count
- **SortaGrad:** sorted vs unsorted first epoch, with and without BatchNorm
- **GRU vs simple RNN:** by depth at fixed size, and again at larger sizes
- **Convolutions:** 1-3 layers, time only vs time and frequency, on clean and noisy dev sets
- **Stride and bigrams:** unigram vs bigram outputs at strides 2-4, with and without the language model
- **Language model:** gain at shallow vs deep, in both languages
- **Data:** random subsets from `120` to `12,000` hours

### Efficiency analysis

- Training time compared with one GPU and with the previous system
- Weak scaling as GPUs are added with the batch per GPU held fixed
- Custom all-reduce vs OpenMPI: faster because it avoids extra CPU/GPU copies
- CTC on GPU vs CPU: removes large activation transfers that limited scaling
- Serving latency (median and 98th percentile) by number of streams on a Quadro K1200; batching helps because weights are loaded once per batch
- 16-bit inference: no measurable accuracy change, as no weight updates are needed
- Pruned Mandarin beam search: far fewer language model lookups at little accuracy cost

## Preliminaries

### CTC (Connectionist Temporal Classification)

- Sums over all alignments of a transcript to audio frames (using a blank symbol), so no frame-level labels are needed

### WER / CER

- Edit distance (insertions, deletions, substitutions) divided by reference length, over words or characters

## GPU hours

- Not reported directly. Setup: 8 or 16 Titan X GPUs for 3-5 days per model, so roughly `600-1,900` GPU hours per run (my estimate).

## Key takeaways

- Data, model size and compute give predictable gains: an early scaling-law style observation
- Faster experiments are themselves a research advantage
- Architecture choices that win at small size (GRU) may not win at large size
- Clean read speech is near solved here; real noise and accents still trail humans, likely because training covers them less well

## What I still do not understand?

- Table 11 compares `18M-100M` models but its caption says all have about `35M` parameters; likely a caption error
- The introduction and the deployment section give slightly different tail latencies
- How much of the DS1 to DS2 gain comes from data vs architecture on the same test sets?

## Ideas to pursue

- Fit a power law to the data and model size sweeps and compare exponents with LLM scaling laws
- Replicate SortaGrad on modern variable-length sequence training
- Check whether row convolution style limited lookahead helps streaming Transformers

## Similar papers

- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565)
