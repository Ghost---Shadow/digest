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
batches = sort_by_length(batches)            # SortaGrad, epoch 0 only
for epoch in range(20):
    for audio, text in batches:
        h = conv(spectrogram(audio))
        for layer in rnn_layers:
            h = layer.step(batchnorm(layer.W @ h), layer.U)   # norm on input path only
        loss = ctc(softmax(fc(h)), text)
        all_reduce(grads(loss)); sgd_step()
    shuffle(batches)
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

English WER (%), no per-test-set tuning:

| Test set | DS1 | DS2 | Human |
|---|---|---|---|
| WSJ eval'92 | 4.94 | **3.60** | 5.03 |
| WSJ eval'93 | 6.94 | **4.98** | 8.08 |
| LibriSpeech test-clean | 7.89 | **5.33** | 5.83 |
| LibriSpeech test-other | 21.74 | 13.25 | **12.69** |
| VoxForge American-Canadian | 15.01 | 7.55 | **4.85** |
| VoxForge Indian | 45.35 | 22.44 | **22.15** |
| CHiME eval real | 67.94 | 21.79 | **11.84** |

- Internal Baidu test (`3,300` utterances): `24.01 -> 13.59`, **43.4%** relative improvement
- **Mandarin:** CER on noisy test drops from `15.41` (5-layer, 1 RNN) to **7.93** (9-layer, 7 RNN + BatchNorm + 2D conv)
- **Mandarin vs humans:** `3.7%` vs `4.0%` for a group of 5 (100 utterances); `5.7%` vs `9.7%` for one person (250 utterances)

### Ablation Studies

- **BatchNorm** (9 layers, dev WER): `10.83 -> 9.52`; it hurts the 1-RNN-layer net
- **SortaGrad:** `11.96 -> 10.83` without BatchNorm, `9.78 -> 9.52` with it
- **GRU vs simple RNN:** GRU wins at `38M` (`8.00` vs `10.56` at 3 recurrent layers); simple RNN slightly wins at `100M` (`7.73` vs `7.78`)
- **2D convolution:** noisy dev WER `19.36` (1-layer 1D) `-> 14.74` (3-layer 2D)
- **Stride 4:** WER `9.93` with bigrams vs `11.92` with unigrams (LM on)
- **Language model:** relative gain shrinks with depth (`48% -> 36%` English, `27% -> 23%` Mandarin)
- **Data:** about **40%** relative WER drop per 10x data; `29.23` at 120 h to `8.46` at 12,000 h

### Efficiency analysis

- **7x** speedup over the previous system; training takes 3-5 days instead of 3-6 weeks on one GPU
- Custom all-reduce gives **2.5x** faster full runs than OpenMPI; GPU CTC cuts training time `10-20%`
- Serving on a Quadro K1200: median **44 ms**, 98th percentile **70 ms** at 10 streams (intro says `67 ms`)
- Deployed model CER `6.10` vs research `5.81` (about 5% relative loss)
- Mandarin beam pruning makes LM lookup **150x** faster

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
- Clean read speech is near solved here; real noise and accents still trail humans

## What I still do not understand?

- Table 11 compares `18M-100M` models but its caption says all have about `35M` parameters; likely a caption error
- How much of the DS1 to DS2 gain comes from data vs architecture on the same test sets?

## Ideas to pursue

- Fit a power law to the data and model size tables and compare exponents with LLM scaling laws
- Replicate SortaGrad on modern variable-length sequence training
- Check whether row convolution style limited lookahead helps streaming Transformers

## Similar papers

- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565)
