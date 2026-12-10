# [US10832120B2: Systems and methods for a multi-core optimized recurrent neural network](https://patents.google.com/patent/US10832120B2/en)

## Meta

* Patent    - US10832120B2 (Granted, CPC G06N3/02)
* Year      - 2020 (Granted Nov 10, 2020; US Filed Apr 5, 2016; Priority Dec 11, 2015)
* Assignee  - Baidu USA LLC
* Inventors - Gregory Diamos, Awni Hannun, Bryan Catanzaro, Dario Amodei, Erich Elsen, Jesse Engel, Shubhabrata Sengupta
* One liner - Shape the wiring of a recurrent network to match the processor's memory hierarchy, so less time goes to moving data and waiting between cores (`MBSP-RNN`).
* Model     - Recurrent network of neuron "modules": dense and fast inside a module, sparse, slower and delayed between modules
* Datasets  - Not mentioned (end-to-end speech recognition is named as an application)
* Baselines - Conventional fully connected RNN with the same parameter count (claimed comparison)

## What problem does it solve?

- In a standard RNN layer every neuron feeds every neuron at the next time step, so cores must exchange data and synchronize at every step
- The background cites processors where communication costs about 80 times, and global synchronization about 6 million times, more than computation
- Large minibatches reuse weights better but need more memory, help training more than real-time use, and do not raise the weight update rate

## How does it solve it?

### Claimed system and method flow

1. Describe the processor as a hierarchy (`MBSP`, multi-bulk-synchronous-parallel): per level, core count, memory size, bandwidth, latency and synchronization cost
2. Map each level of the RNN hierarchy to a processor memory level and group neurons into modules (claims 1, 10, 19)
3. Size modules so their parameters fit in that level's memory
4. Connect modules so communication and synchronization cost roughly as much as computation; prune connections to get there (claims 2-5)
5. Between modules, use sparse connections, less frequent updates and time delays (claims 6, 7, 11-13)
6. Optional patterns: parallel prefix over time segments, fast and slow modules, a permute module between layers (claims 8, 9, 14-18)

### Flow diagram

```mermaid
flowchart TD
    A["Measure processor hierarchy: cores, memory, bandwidth, sync cost"] --> B["Group neurons into modules"]
    B --> C["Fit module parameters into that memory level"]
    C --> D["Connect modules: sparse, slow, delayed"]
    D --> E["Balance compute, communication and sync costs"]
    E --> F["Prune connections where cost is too high"]
    F --> G["Run MBSP-RNN on the processor"]
```

### Architecture diagram

```mermaid
flowchart LR
    X["Input at time t"] --> M1["Module 1: dense, every step"]
    X --> M2["Module 2: dense, every step"]
    M1 -- "sparse, every few steps, delayed" --> M2
    M2 -- "sparse, every few steps, delayed" --> M1
    M1 --> O["Layer output: module outputs joined"]
    M2 --> O
```

- In the patent: [FIG. 3A](https://patents.google.com/patent/US10832120B2/en) shows two modules with slow delayed links, FIG. 3B an example machine hierarchy, FIG. 5 fast and slow modules
- In the patent: FIG. 6 shows the parallel prefix pattern, FIG. 7 the permute module (figures not copied: no Creative Commons licence)

### Algorithm

```python
def run_layer(inputs_over_time, modules, update_every, delay_steps):
    history = []                                    # outputs of every module at every step
    for step, layer_input in enumerate(inputs_over_time):
        # Cheap part: each module only talks to itself, so no core has to wait for another
        states = {
            module: module.input_weights @ layer_input[module]
            + module.own_weights @ previous_output(history, module)
            for module in modules
        }
        for module in modules:
            for other in module.connected_modules:  # only a few others: less bandwidth
                if step % update_every == 0:        # slow link: skip most synchronizations
                    # Read an older output, so the sender's data has time to arrive
                    # while this core keeps computing
                    old_output = output_at(history, other, step - delay_steps)
                    states[module] += module.weights_from[other] @ old_output
        history.append({module: nonlinearity(state) for module, state in states.items()})
    return concatenate_modules(history)
```

### Equations

- Standard RNN layer: `h[l, t] = f(W h[l-1, t] + U h[l, t-1] + b)`
- Module level 0: input from the layer below plus the module's own previous output
- Higher levels: `level_m = level_(m-1) + sum over other modules of U @ gate(t, output[t-d])`
- `gate(t, x) = x` if `t mod delay == 0`, else `0` (this is the slow update)

### Model

- Hierarchy of modules; weights reused across time steps, samples or connections to avoid reloading from off-chip memory
- Example machine in the text (illustrative only): `24` cores with `128` threads each

## How is this patent novel?

- Treats the network's connectivity as something to design from the hardware's costs, not just to implement on it
- Combines sparsity, update rate and delay as three separate knobs on communication and synchronization
- Adds ways to parallelize across time itself (parallel prefix over segments), which plain recurrence forbids

## List of experiments

- No experimental section, datasets or results tables found in the patent text
- The abstract claims MBSP-RNNs match a conventional RNN with equal parameter count, and beat it for a fixed compute budget on applications such as speech recognition; the text gives no setup for that

### Why the results come out this way

```mermaid
flowchart LR
    A["All-to-all links between time steps"] --> B["Heavy data movement and a sync every step"]
    B --> C["Cores sit waiting"]
    D["Sparse links"] --> E["Less bandwidth and fewer weights per module"]
    F["Slow and delayed links"] --> G["Fewer syncs, overlapped with compute"]
    E --> H["More of the time spent computing"]
    G --> H
    H --> I["Bigger or faster model for the same budget (claimed)"]
```

- No measured results to explain; these are the reasons the patent gives for the design
- Expected to run faster, because sparse links cut bandwidth and the weights each module must hold (authors' explanation)
- Fewer stalls, because a delay of several steps gives the data time to arrive while other work continues (authors' explanation)
- Fast modules exchange information only through slow modules, which limits global communication (authors' explanation)
- Accuracy could hold despite fewer links if many functions can be computed with infrequent long-range communication (authors' assumption, not tested in the text)

### Ablation Studies

- None reported

### Efficiency analysis

- Analytical only: balancing conditions between memory capacity, computation, communication and synchronization; no measured timings

## Preliminaries

### Bulk synchronous parallel model

- Cores compute, exchange data, then wait at a barrier; the barrier and exchange are pure overhead. `MBSP` nests this at each level of the memory hierarchy

### Arithmetic intensity

- Arithmetic done per byte moved; low intensity means memory, not the processor, sets the speed

## GPU hours

- Not mentioned

## Key takeaways

- On modern chips, waiting and moving data cost far more than arithmetic, so architectures should be judged per unit of compute budget, not per parameter
- Not every connection needs to be instantaneous or exact
- The performance claims should be read as claims: no evidence is given in the document

## What I still do not understand?

- How much accuracy is lost at a given sparsity and delay? Not quantified
- Claim 6 reuses weights across time steps, which ordinary RNNs already do; what exactly is added?

## Ideas to pursue

- Measure accuracy against delay and update rate on a real speech set and a real GPU
- Compare with state space models and block-sparse attention, which also reshape dependencies for hardware

## Similar papers

- [Deep Speech 2: End-to-End Speech Recognition in English and Mandarin](https://arxiv.org/abs/1512.02595)
- [US10332509B2: End-to-end speech recognition](https://patents.google.com/patent/US10332509B2/en)
- [US10319374B2: Deployed end-to-end speech recognition](https://patents.google.com/patent/US10319374B2/en)
