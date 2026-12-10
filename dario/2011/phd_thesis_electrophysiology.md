# [Network-Scale Electrophysiology: Measuring and Understanding the Collective Behavior of Neural Circuits](https://dataspace.princeton.edu/handle/88435/dsp013f462544k)

## Meta

* Journal   - PhD dissertation, Princeton University (ProQuest 3481556)
* Year      - 2011
* Author    - Princeton University (Dario Amodei; advisors Michael J. Berry II and William Bialek)
* Code      - Not mentioned
* Slides    - 
* One liner - Build hardware and sorting that capture almost all ganglion cells in a retinal patch, then test statistical-physics models of their joint activity.
* Model     - Data-driven maximum entropy models, including the Ising model and newer ones
* Datasets  - Own multielectrode recordings of retinal ganglion cells
* Baselines - Ising model (for the newer models)

## What problem does it solve?

- Note based on the abstract only
- Complex behavior can emerge from large networks of simple elements, but collective neural behavior is hard to study in theory and experiment
- Theories of collective activity need recordings of (nearly) all cells in a circuit, at larger scale than before
- The retina is the test system

## How does it solve it?

1. Improve the multielectrode array so it records spikes from nearly all cells in a small patch of retina (about 0.5 x 0.5 mm)
2. Develop a new signal processing method to sort those spikes into more than 200 cells
3. Check with cell labeling that the recording really covers nearly all cells in the patch
4. Fit maximum entropy models to the population activity at larger scales than before
5. Present early work on a modified patch clamp electrode for intracellular recording at network scale

### Flow diagram

```mermaid
flowchart TD
    A["Denser, improved electrode array"] --> B["Spikes from nearly all cells in a retinal patch"]
    B --> C["New spike sorting: one train per cell"]
    C --> D["Cell labeling checks coverage"]
    C --> E["Fit maximum entropy models of joint activity"]
    E --> F["Compare Ising with newer models, look for criticality"]
    A --> G["Separate strand: scalable intracellular recording"]
```

### Equations

- Not in the abstract. For reference, the standard pairwise (Ising) maximum entropy model is `P(pattern) proportional to exp(sum(field_i * spike_i) + sum(coupling_ij * spike_i * spike_j))`

### Model

- Maximum entropy: the least-assuming distribution that matches chosen measured statistics

## How is this paper novel?

- Covers hardware, signal processing and theory in one work, so the models are tested on a near-complete population
- Tests collective-activity models at a scale that had not been possible before
- Proposes new models that capture the activity better than Ising
- Starts on an intracellular method meant to scale to many cells

## List of experiments

- **Array and sorting:** can nearly all spiking in a retinal patch be recorded and assigned to cells
- **Cell labeling:** are the recorded cells nearly all the cells present in the patch
- **Model tests:** how well maximum entropy models describe collective activity, with the Ising model compared against newer models
- **Criticality:** whether the Ising model and a newer model show critical behavior, and whether an earlier theoretical prediction holds
- **Intracellular device:** early development of a customised patch clamp electrode

### Why the results come out this way

```mermaid
flowchart LR
    A["Improved array plus new sorting"] --> B["Near-complete population observed"]
    B --> C["Models tested at larger scale"]
    C --> D["MaxEnt models work well, newer ones beat Ising"]
    C --> E["Preliminary signs of critical behavior"]
```

- **Nearly all cells are captured.** Because of the improved array together with the new sorting method, verified by labeling (authors' explanation)
- **Maximum entropy models perform well, and newer ones better than Ising.** The abstract gives no reason; presumably the newer models add statistics that pairwise correlations miss (my reading)
- **Critical behavior appears.** Called strong but preliminary; the abstract gives no reason
- **Intracellular technology is not mature.** Stated as early progress; no cause given

### Ablation Studies

- Not mentioned in the abstract

### Efficiency analysis

- Not mentioned in the abstract

## Preliminaries

### Maximum entropy model

- Pick statistics measured in data (firing rates, pairwise correlations), then use the most random distribution that reproduces them

### Criticality

- A system sits near a boundary between regimes, where fluctuations and correlations span the whole system

## GPU hours

- Not mentioned

## Key takeaways

- Better measurement is a precondition for testing theories of collective behavior
- Pairwise models are a strong start but not the end
- The criticality claim is preliminary in the abstract's own words

## What I still do not understand?

- What the newer models constrain beyond Ising, and which prediction was confirmed (full text not read)
- How much of the apparent criticality depends on the stimulus or the number of cells
- How the intracellular electrode would be scaled to many cells

## Ideas to pursue

- Hold out cells or stimuli and compare where Ising and richer models fail
- Subsample the population to see how the criticality signature changes with size

## Similar papers

- [Searching for Collective Behavior in a Large Network of Sensory Neurons](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1003408)
- [Thermodynamics and signatures of criticality in a network of neurons](https://arxiv.org/abs/1407.5946)
- [The simplest maximum entropy model for collective behavior in a neural network](https://arxiv.org/abs/1207.6319)
- [Mapping a Complete Neural Population in the Retina](https://www.jneurosci.org/content/32/43/14859)
