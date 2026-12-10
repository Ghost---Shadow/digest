# [Computation of uniform wave forms using complex rays](https://doi.org/10.1103/PhysRevE.73.036704)

## Meta

* Journal   - Physical Review E 73, 036704
* Year      - 2006
* Author    - Stanford University, Schlumberger Cambridge Research, Lawrence Berkeley National Laboratory (Dario Amodei, Henk Keers, Don Vasco, Lane Johnson)
* Code      - Not mentioned
* Slides    - 
* One liner - Compute wave fields that stay valid at caustics, where ordinary ray tracing breaks down, by tracing rays through complex space.
* Model     - No learned model; two-point ray tracing for complex rays plus polynomial phase functions
* Datasets  - A linear layer test model and a Yucca Mountain velocity model
* Baselines - Geometrical (ordinary asymptotic) ray solutions

## What problem does it solve?

- Note based on the abstract only (the article is closed access)
- Goal: numerically solve the Helmholtz equation (single-frequency wave equation) in a realistic, smoothly varying 2D velocity model with several adjacent cusp caustics
- At a caustic, rays bunch into an envelope and the ordinary ray amplitude becomes singular

## How does it solve it?

1. Represent the velocity model using discrete cosine transform analysis
2. Find the complex rays joining a source and a receiver with a two-point ray tracing algorithm
3. Construct polynomial phase functions with a perturbation method
4. Combine these into uniformly asymptotic solutions

### Flow diagram

```mermaid
flowchart TD
    A["2D velocity model"] --> B["Cosine transform representation"]
    B --> C["Two-point ray tracing with complex rays"]
    C --> D["Perturbation method builds polynomial phase function"]
    D --> E["Uniform asymptotic wave field, valid at caustics"]
```

### Equations

- Helmholtz equation, general form: `laplacian(u) + (frequency / velocity(x))^2 * u = source`
- The paper's own equations were not available

### Model

- Not a learned model

## How is this paper novel?

- Introduces both a two-point tracer for complex rays and a perturbation construction of polynomial phase functions
- Together they give solutions that are uniform everywhere, even with many caustics

## List of experiments

- **Test models:** geometrical and uniformly asymptotic solutions on a linear layer model and a Yucca Mountain velocity model
- Metrics and quantitative comparisons: not stated in the abstract

### Why the results come out this way

```mermaid
flowchart LR
    A["Rays cross near a caustic"] --> B["Single-ray amplitude blows up"]
    C["Include complex rays and a polynomial phase"] --> D["Rays near the caustic are treated together"]
    D --> E["Finite, uniform solution"]
```

- Ordinary ray theory fails at caustics because its amplitude becomes singular there (general property of ray theory)
- The combined method stays valid with many caustics because the polynomial phase describes the neighbouring rays jointly (my reading; the abstract states the outcome, not the mechanism)
- In the paper: figures could not be viewed

### Ablation Studies

- Not mentioned

### Efficiency analysis

- Not mentioned

## Preliminaries

### Caustic

- The envelope of a family of rays; energy focuses there and geometrical optics predicts a singular amplitude

### Complex rays and uniform asymptotics

- Rays continued into complex-valued coordinates capture wave effects that real rays miss, such as in shadow zones
- A uniform asymptotic expansion (Ludwig's approach for caustics) is one formula valid both near and far from the caustic

## GPU hours

- Not mentioned

## Key takeaways

- An Amodei work in computational wave physics, not machine learning
- The contribution looks numerical: making uniform asymptotic solutions computable in realistic media (my reading)

## What I still do not understand?

- How accurate is it against a full wave solver, and at what frequencies?
- How are the relevant complex rays chosen when many exist?

## Ideas to pursue

- Train a neural surrogate for the phase function and check it near caustics

## Similar papers

- [Computing uniformly asymptotic seismograms using complex ray tracing (AGU 2005 abstract record)](https://ui.adsabs.harvard.edu/abs/2005AGUFM.S13A0176A/abstract)
- [D. Ludwig, Uniform asymptotic expansions at a caustic](https://onlinelibrary.wiley.com/doi/10.1002/cpa.3160190207)
