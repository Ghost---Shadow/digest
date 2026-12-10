# [Physical Principles for Scalable Neural Recording](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2013.00137/full)

## Meta

* Journal   - Frontiers in Computational Neuroscience (Hypothesis and Theory)
* Year      - 2013
* Author    - Harvard, MIT, Northwestern, UC Berkeley, Stanford, Caltech and others (Adam H. Marblestone, Bradley M. Zamft, Yael G. Maguire, ..., Dario Amodei, ..., George M. Church, Konrad P. Kording)
* Code      - Not mentioned
* Slides    - 
* One liner - Back-of-envelope physics says no current method can record every neuron in a mouse brain at millisecond resolution, and says what blocks each one.
* Model     - Analytical estimates (heat balance, signal decay, Shannon capacity, spin diffusion, polymerase kinetics from related work)
* Datasets  - None; physical constants and values from the literature
* Baselines - Electrical, optical, MRI and molecular recording, plus embedded electronics, compared against the same constraints

## What problem does it solve?

- Recording all neurons of a mammalian brain at millisecond resolution is beyond existing techniques
- Each method looks promising in its own niche, but its scaling limit is not obvious
- Inventors need to know which physical constraint they have to beat

## How does it solve it?

1. Fix the target: a mouse brain (about `7.5e7` neurons, 420 mm^3), every neuron sampled at 1 kHz, at least 1 bit per neuron per ms
2. Fix the damage limits: about 2 C of heating (about 40 mW at steady state) and under 1% of brain volume displaced (the authors call this a first guess)
3. For each method, estimate resolution and throughput, power dissipation, and volume
4. Name the quantity that breaks first
5. Treat embedded chips separately: how to power them and how to get data out
6. Suggest ways around each assumption

### Flow diagram

```mermaid
flowchart TD
    A["Target: all mouse neurons at 1 kHz"] --> B["Limits: resolution and data rate, heat, volume"]
    B --> C["Electrical recording"]
    B --> D["Optical recording"]
    B --> E["MRI"]
    B --> F["Molecular recording"]
    B --> G["Embedded electronics"]
    C --> C1["Bottleneck: too much sharing per electrode"]
    D --> D1["Bottleneck: light scattering and heating"]
    E --> E1["Bottleneck: water relaxation and diffusion"]
    F --> F1["Bottleneck: random enzyme timing"]
    G --> G1["Bottleneck: power per bit and data link"]
```

### Algorithm

```python
def judge_recording_method(method, brain):
    # Same three tests for every method, so different physics can be compared
    fast_enough = method.time_resolution_seconds() <= 0.001      # separate single spikes
    cool_enough = method.heat_watts(brain) <= 0.040              # keeps heating near 2 C
    small_enough = method.volume_fraction(brain) < 0.01          # avoid tissue damage
    return fast_enough, cool_enough, small_enough


def electrodes_if_spike_sorting_were_perfect(signal_to_noise, brain):
    # Spike height decays exponentially with distance, so hearing range grows only with log(SNR)
    hearing_radius = SPIKE_DECAY_LENGTH * log(signal_to_noise)
    # One electrode at the centre of each cube whose corners are still within range
    cube_side = 2 * hearing_radius / sqrt(3)
    return brain.volume / cube_side ** 3


def electrodes_with_real_spike_sorting(neurons_per_electrode, brain):
    # Sorting, not hearing, is the real limit: one voltage trace can only separate so many cells
    return brain.neuron_count / neurons_per_electrode
```

### Equations

- Heat balance: `C_tissue * dT/dt = P_delivered + P_metabolic - blood_density * C_blood * blood_flow * dT`
- Electrode range: `r_max ~= r0 * ln(SINR)`, with decay length `r0` about 28 um and `SINR` = signal over interference plus noise
- Capacity of one channel (Shannon): `max_bit_rate = bandwidth * log2(1 + SNR)`
- Many transmitters and receivers: `max_bit_rate = bandwidth * log2 det(I + SNR * H * H_adjoint)`, `H` = channel coupling matrix
- Minimum energy to erase one bit (Landauer): `kB * T * ln 2`
- Water blur during an MRI readout: `d_rms = sqrt(6 * D_water * T_acquire)`

### Model

- No learned model; each method is a few physical assumptions plus order-of-magnitude arithmetic

## How is this paper novel?

- Puts very different technologies under one shared set of constraints
- Separates "limited by current engineering" from "limited by physics"
- Treats spike sorting as a communication problem, so information theory bounds it whatever the algorithm
- Points out that strong scattering, bad for imaging, can help wireless data transmission

## List of experiments

All are analytical estimates, not lab experiments.

- **Electrical:** electrode count and wire size needed, as a function of signal-to-noise and neurons sorted per electrode
- **Electrode information limit:** information one electrode's voltage trace can carry versus what its neighbours emit
- **Optical:** scattering depth, multi-photon laser power, beam scanning speed, bioluminescence as an alternative
- **MRI:** time and space resolution limits, heat from spin excitation
- **Molecular ("ticker tape" written into DNA or RNA):** temporal resolution, metabolic load, volume
- **Embedded chips:** power per bit, ways to harvest power, power needed to send data by radio, infrared or ultrasound

### Why the results come out this way

```mermaid
flowchart TD
    A["Voltage falls off exponentially with distance"] --> B["Each electrode must separate many faint, similar spikes"]
    B --> C["One voltage trace lacks information capacity, so many electrodes are needed"]
    D["Brain tissue scatters visible light"] --> E["Deep signals mix, so infrared multi-photon pulses are used"]
    E --> F["A strong pulse per neuron per frame overheats the brain"]
    G["Water spins relax slowly and water diffuses"] --> H["MRI is slow and blurry"]
    I["Polymerases step at random"] --> J["Copies drift out of phase, so spike timing is lost"]
    K["Radio waves are long and narrow-band"] --> L["Needs too much power and cannot be split into channels"]
    M["Infrared scatters, ultrasound is short-wave"] --> N["Many independent links are possible"]
```

All reasons below are the authors' physical arguments; nothing is tested by ablation.

- **Electrodes fall short.** Faint distant spikes, similar waveform shapes and changing noise make sorting the limit (authors' explanation)
- **Lowering noise helps little.** Range depends on the logarithm of signal-to-noise (authors' explanation)
- **Wire volume is not the blocker.** Wires can be made thin enough to stay within the volume limit (authors' explanation)
- **Multi-photon imaging overheats.** At least one intense pulse per neuron per frame is required; much brighter indicators such as quantum dots would allow weaker pulses (authors' explanation)
- **Scanning is too slow.** Mirrors and disks are limited by inertia, acousto-optic deflectors by the speed of sound (authors' explanation)
- **MRI cannot reach single spikes.** Spins must recover between readouts, water moves during the readout, and blood-oxygen contrast follows blood flow, not spikes (authors' explanation)
- **Molecular recording is feasible only at slower timescales for now.** Random stepping de-phases the copies; synchronisation or time-stamps would be needed (authors' explanation, from related modelling by Glaser et al.)
- **Embedded electronics use too much power.** Real transistors switch far above the physical minimum, leakage limits voltage lowering, and quieter amplifiers need more current (authors' explanation)
- **Radio loses to infrared and ultrasound.** Limited bandwidth forces power up, and antennas closer than a wavelength are not independent (authors' explanation)

![Recording range and electrode count versus signal-to-noise](figures/scalable_neural_recording_fig3.png)

Better signal-to-noise extends range only slowly, while each electrode inherits many more neurons to sort. Figure 3 from Marblestone et al., CC BY, [source](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2013.00137/full).

![Energy per bit of current devices against the physical limits](figures/scalable_neural_recording_fig4.png)

The gap is in the devices, not in physics: current transmission and amplification sit far above the Landauer limit. Figure 4 from Marblestone et al., CC BY, [source](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2013.00137/full).

![Transmission power versus wavelength](figures/scalable_neural_recording_fig5.png)

Penetration depth, bandwidth and noise trade off, which rules out some wavelength bands for one shared channel. Figure 5 from Marblestone et al., CC BY, [source](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2013.00137/full).

### Ablation Studies

- None. The closest analogue is varying one assumption at a time (noise level, neurons per electrode, data rate)

### Efficiency analysis

- Power is the efficiency question: watts per recorded bit for amplification, logic and transmission, compared with the heat budget
- Spike-train compressibility is estimated from firing rate, treating neurons as independent

## Preliminaries

### Spike sorting

- An electrode hears several neurons at once; sorting assigns each recorded spike to a cell, mostly by its waveform shape

### Channel capacity

- Shannon's bound on error-free bits per second given bandwidth and signal-to-noise; no algorithm can beat it

## GPU hours

- None; pen-and-paper analysis

## Key takeaways

- Every existing method needs large improvements, each for a different physical reason
- Seeing a signal is easier than attributing it to the right neuron
- Putting hardware inside the brain moves the problem to power and data links
- Estimates are explicitly first approximations; breaking an assumption is a route to a new design

## What I still do not understand?

- How much tissue displacement is really safe, since the 1% threshold is a guess
- How much shared activity across neurons would reduce the required data rate (compression here ignores it)
- Whether the heat limit holds with a whole-head thermal model, which the authors say is still needed

## Ideas to pursue

- Redo the estimates with today's probes, indicators and chips and see which bottleneck moved
- Measure how compressible large population recordings are when correlations are used
- Test sorting limits on simulated recordings with known ground truth

## Similar papers

- [Mapping a Complete Neural Population in the Retina](https://www.jneurosci.org/content/32/43/14859)
- [Recording a large population of retinal cells with a 252 electrode array and automated spike sorting](https://www.frontiersin.org/10.3389/conf.fnins.2010.03.00156/event_abstract)
- [Network-Scale Electrophysiology (PhD thesis)](https://dataspace.princeton.edu/handle/88435/dsp013f462544k)
