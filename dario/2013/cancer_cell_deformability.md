# [Characterizing deformability and surface friction of cancer cells](https://doi.org/10.1073/pnas.1218806110)

## Meta

* Journal   - PNAS 110(19):7580-7585
* Year      - 2013
* Author    - MIT, Stanford University (Sangwon Byun, Sungmin Son, Dario Amodei, ..., Parag Mallick, Scott R. Manalis)
* Code      - Not mentioned
* Slides    - 
* One liner - A vibrating cantilever with a narrow constriction weighs single cells and times how they squeeze in and slide through, to separate softness from wall friction.
* Model     - Suspended microchannel resonator (SMR) with a 6 um wide, 50 um long constriction; shear-thinning liquid drop model of the cell
* Datasets  - Single-cell measurements from mouse fibroblast (MEF), mouse and human lung cancer lines, mouse leukemia (L1210) and human blood cells
* Baselines - Prior constriction-passage assays and micropipette aspiration (compared conceptually)

## What problem does it solve?

- Metastasis requires cells to squeeze through tight spaces, which depends on both deformability and surface interactions
- Passage time through a constriction mixes up three things: cell size, deformability and friction with the wall
- Earlier methods were either precise but slow (micropipette, AFM) or fast but only semiquantitative (microfluidics)

## How does it solve it?

### Experimental flow

1. Flow suspended cells through a hollow silicon cantilever; the resonant frequency drops by an amount set by the cell's buoyant mass and position
2. Put a constriction near the cantilever tip, so one trace gives buoyant mass, entry time and transit time
3. Convert frequency to cell position, differentiate to get entry velocity and transit velocity
4. Change only softness (latrunculin B breaks actin) or only wall friction (positively charged coating) to see which velocity responds
5. Compare three pairs of cancer lines with known higher and lower metastatic potential

### Flow diagram

```mermaid
flowchart TD
    A["Cell flows into vibrating hollow cantilever"] --> B["Resonant frequency trace"]
    B --> C["Peak height: buoyant mass (size)"]
    B --> D["Position over time"]
    D --> E["Entry velocity: squeezing in"]
    D --> F["Transit velocity: sliding through"]
    E --> G["Read mainly as deformability"]
    F --> H["Read mainly as surface friction"]
    C --> I["Compare cells of the same mass"]
    G --> I
    H --> I
```

- In the paper: Figure 1 shows the device and how the frequency trace maps to cell position ([PNAS](https://doi.org/10.1073/pnas.1218806110))

### Algorithm

```python
def measure_cell(frequency_trace, pressure_drop):
    # A heavier cell lowers the cantilever's resonance more, so the peak gives its size.
    buoyant_mass = mass_from_peak_height(frequency_trace)

    # The channel walls are opaque, so position comes from frequency, not a microscope.
    position_over_time = position_from_frequency(frequency_trace, buoyant_mass)
    velocity_over_position = time_derivative(position_over_time)

    # Read speed at two places: at the mouth the cell must deform,
    # inside the constriction it mostly rubs along the wall.
    entry_velocity = velocity_at(velocity_over_position, "constriction entrance")
    transit_velocity = velocity_at(velocity_over_position, "inside constriction")
    return buoyant_mass, entry_velocity, transit_velocity


def compare_cell_lines(more_metastatic_cells, less_metastatic_cells):
    # Size alone changes passage time strongly, so compare cells at matched buoyant mass.
    entry_ratio = ratio_at_matched_mass(more_metastatic_cells, less_metastatic_cells, "entry_velocity")
    transit_ratio = ratio_at_matched_mass(more_metastatic_cells, less_metastatic_cells, "transit_velocity")
    # Mostly entry: points to softness. Large transit change too: friction also differs.
    return entry_ratio, transit_ratio
```

This is a sketch from the main text. The exact signal processing is in the supplement, which was not read.

### Equations

- `buoyant_mass = cell_volume * (cell_density - fluid_density)`
- `passage_time = entry_time + transit_time`, and passage time follows a power law in buoyant mass
- Cell model: `viscosity = viscosity_0 * shear_rate^(-b)` (the cell is a drop that gets thinner when sheared faster)

### Model

- The liquid drop model is used to show the measurement behaves like classic aspiration, not to derive absolute deformability

## How is this paper novel?

- Gets size, entry velocity and transit velocity from the same single cell on one device
- Splits passage time into a mostly-deformability part and a mostly-friction part
- Suggests that reduced friction, not only softness, may help invasive cells get through
- Gets size and position by weighing instead of imaging, so cell size does not depend on bright-field optics

## List of experiments

- **Method validation:** passage time against buoyant mass for a human lung adenocarcinoma line (H1975)
- **Biophysical model:** fit the shear-thinning model on a training set, compare predicted and observed entry times on held-out cells; repeated on HCC827
- **Cell line survey:** eight lines on a neutral (PEG) coating at fixed pressure; passage time against mass
- **Metastatic pairs:** H1975 vs HCC827, metastatic vs non-metastatic mouse lung lines, and a metastatic line with vs without re-expressed Nkx2-1; passage time, entry and transit velocity, repeated across cultures
- **Epithelial vs blood:** human blood cells spiked with H1650 cancer cells; can the two be told apart by mass and passage time?
- **Viability:** do cells stay alive and proliferate after measurement?

### Why the results come out this way

```mermaid
flowchart LR
    A["Actin disrupted: softer cell"] --> B["Deforms faster at the mouth"]
    B --> C["Entry velocity responds most"]
    D["Positive wall coating"] --> E["Attracts negative cell surface"]
    E --> F["Largest contact area is inside the constriction"]
    F --> G["Transit velocity responds most"]
    H["Higher metastatic potential"] --> C
    H -.->|"proposed for some pairs"| I["Less friction"]
    I -.-> G
```

- **Softening raises entry speed more than transit speed.** Why: stiffness matters most while the cell is being deformed. Transit changes a little too, because stiffness alters how hard the cell presses on the wall `(ablation)` for the effect, `(authors' explanation)` for the mechanism
- **Positive coating slows transit more than entry.** Why: charge attraction acts over the contact area, which is largest inside the constriction `(ablation)`
- **More metastatic lines pass faster.** Why: they deform more easily, and in two of the pairs a larger than expected transit change suggests lower friction `(authors' explanation)`. Friction was not measured independently in these pairs
- **The Nkx2-1 pair differs mainly at entry.** Why: a single genetic change behaving like the actin drug, so mostly a deformability change `(authors' explanation)`
- **Why friction might differ:** cell relaxation time (normal force) or surface sugars such as sialic acid. The authors offer these as possibilities and test neither
- **Cells of equal mass still vary widely.** Why: biology plus orientation on entering the constriction `(authors' explanation, from other work)`
- **Wider spread than earlier studies.** Why: those worked at much shorter times and higher strain rates, which can flatten mechanical differences `(authors' explanation)`
- **Cancer cells and blood cells separate clearly.** The paper gives no mechanism

- In the paper: Figure 5 shows the two perturbations, Figure 6 the entry vs transit ratios for the three pairs ([PNAS](https://doi.org/10.1073/pnas.1218806110))

### Ablation Studies

- **Deformability only:** latrunculin B on H1975, nocodazole on MEFs; change in entry vs transit velocity
- **Friction only:** poly-L-lysine vs PEG coating on several lines; same comparison
- **Size definition:** repeat the metastatic comparisons by cell volume (using measured density) instead of buoyant mass
- **Model detail:** entry model with and without a small initial protrusion into the constriction

### Efficiency analysis

- Throughput of the device, estimated on the spiked blood sample, and whether it suits patient samples after enrichment

## Preliminaries

### Suspended microchannel resonator

- A fluid channel inside a vibrating silicon beam; anything heavier than the fluid inside it lowers the vibration frequency, more so near the free end

### Entry vs transit

- Entry is the time to deform into the narrow section; transit is the time to move along it

## GPU hours

- Not mentioned

## Key takeaways

- Passage time alone is ambiguous; adding mass and two velocities makes it interpretable
- Deformability and friction are not fully separated: the authors say the two measures are not orthogonal and only their relative changes are informative
- Density matters: for the human pair, the passage time difference seen at equal mass largely disappears at equal volume (HCC827 is less dense). The entry and transit findings are reported as unchanged

## What I still do not understand?

- If the human pair looks similar by volume, which is the fairer size control for squeezing through a gap, mass or volume?
- How much of the transit change in metastatic pairs is friction and how much is slower shape relaxation pressing on the wall?
- Do cell line results in suspension (after trypsin) carry over to circulating tumor cells?

## Ideas to pursue

- Remove sialic acid enzymatically and check whether only transit velocity moves
- Add a second coating series to put a friction scale on the transit velocity
- Train a classifier on mass, entry and transit together for rare cell detection and compare with passage time alone

## Similar papers

- [Mapping a complete neural population in the retina](https://doi.org/10.1523/JNEUROSCI.0723-12.2012) (measurement work by the same author)
- [Weighing of biomolecules, single cells and single nanoparticles in fluid](https://doi.org/10.1038/nature05741) (the SMR itself)
