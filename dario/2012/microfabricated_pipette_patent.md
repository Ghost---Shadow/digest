# [US20120019270A1: Microfabricated pipette and method of manufacture](https://patents.google.com/patent/US20120019270A1/en)

## Meta

* Patent    - US20120019270A1 (Published Application, US application 12/804,442; Google Patents lists it as abandoned)
* Year      - 2012 (Published Jan 26, 2012; Filed Jul 21, 2010)
* Assignee  - Princeton University (per assignment record)
* Inventors - Dario G. Amodei, Eve R. Schneider, Frederick S. Soo
* One liner - A patch-clamp pipette etched out of silicon wafers, with built-in channels and an electrode right by the tip, instead of a hand-drawn glass tube.
* Model     - Not applicable (a device and fabrication process)
* Datasets  - None
* Baselines - Drawn glass micropipettes and planar patch-clamp chips

## What problem does it solve?

- Patch clamp records a living cell's electrical activity through a tiny tip sealed to its membrane
- Drawing glass tips is slow and skilled work, with uneven geometry; filling and wiring them by hand blocks automation
- Used pipettes are hard to clean; the open tube dilutes the cell's contents
- Planar chip arrays are batch-made but cannot choose which cell is patched, often fail to seal well and need isolated cells

## How does it solve it?

### Claimed device and fabrication flow

1. Etch an internal channel (cavity plus narrow tip channel) into a silicon base wafer
2. Coat the mating surfaces with insulating oxide and bond a second wafer on top as the ceiling
3. Thin the ceiling, etch away the sides to shape the pipette, and release the tip
4. Optionally coat the tip with phosphosilicate glass and reflow it with heat
5. Mount the pipette on a manipulator through ordinary electrical connectors, form a seal and record

### Flow diagram

```mermaid
flowchart TD
    A["Base silicon wafer"] --> B["Etch cavity and tip channel"]
    B --> C["Oxide insulation on both wafers"]
    D["Ceiling wafer (SOI in one version)"] --> C
    C --> E["Bond wafers to close the channel"]
    E --> F["Thin the ceiling"]
    F --> G["Etch the outline and release the tip"]
    G --> H["Optional glass coating and reflow"]
    H --> I["Mount on manipulator and patch a cell"]
```

### Algorithm (claimed fabrication method)

```python
def make_pipette(base_wafer, ceiling_wafer):
    etch_channel(base_wafer)  # photolithography allows shapes drawn glass cannot have
    grow_oxide(base_wafer)
    grow_oxide(ceiling_wafer)                      # insulates the fluid passage
    stack = bond(base_wafer, ceiling_wafer)
    stack = thin(stack, side="ceiling")
    outline = etch_side_walls(stack)
    tip = release_tip(outline)
    tip = coat_with_phosphosilicate_glass(tip)     # optional
    return heat_to_reflow(tip)                     # if coated: believed to smooth the tip for a better seal
```

Tip and body can also be made separately and joined: they need very different size scales, and small tips pack more per wafer.

### Equations

- None given in the parts read. The claims set limits on capacitance (below about 30 pF) and RC time constant (below about 10 ms), where `time_constant = resistance * capacitance` is the standard relation (my addition)

### Model

- Key parts: body, tapered neck, tip with patch aperture (about 0.1-5 um, preferably 1.0-1.6 um), internal fluid passage, optional second aperture
- Optional extras: metal or polysilicon electrode with a coated pad near the aperture, multiple inflow channels, electro-osmotic pumps, bubble or swelling-polymer valves

## How is this patent novel?

- A freely positionable pipette, like glass, that is batch-made like a chip
- Electrical path separated from the fluid path, with the electrode close to the aperture
- Controlled exchange of the solution inside the cell using on-board pumps and valves
- 55 claims covering the device, how to make it and how to record with it

## List of experiments

- None: the description reports design targets and preferred values, not measured performance

### Why the results come out this way

No results are reported. This is the claimed reasoning from design choice to benefit, much of it phrased as belief rather than demonstration.

```mermaid
flowchart LR
    A["Wafer batch fabrication"] --> B["Reproducible geometry, lower cost"]
    C["Electrode pad near the aperture"] --> D["Lower access resistance and capacitance"]
    D --> E["Faster, cleaner electrical recording"]
    F["Inlet and outlet meet close to the tip"] --> G["Short diffusion distance"]
    G --> H["Faster dialysis of the cell"]
    I["Reflowed glass coating"] --> J["Smoother tip"]
    J --> K["Better seal"]
```

- **Better recording expected.** Why: an electrode by the tip separates the electrical path from the fluid path, lowering series resistance and capacitance `(authors' explanation)`
- **Faster dialysis expected.** Why: less distance to diffuse from the flowing stream to the cell; too close may spoil the seal `(authors' explanation, stated as a belief)`
- **Better seals expected.** Why: reflow smooths the tip `(authors' explanation, stated as a belief)`
- **Automation expected.** Why: plug-in connectors replace threading a fragile wire by hand `(authors' explanation)`

- In the paper: Figures 2A-2B show the pipette, Figures 7-8 the near-tip electrode, Figures 13-14 the fabrication stages ([Google Patents](https://patents.google.com/patent/US20120019270A1/en))

### Ablation Studies

- None

### Efficiency analysis

- None measured

## Preliminaries

### Patch clamp

- A tip is sealed against the membrane with very high resistance (a "gigaseal"), so tiny ion currents can be recorded

### SOI wafer

- Silicon on insulator: a thin silicon layer on a buried oxide, which makes it easy to leave a thin, even ceiling

## GPU hours

- Not applicable

## Key takeaways

- Early hardware work by Amodei in neuroscience instrumentation, before the machine learning papers
- Made with NIH support (grants R01 EY017934 and R01 EY014196)
- The application is listed as abandoned, so it is not an enforceable patent

## What I still do not understand?

- Was a working prototype built, and did it form gigaseals?
- Can an etched square-edged silicon tip seal as well as fire-polished round glass?

## Ideas to pursue

- Check whether later silicon or polymer pipette work reports measured seal resistance for similar geometries
- Simulate dialysis time against the distance from the inlet-outlet junction to the aperture

## Similar papers

- [Physical principles for scalable neural recording](https://doi.org/10.3389/fncom.2013.00137)
- [Mapping a complete neural population in the retina](https://doi.org/10.1523/JNEUROSCI.0723-12.2012)
