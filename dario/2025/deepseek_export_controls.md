# [On DeepSeek and Export Controls](https://darioamodei.com/post/on-deepseek-and-export-controls)

## Meta

* Journal   - Essay (darioamodei.com)
* Year      - 2025
* Author    - Anthropic (Dario Amodei)
* Code      - None
* Slides    - 
* One liner - DeepSeek's cheap models are an expected point on the cost curve, not a break from it, so US chip export controls matter more than before.
* Model     - None (essay; discusses DeepSeek-V3, DeepSeek-R1, Claude 3.5 Sonnet)
* Datasets  - None
* Baselines - None

## What problem does it solve?

- DeepSeek's releases were read as showing that US labs had lost their lead and that export controls had failed
- The author calls the market reaction, including the drop in Nvidia stock, "baffling"

## How does it solve it?

### Argument flow

1. **Scaling laws:** more training spend gives smoothly better models
2. **Shifting the curve:** algorithm and hardware gains ("compute multipliers") lower the cost of a given level, about 4x per year by his guess
3. **Shifting the paradigm:** in 2024 reinforcement learning on chains of thought became a new, still cheap, part of scaling
4. **DeepSeek-V3** is the real engineering advance (key-value cache, mixture of experts) but is on trend, close to US models 7-10 months older. The reported $6M is one training run, not total R&D
5. **DeepSeek-R1** adds the reinforcement learning stage and is less novel
6. Savings get reinvested in bigger models, so frontier AI still needs millions of chips, likely in 2026-2027
7. Export controls decide between a **bipolar** world (China also has millions of chips) and a **unipolar** one (only the US and allies do)

### Flow diagram

```mermaid
flowchart TD
    A["Cheaper training per unit of capability"] --> B["Labs reinvest savings in larger models"]
    B --> C["Frontier still needs millions of chips"]
    C --> D{"Can China get them?"}
    D -->|"yes"| E["Bipolar world"]
    D -->|"no (controls enforced)"| F["Unipolar world, lead can compound"]
```

### Model

- None built. Footnote: the author takes no position on reports that DeepSeek distilled Western models

## How is this paper novel?

- Separates three effects that were being mixed up: scaling, cost decline and a paradigm change
- Compares like with like by correcting for release date and for which cost is being quoted

## List of experiments

- None (essay)
- The comparisons rest on public figures: reported training cost, API prices, benchmark scores and third-party chip estimates

### Why the results come out this way

The author's explanations, not new measurements.

```mermaid
flowchart TD
    A["Steady algorithm and hardware gains"] --> B["Cheaper model of a given level over time"]
    C["Strong engineering at DeepSeek"] --> B
    B --> D["DeepSeek-V3 is on trend"]
    E["Reinforcement learning stage is early and small"] --> F["Large gains for little money"]
    F --> G["Several labs can ship reasoning models"]
    H["Millions of chips are hard to smuggle"] --> I["Controls bind at large scale"]
```

- DeepSeek trained a strong model cheaply. WHY: costs for a given capability fall steadily, its engineers made real efficiency gains, and it was compared with older US models (authors' explanation)
- R1 matched an early reasoning model. WHY: the reinforcement learning stage was new, so a small spend still bought a large gain; this crossover is temporary (authors' explanation)
- R1 got public attention. WHY: it showed users its chain of thought, a product choice rather than a model property (authors' explanation, offered as a suspicion)
- Efficiency does not lower total spending. WHY: smarter models are worth so much that savings go back into training (authors' explanation)
- DeepSeek does not show the controls failed. WHY: they were never meant to stop tens of thousands of chips, and some chips it used were legal when shipped (authors' explanation)

### Ablation Studies

- None (essay)

### Efficiency analysis

- None run. The essay's whole cost argument is about training and inference price per level of capability, compared across companies and release dates

## Preliminaries

### Compute multiplier

- An improvement that gets the same model quality with less compute, which moves the whole scaling curve

### Mixture of experts

- Only a few of many sub-networks run for each token, so a model can have many parameters at lower compute per token

## GPU hours

- None (essay). DeepSeek is reported to hold about 50,000 Hopper chips of mixed types (an outside estimate the author cites)

## Key takeaways

- A cheap model is not evidence against scaling, because cost per level always falls
- The policy question is about chip counts in the millions, not about one model
- The author does not treat DeepSeek's researchers as adversaries; his concern is military use by the Chinese government

## What I still do not understand?

- How the cost decline rate of about 4x per year was estimated, and how uncertain it is
- If cost keeps falling, how long a chip threshold stays meaningful
- Whether the controls pushed DeepSeek toward efficiency; the author says they were not the main driver but gives little evidence

## Ideas to pursue

- Fit cost against release date for open and closed models at fixed benchmark levels
- Model how a chip cap and the efficiency trend together change the capability gap over time

## Similar papers

- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [AI and Compute](https://openai.com/index/ai-and-compute/)
- [Machines of Loving Grace](https://darioamodei.com/essay/machines-of-loving-grace)
- [We Must Pace the Frontier](https://darioamodei.com/post/we-must-pace-the-frontier)
