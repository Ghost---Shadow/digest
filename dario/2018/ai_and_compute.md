# [AI and Compute](https://openai.com/index/ai-and-compute/)

## Meta

* Journal   - OpenAI blog
* Year      - 2018
* Author    - OpenAI (Dario Amodei, Danny Hernandez; addendum by Girish Sastry, Jack Clark, Greg Brockman, Ilya Sutskever)
* Code      - Not mentioned
* Slides    - 
* One liner - The compute used in the largest AI training runs has grown exponentially since 2012, far faster than Moore's Law.
* Model     - None trained; analysis of published systems from AlexNet to AlphaGo Zero
* Datasets  - Compute estimates collected from published results (addendum covers 1959 onwards)
* Baselines - Moore's Law (2-year doubling)

## What problem does it solve?

- AI progress depends on algorithms, data and compute; the first two are hard to track
- Compute is countable, so it gives one measurable input to progress
- What matters here is compute used to train a single model, not total datacenter capacity

## How does it solve it?

### Flow diagram

```mermaid
flowchart TD
    A["Pick notable results with enough detail"] --> B["Estimate training compute: count operations or GPU time"]
    B --> C["Plot against publication date"]
    C --> D["Fit doubling time, compare with Moore's Law"]
    D --> E["Ask whether it can continue: chips, parallelism, money"]
    E --> F["Conclusion: start safety and misuse work now"]
```

- In the post: the chart "AlexNet to AlphaGo Zero" plots training compute against date ([link](https://openai.com/index/ai-and-compute/)); not copied, the page states no open licence

### Argument

1. Pick well-known results that used a lot of compute for their time and gave enough detail to estimate it
2. Estimate each training run in petaflop/s-days, and plot against date
3. The authors report a 3.4-month doubling time since 2012, over 300,000x total growth (a 2-year doubling would give about 7x)
4. Split the history into eras by what hardware and parallelism allowed: before 2012, 2012-2014, 2014-2016, 2016-2017
5. Argue the trend could continue for some years: specialised chips, more parallelism, and money still mostly spent on inference hardware that could be repurposed
6. Note the limits: cost will cap parallelism and physics will cap chip efficiency
7. Conclude that safety and malicious-use work should start now
8. Addendum: 1959-2012 roughly followed Moore's Law, and AI winters had little visible effect on training compute

### Equations

- Counting operations: `add_multiplies_per_forward * 2 * 3 * examples * epochs` (2 for add and multiply, 3 for forward and backward)
- GPU time, when operations cannot be counted: `gpus * peak_flops * training_time * utilization`
- Assumed utilization: usually 33% for GPUs, 17% for CPUs
- `1 pfs-day` = `1e15` operations per second for a day, about `1e20` operations

### Model

- No model; stated accuracy is within a factor of 2-3 after 2012, order of magnitude before

## How is this paper novel?

- Puts a number and a trend line on training compute across vision, speech, language and games
- Shows two eras: Moore's-Law pace before 2012, much faster afterwards
- Attributes the speed-up mainly to using more chips in parallel and paying for them, not only to better chips

## List of experiments

- Not an experimental paper; it is an estimate-and-fit analysis
- **Training compute over time:** pfs-days per selected result against publication date, with a doubling-time fit, compared with Moore's Law
- **Method cross-check:** operation counting vs GPU-time estimate on systems where both are possible
- **Modest-compute results:** compute estimates for notable work that did not need large runs
- **Historical extension:** the same measurement from 1959, grouped by domain, with error bars

### Why the results come out this way

```mermaid
flowchart TD
    A["Ways found to run more chips in parallel"] --> D["Much more compute per training run"]
    B["Willingness to pay"] --> D
    C["AI-specific hardware"] --> D
    D --> E["Compute grows far faster than chip performance"]
    F["Limited usable compute and spend before 2012"] --> G["Growth tracked Moore's Law"]
```

- **Much faster growth after 2012:** mainly researchers using more chips in parallel (huge batches, architecture search, expert iteration, faster interconnects) and paying for it; custom hardware helped partly (authors' explanation)
- **Smaller runs in 2014-2016:** data parallelism gave diminishing returns, so bigger runs had little value (authors' explanation)
- **Moore's-Law pace before 2012:** probably limits on usable compute plus willingness to spend (authors' explanation, they call it hard to conclude from this data alone)
- **AI winters barely show** in training compute: the post gives no reason

### Ablation Studies

- None (blog analysis)

### Efficiency analysis

- Doubling time before and after 2012

## Preliminaries

### Doubling time

- Time for a quantity to double under exponential growth; shorter means a steeper line on a log-scale plot

### Data and algorithmic parallelism

- Data parallelism splits a batch over many chips; algorithmic methods (architecture search, expert iteration) find more work that can run at once

## GPU hours

- Not applicable; no model was trained. The post estimates the largest runs used hardware costing single-digit millions of dollars to buy

## Key takeaways

- Training compute for headline results grew much faster than chip performance
- Spending and parallelism are the main levers
- The authors say it would be a mistake to be confident the trend stops in the short term
- Important results can still come from modest compute
- They suggest more funding for academic research as some work becomes expensive

## What I still do not understand?

- How sensitive is the 3.4-month figure to which results were selected?
- How much of the growth gave better capability, as opposed to less efficient methods used at larger scale?

## Ideas to pursue

- Extend the series to the present and test whether the doubling time held
- Fit compute and a downstream score together per domain, to separate compute from algorithmic gains

## Similar papers

- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162)
- [Predictability and Surprise in Large Generative Models](https://arxiv.org/abs/2202.07785)
- [The Malicious Use of Artificial Intelligence](https://arxiv.org/abs/1802.07228)
