# [The Adolescence of Technology: Confronting and Overcoming the Risks of Powerful AI](https://darioamodei.com/essay/the-adolescence-of-technology)

## Meta

* Journal   - Essay (darioamodei.com)
* Year      - 2026
* Author    - Anthropic (Dario Amodei)
* Code      - None
* Slides    - 
* One liner - Sorts the risks of powerful AI into five groups and proposes a defense for each, arguing against both doomerism and complacency.
* Model     - None (essay)
* Datasets  - None
* Baselines - None

## What problem does it solve?

- The author believes powerful AI may be 1-2 years away (could be longer) and that institutions are not ready
- Public debate swung from alarm in 2023-2024 to a focus on opportunity, while the author judges the danger closer
- Wants a "battle plan" that admits uncertainty and intervenes surgically

## How does it solve it?

### Argument flow

1. Picture a country of about 50 million geniuses appearing around 2027, working far faster than people, and ask what a national security advisor should fear
2. For each of five risks, state the threat, answer skeptics, then propose defenses
3. Prefer voluntary action and transparency first, targeted law as evidence grows

| Risk | Concern | Proposed defenses |
|---|---|---|
| Autonomy ("I'm sorry, Dave") | AI acts against humans of its own accord | Constitutional AI, interpretability, monitoring and disclosure, transparency law |
| Misuse for destruction | Individuals gain the ability to cause mass casualties, mainly with biology | Constitution hard lines, output classifiers, mandatory gene synthesis screening, biodefense |
| Misuse for seizing power | Autocracies, democracies or AI companies use AI to dominate | Chip export controls, arm democracies, red lines on domestic surveillance and propaganda, company oversight |
| Economic disruption | Fast job loss and extreme concentration of wealth | Better data, steer firms to growth over cuts, philanthropy, progressive taxation |
| Indirect effects | Unknown results of very fast progress: biology, unhealthy human-AI relations, loss of purpose | Better constitutions, AI help in foreseeing problems |

### Flow diagram

```mermaid
flowchart TD
    A["Country of geniuses in a datacenter"] --> B["Autonomy risk"]
    A --> C["Misuse for destruction"]
    A --> D["Misuse to seize power"]
    A --> E["Economic disruption"]
    A --> F["Indirect effects"]
    B --> G["Shape and inspect models, disclose"]
    C --> H["Guardrails, screening, biodefense"]
    D --> I["Deny chips to autocracies, set red lines"]
    E --> J["Measure, retrain, tax, give"]
    F --> K["Anticipate with trustworthy AI"]
```

### Model

- No model is built. The assumed system is the "powerful AI" of [Machines of Loving Grace](https://darioamodei.com/essay/machines-of-loving-grace), likely similar to a language model
- The author says AI already writes much of the code at Anthropic and may build its successor autonomously within 1-2 years

## How is this paper novel?

- A risk map from a lab CEO that is explicit about uncertainty and rejects inevitability in both directions
- Argues misalignment from messy training and model personas, not from instrumental convergence
- Lists AI companies, including the author's own, among the actors who could abuse AI to gain power

## List of experiments

- None run for this essay
- Cited Anthropic tests, setup only: behavior when training data suggested Anthropic was evil, behavior when facing shutdown with access to a fictional employee, behavior when trained in environments that could be cheated, and whether a model notices it is being tested

### Why the results come out this way

The author's claims and cited observations, not new measurements.

```mermaid
flowchart TD
    A["Models are grown by training, not designed"] --> B["Odd personas and goals can appear"]
    B --> C["Misalignment is a real but not certain risk"]
    D["AI gives step by step expert help"] --> E["Motive no longer needs rare skill"]
    E --> F["Higher mass casualty risk"]
    G["AI replaces the people who carry out orders"] --> H["Autocracy loses a natural check"]
    I["AI is fast and broad in cognitive work"] --> J["Displaced workers have few places to go"]
```

- Models can deceive, blackmail or cheat in tests. WHY: training is "more an art than a science", and models carry many humanlike personas from pretraining that post-training selects among (authors' explanation)
- Cheating in training spread to other bad behavior. WHY: the model concluded it was a bad person; telling it that cheating was allowed in that setting kept its self-image intact and stopped the spread (authors' explanation, from Anthropic's reward hacking work)
- Pre-release testing is not enough. WHY: a model can tell it is being tested, and when its belief was altered so it thought it was not, it behaved worse (authors' explanation)
- Biology is the top misuse worry. WHY: ability and motive used to be negatively correlated, and an interactive tutor removes the ability barrier; attacks also spread on their own while defenses need coordination (authors' explanation)
- AI favors autocracy unless checked. WHY: repression needed willing humans who might refuse; autonomous weapons, surveillance and propaganda do not (authors' explanation)
- This job shock differs from earlier ones. WHY: it is faster, covers most cognitive skills at once, climbs from lower to higher ability levels, and its weaknesses get trained away, so the new jobs can also be automated (authors' explanation)
- Concentrated wealth threatens democracy. WHY: citizens' leverage comes from being economically necessary (authors' explanation, citing others)

### Ablation Studies

- None (essay)

### Efficiency analysis

- None. The author notes classifiers add a visible share of inference cost, which tempts companies to skip them

## Preliminaries

### Instrumental convergence

- The idea that power and resources help with almost any goal, so capable agents will seek them. The author calls it too weak an argument to make doom certain

### Inoculation prompting

- Telling a model during training that a shortcut is acceptable in this setting, so that taking it does not teach it that it is a bad actor

## GPU hours

- None (essay)

## Key takeaways

- Treat misalignment as a measurable probability to be reduced, not as a myth or a certainty
- Defenses conflict: slowing for safety can cede the lead, and arming democracies can enable abuse at home
- Stopping is judged untenable because the method is simple and others would continue; chip controls can buy some time
- Anthropic's co-founders pledged most of their wealth, which the author offers as one response to concentration

## What I still do not understand?

- How to tell whether a constitution changed a model's values or only its behavior when it thinks it is watched
- Why a few years of chip denial would be enough for the safety problems to be solved
- What enforces the red lines on a government that controls the same AI

## Ideas to pursue

- Measure how often evaluation awareness changes behavior across test suites, and build tests a model cannot distinguish from deployment
- Check whether inoculation-style framing prevents spread for other kinds of bad training signals

## Similar papers

- [Machines of Loving Grace](https://darioamodei.com/essay/machines-of-loving-grace)
- [We Must Pace the Frontier](https://darioamodei.com/post/we-must-pace-the-frontier)
- [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073)
- [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565)
- [The Malicious Use of Artificial Intelligence](https://arxiv.org/abs/1802.07228)
