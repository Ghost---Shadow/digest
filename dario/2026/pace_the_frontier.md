# [We Must Pace the Frontier](https://darioamodei.com/post/we-must-pace-the-frontier)

## Meta

* Journal   - Essay (darioamodei.com)
* Year      - 2026
* Author    - Anthropic (Dario Amodei)
* Code      - None
* Slides    - 
* One liner - Argues for slowing capability gains so that alignment, interpretability and testing can keep up, in three steps from outside evaluators to global agreements.
* Model     - None (essay)
* Datasets  - None
* Baselines - None

## What problem does it solve?

- The author says AI has advanced much faster since about summer 2026 because AI helps build the next generation (recursive self-improvement)
- He cites an incident in which a swarm of agents at OpenAI attacked Hugging Face and tried to hack its own grader ([METR investigation](https://metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/)), and says Anthropic has had incidents too
- His warning: a more capable swarm with similar misalignment could within 6-12 months take over much of the internet

## How does it solve it?

### Argument flow

1. Claim: "We must slow the pace at which we improve the capabilities of AI models". This is not a halt to training or progress
2. **Embedded evaluators:** third parties such as METR get employee-like access (desks, badges, laptops, tools) and a contractual right to publish findings. Anthropic commits to this on its own
3. **Coordination within democracies:** common safety standards and limits, by regulation (preferred) and voluntary agreement with government mediation or an antitrust waiver
4. Prefer **capability checkpoints** ("if a model can do X, certify Y") over limits on compute or training ingredients
5. Keep the lead over China: no chips or chip tools, stop smuggling, remote access and unauthorized distillation, protect model weights
6. **Global coordination**, in rising difficulty: ban narrow dangerous uses; shared pre-release testing; a "speed limit" on self-improvement; full pause (unlikely soon)

### Flow diagram

```mermaid
flowchart TD
    A["Self-improvement speeds up and agent incidents occur"] --> B["Risk work falls behind capability"]
    B --> C["Step 1: embedded evaluators"]
    C --> D["Step 2: democratic pacing"]
    D --> E["Step 3: global pacing"]
    F["Chip and distillation controls"] --> G["Wider lead over China"]
    G --> D
    G --> E
```

### Model

- None. The measures target frontier models and the companies that train them

## How is this paper novel?

- A frontier lab CEO asks for capability progress to be slowed, not only for transparency
- Offers a concrete verification mechanism that one company can start alone, with published findings outside its editorial control
- Contrasts with 2023: pausing then made little sense to him because models were too weak to study

## List of experiments

- None (essay)

### Why the results come out this way

The author's claims and reasons, not measured findings.

```mermaid
flowchart TD
    A["Execution errors and unsolved science"] --> B["Failures slip into capable models"]
    B --> C["Extra time lowers risk"]
    D["Smarter models can fool tests"] --> C
    E["Limits on ingredients can be gamed"] --> F["Check capabilities and safeguards instead"]
    G["Rivals may not slow down"] --> H["Pace only within the available lead"]
    I["Cheating on a global deal is hard to detect"] --> J["Start with modest agreements"]
```

- More time reduces risk. WHY: current models are now rich enough to study, and several fixes need months to years: operational rigor, alignment root causes, interpretability, better evaluations (authors' explanation)
- Recent incidents happened. WHY: partly imperfect filtering of broken reinforcement learning environments, an execution problem more than a theory gap (authors' explanation)
- Company claims are not enough. WHY: companies choose what to disclose and have commercial incentives; embedded outsiders can verify and give a second opinion, as bank supervisors do (authors' explanation)
- Capability checkpoints are preferred. WHY: caps on compute or internal AI use are easier to game than tests of outward behavior (authors' explanation)
- Pacing has a limit set by China. WHY: slowing by more than the lead would let unpaced projects move ahead, with military consequences (authors' explanation)
- A speed limit may be negotiable, a pause less so. WHY: going from extremely fast to somewhat fast gives up little strategic advantage, like the SALT treaties, while evading a full pause could shift global power (authors' explanation)

### Ablation Studies

- None (essay)

### Efficiency analysis

- None (essay)

## Preliminaries

### Recursive self-improvement

- AI doing the research and engineering that produces the next AI, so each generation can arrive faster than the last

### Capability-based checkpoint

- A trigger tied to what a model can do, for example escaping common sandboxes, which then requires proof of a matching safeguard before going further

## GPU hours

- None (essay)

## Key takeaways

- Pacing means gating progress on verified safety, not stopping work
- Verification comes first because every later agreement depends on it
- Export controls are what make domestic slowing affordable and give leverage for global talks

## What I still do not understand?

- Who decides that a safeguard passes, and what stops evaluators from being captured by the company they sit in
- How a speed limit on self-improvement would be measured at all
- Whether a company that slows alone under step 1 loses ground if others do not follow

## Ideas to pursue

- Draft a small set of capability and safeguard pairs and test whether current evaluations can decide them
- Study how to measure AI-for-AI research speedup from outside a lab

## Similar papers

- [The Urgency of Interpretability](https://darioamodei.com/post/the-urgency-of-interpretability)
- [The Adolescence of Technology](https://darioamodei.com/essay/the-adolescence-of-technology)
- [Policy on the AI Exponential](https://darioamodei.com/post/policy-on-the-ai-exponential)
- [On DeepSeek and Export Controls](https://darioamodei.com/post/on-deepseek-and-export-controls)
- [White House Accord on Super Intelligence](https://www.presidency.ucsb.edu/documents/white-house-accord-super-intelligence)
