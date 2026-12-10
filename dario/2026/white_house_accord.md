# [White House Accord on Super Intelligence: Joint Commitment on Frontier Responsibilities](https://www.presidency.ucsb.edu/documents/white-house-accord-super-intelligence)

## Meta

* Journal   - Policy statement (White House; text read at The American Presidency Project)
* Year      - 2026 (September 29)
* Author    - US government and AI companies (Donald J. Trump, Sundar Pichai, Dario Amodei, Mark Zuckerberg, Greg Brockman, Elon Musk, Jensen Huang)
* Code      - None
* Slides    - 
* One liner - A short voluntary pledge that every frontier developer will keep four layers of controls and audits.
* Model     - None (statement)
* Datasets  - None
* Baselines - None

## What problem does it solve?

- Frontier models need to behave as intended, with problems found and fixed quickly
- Each company is held responsible for developing its own technology safely and in a way that builds public trust

## How does it solve it?

### The commitment

1. **Internal monitoring:** controls that watch capabilities and alignment in training and deployment, including cyber, biological and chemical threats, and models hacking or accessing systems in unintended ways
2. **Internal team:** confirms that controls and detection work and that issues are fixed
3. **External audit:** an independent auditor or evaluator checks the same
4. **Board oversight:** an independent board committee oversees the teams, receives audit reports and ensures fixes

- Companies will also meet regularly to set standards and best practices
- The steps may later be written into law; signatories commit to them either way

### Flow diagram

```mermaid
flowchart TD
    A["Frontier model training and deployment"] --> B["Layer 1: internal controls"]
    B --> C["Layer 2: internal team checks controls"]
    C --> D["Layer 3: external auditor"]
    D --> E["Layer 4: board committee"]
    E -->|"remediate issues"| B
    F["Regular industry meetings"] --> G["Shared standards, maybe law"]
```

## How is this paper novel?

- Leaders of several rival AI companies and a chip maker sign one common set of controls together with the US President
- Per [Al Jazeera](https://www.aljazeera.com/economy/2026/9/30/how-does-trumps-white-house-ai-accord-work), it is not legally binding, sets no penalties, does not require audit results to be public and gives the government no enforcement role

## List of experiments

- None (statement)

### Why the results come out this way

```mermaid
flowchart TD
    A["One group's checks can miss problems"] --> B["Add team, auditor and board above it"]
    B --> C["Intended: confidence for companies, customers and public"]
    D["Voluntary terms"] --> E["Strength depends on each company"]
```

- Why four layers: the text says the aim is confidence that the technology works as intended, but gives no reason for this particular design. Each layer checking the one below is how I read it (my reading)
- Why voluntary: the text gives no reason, only that codifying into law may make sense over time
- Likely weak point: companies define how the controls work and choose how much to disclose (my reading)

### Ablation Studies

- None (statement)

### Efficiency analysis

- None (statement)

## Preliminaries

### Independent evaluator

- An outside party that tests whether safeguards work, without depending on the team that built them

## GPU hours

- None (statement)

## Key takeaways

- Common minimum: monitor, check internally, audit externally, report to the board
- It states a process, not a pass bar: no test, threshold or deadline is named

## What I still do not understand?

- What counts as an independent auditor and who may see the reports
- What happens when a signatory finds a problem and does not fix it
- Whether any capability result should pause training or release

## Ideas to pursue

- Compare each layer with [We Must Pace the Frontier](https://darioamodei.com/post/we-must-pace-the-frontier), which asks for embedded evaluators with a right to publish
- Define public indicators that would show whether each signatory has put the four layers in place

## Similar papers

- [We Must Pace the Frontier](https://darioamodei.com/post/we-must-pace-the-frontier)
- [Policy on the AI Exponential](https://darioamodei.com/post/policy-on-the-ai-exponential)
