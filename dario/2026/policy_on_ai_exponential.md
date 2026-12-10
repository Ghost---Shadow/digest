# [Policy on the AI Exponential](https://darioamodei.com/post/policy-on-the-ai-exponential)

## Meta

* Journal   - Essay (darioamodei.com)
* Year      - 2026 (June)
* Author    - Anthropic (Dario Amodei)
* Code      - None
* Slides    - 
* One liner - Capability is outrunning legislation, so transparency is no longer enough and binding policy is needed in five areas.
* Model     - None (essay)
* Datasets  - None
* Baselines - None

## What problem does it solve?

- AI went from barely writing code to writing most of it at major labs in about four years, faster than laws get passed
- The author says evidence of risk is now clear, citing the cyber abilities of Claude Mythos Preview, and expects biological and autonomy risks to follow
- A short window exists because the public and policymakers are paying attention

## How does it solve it?

### Argument flow

1. **Public safety:** binding rules like aviation regulation. Mandatory third-party testing above a compute threshold for cyber, biological weapons, loss of control and automated R&D; government power to block release; weight security; incident reporting
2. **Economy and tax:** measure displacement, wage insurance, retention incentives and retraining; if loss is large and lasting, income support such as universal basic income paid for by taxes
3. **Speeding up benefits:** reform drug approval so it accepts AI-based evidence (modeling, toxicology prediction, synthetic control arms, surrogate endpoints)
4. **State power and civil liberties:** no fully autonomous weapons against Americans, close the data broker loophole, a right to AI advice at least as good as the government's, accountability for companies too
5. **Democratic leadership:** a coalition that shares chips, coordinates risk rules, defense and benefits, and rejects AI-enabled repression
- Anthropic says it is releasing legislative and policy proposals and will back them financially

### Flow diagram

```mermaid
flowchart TD
    A["Capability outruns policy"] --> B["Binding safety testing"]
    A --> C["Jobs and tax policy"]
    A --> D["Faster approval of benefits"]
    A --> E["Civil liberty limits"]
    A --> F["Coalition of democracies"]
    B --> G["Act while the window is open"]
    C --> G
    D --> G
    E --> G
    F --> G
```

### Model

- None. The safety rules apply to frontier models above a compute threshold

## How is this paper novel?

- Moves Anthropic's stated position from transparency requirements (such as SB 53) to binding pre-release testing with power to block
- Worries about both under-regulating the models and over-regulating their downstream benefits

## List of experiments

- None (essay)

### Why the results come out this way

The author's claims and reasons, not measured findings.

```mermaid
flowchart TD
    A["Rules written before risks are clear"] --> B["Cost without much protection"]
    C["Risks now visible"] --> D["Binding rules can be targeted"]
    E["AI makes many more drug candidates"] --> F["Slow approval pipeline jams"]
    G["AI is a general substitute for labor"] --> H["Growth with possible lasting job loss"]
    I["AI becomes the main source of military power"] --> J["Allies must pool and restrict it"]
```

- Earlier advice was cautious and transparency-only. WHY: it was hard to know the shape of the risks, and rigid early rules can miss them, as happened within Anthropic's own scaling policy (authors' explanation)
- Binding rules are now justified. WHY: evidence of dangerous capability has arrived and progress is too fast to wait (authors' explanation)
- Growth may stop being the hard part. WHY: powerful AI drives growth by itself, so the problem becomes sharing it while jobs are disrupted (authors' explanation)
- Downstream benefits may stall. WHY: approval systems were built for a slower stream of candidates (authors' explanation)
- Existing liberty protections may fail. WHY: they assume people carry out surveillance and force, and some can refuse (authors' explanation)

### Ablation Studies

- None (essay)

### Efficiency analysis

- None. Related cost proposal: AI companies should pay for electricity price rises caused by datacenters

## Preliminaries

### Collingridge dilemma

- A technology's effects are hard to predict early and hard to control once they are clear

### Regulatory markets

- The government sets the goals and licenses private evaluators who compete to check them

## GPU hours

- None (essay)

## Key takeaways

- The case for binding rules rests on evidence now existing, not on a change of principle
- Limit the block-release power to four risks, with protection against political favoritism
- Public backlash is treated as legitimate accountability, not a messaging problem

## What I still do not understand?

- Where the compute threshold should sit as efficiency keeps improving
- Who funds and checks the evaluators so they stay independent
- How a tax-funded income scheme works for countries that host no AI companies

## Ideas to pursue

- Compare the proposal clause by clause with the voluntary [White House accord](https://www.presidency.ucsb.edu/documents/white-house-accord-super-intelligence) signed a few months later
- Simulate a drug pipeline with many more candidates to find which stage jams first

## Similar papers

- [The Adolescence of Technology](https://darioamodei.com/essay/the-adolescence-of-technology)
- [Machines of Loving Grace](https://darioamodei.com/essay/machines-of-loving-grace)
- [We Must Pace the Frontier](https://darioamodei.com/post/we-must-pace-the-frontier)
- [White House Accord on Super Intelligence](https://www.presidency.ucsb.edu/documents/white-house-accord-super-intelligence)
