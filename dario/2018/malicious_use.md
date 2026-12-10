# [The Malicious Use of Artificial Intelligence: Forecasting, Prevention, and Mitigation](https://arxiv.org/abs/1802.07228)

## Meta

* Journal   - arXiv / multi-institution report
* Year      - 2018
* Author    - Future of Humanity Institute, CSER, CNAS, EFF, OpenAI and others (Miles Brundage, Shahar Avin, Jack Clark, Helen Toner, ..., Roman Yampolskiy, Dario Amodei)
* Code      - None
* Slides    - 
* One liner - Maps how near-term AI changes digital, physical and political security threats, and recommends what researchers and policymakers should do.
* Model     - None (policy/security report)
* Datasets  - None
* Baselines - None

## What problem does it solve?

- Misuse of AI had received much less attention than its benefits or than accidental harm
- Particular scenarios had been studied, but not AI plus malicious intent as a whole
- Scope: technology available or plausible within **5 years**; excludes indirect harms (unemployment) and system-level dynamics (safety races)

## How does it solve it?

### Flow diagram

```mermaid
flowchart TD
    A["Security-relevant properties of AI"] --> B["Existing threats expand"]
    A --> C["New threats appear"]
    A --> D["Character of threats changes"]
    B --> E["Digital, physical and political security"]
    C --> E
    D --> E
    E --> F["Four recommendations"]
    E --> G["Four priority research areas"]
    F --> H["Attack vs. defense balance (left open)"]
    G --> H
```

- In the paper: Figure 1 shows image recognition error falling over the years and Figure 2 shows generated faces getting more realistic, both to motivate how fast capabilities grow ([arXiv](https://arxiv.org/abs/1802.07228))

### Process

1. Workshop at the University of Oxford in **February 2017** (AI safety, drones, cybersecurity, autonomous weapons, counterterrorism)
2. Identify security-relevant properties of AI
3. Derive how the threat landscape changes, with illustrative scenarios
4. Analyze three security domains: context, AI-driven changes, existing points of control
5. Propose recommendations and research areas, then analyze the attack/defense equilibrium

### Framework: properties -> implications

- Properties: dual-use; efficient and scalable; can exceed humans; increases anonymity and psychological distance; diffuses rapidly; has novel vulnerabilities (data poisoning, adversarial examples, goal-design flaws)
- Implications: **expands** existing threats, **introduces** new ones, **changes their character** (more effective, finely targeted, hard to attribute, exploiting AI systems)

### Domains

| Domain | Examples of concern |
|---|---|
| Digital | Automated spear phishing, vulnerability discovery, detection evasion, data poisoning, model extraction |
| Physical | Repurposed drones/robots, swarms, subverted autonomous vehicles |
| Political | Mass surveillance, fabricated audio/video, targeted disinformation, flooding information channels |

### Four recommendations

1. Policymakers should work closely with technical researchers
2. AI researchers should take dual use seriously, let it shape priorities, and warn relevant actors early
3. Import best practices from mature fields such as computer security (e.g. red teaming)
4. Widen the set of stakeholders and domain experts

### Four priority research areas

1. **Learn from cybersecurity:** red teaming, formal verification, responsible disclosure, capability forecasting, security tools, secure hardware
2. **Openness models:** pre-publication risk assessment, central access licensing, selective sharing regimes
3. **Culture of responsibility:** education, ethics standards, whistleblowing, better narratives
4. **Technical and policy solutions:** privacy protection, AI for public-good defense, monitoring AI-relevant resources, regulation

## How is this paper novel?

- Broad, cross-institution treatment of **intentional** misuse, complementing accident-focused AI safety work
- Common framework linking cyber, physical and political threats through the same AI properties
- Raised publication norms (delaying or restricting release) as an open question for ML

## List of experiments

- No experiments; evidence is literature review, expert workshop and hypothetical scenarios
- Supporting evidence cited from elsewhere:
  - Security professionals' expectations about AI-enabled attacks (a Black Hat attendee survey)
  - Concentration of the consumer drone market (as a possible point of control)
  - Published proofs of concept, such as automated spear phishing and detection-evading malware

### Why the results come out this way

There are no measured results. This section is the report's causal argument for how threats change.

```mermaid
flowchart LR
    A["Efficient, scalable, easy to copy"] --> B["More actors, more attacks, more targets"]
    A --> C["No more trade-off between scale and tailoring"]
    C --> D["Effective, finely targeted attacks"]
    E["Can exceed human ability"] --> F["Attacks humans could not carry out"]
    G["AI has its own vulnerabilities"] --> F
    H["Anonymity and distance"] --> I["Harder attribution, more willing attackers"]
    J["Physical defense is costly, attack tools are widespread"] --> K["Defense gap in the near term"]
```

- **Existing threats grow:** tasks that needed skilled labor become cheap, repeatable and easy to spread (authors' explanation)
- **New threats appear:** AI can do things people cannot, such as steering swarms or mimicking voices, and deployed AI can be fooled in new ways (authors' explanation)
- **Attacks become more effective and targeted:** attackers no longer have to choose between reaching many targets and tailoring to each one (authors' explanation)
- **Limiting diffusion is hard:** software and findings travel easily, results are quickly replicated and the field is very open (authors' explanation)
- **Physical defense lags more than digital:** attacks can happen anywhere, defenses are capital-intensive, and there is no central chokepoint like a large platform (authors' explanation)
- **Authoritarian states gain a particular advantage:** data they already collect was too costly to use, and AI makes sifting it cheap (authors' explanation)
- **Available defenses may go unused:** those harmed by weak security often cannot fix it themselves (authors' explanation)
- **Protecting people from manipulation looks harder than protecting systems:** the report says defense is likely to win where fixes are visible, need little coordination and match incentives, then names manipulation as a threat without such fixes (authors' explanation). It does not say which of the three is missing

### Ablation Studies

- None

### Efficiency analysis

- Qualitative economic argument only: how AI changes the cost of attacking relative to its payoff and targeting

## Preliminaries

### Dual-use technology

- The same capability serves beneficial and harmful ends (vulnerability scanners; delivery drones)

### Spear phishing

- Phishing personalized with information about the target; effective but labor-intensive, which is what automation changes

## GPU hours

- None.

## Key takeaways

- The main shift is cheaper, more scalable and more targeted attacks, not only exotic new ones, because automation removes the labor limit
- The same traits help defenders; the long-run balance is explicitly **left unresolved**
- Securing people against manipulation looks much harder than securing digital systems
- Defense for ordinary users likely has to be built into widely used platforms, which concentrates power

## What I still do not understand?

- What measurable criteria should trigger restricted publication?
- Does AI favor attack or defense in each domain, and how would we tell early?

## Ideas to pursue

- Score the report's 5-year forecasts against what actually happened with LLMs
- Build capability evaluations that give early warning for the digital and political threats listed
- Study staged release and API-only access as realized versions of the openness proposals

## Similar papers

- [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565)
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [Red Teaming Language Models to Reduce Harms](https://arxiv.org/abs/2209.07858)
