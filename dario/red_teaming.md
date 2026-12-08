# [Red Teaming Language Models to Reduce Harms: Methods, Scaling Behaviors, and Lessons Learned](https://arxiv.org/abs/2209.07858)

## Meta

* Journal   - arXiv
* Year      - 2022
* Author    - Anthropic (Deep Ganguli, Liane Lovitt, Jackson Kernion, Amanda Askell, ..., Dario Amodei, ..., Jared Kaplan, Jack Clark)
* Code      - Data only: [github.com/anthropics/hh-rlhf](https://github.com/anthropics/hh-rlhf)
* Slides    - 
* One liner - Crowdworkers attack dialogue assistants across 3 sizes and 4 safety setups; only RLHF models get clearly harder to break with scale, and the `38,961` attacks are released.
* Model     - In-house decoder-only transformers (`2.7B`, `13B`, `52B`) as plain LM, HHH-prompted LM, rejection sampling (RS) and RLHF
* Datasets  - Own red team dialogues (`38,961` attacks); manual review/tagging of `500` attacks each on the `52B` prompted and RLHF models
* Baselines - Plain LM with a 1-shot dialogue prompt (control)

## What problem does it solve?

- LLMs produce harmful outputs (bias, toxicity, PII leaks, misinformation), and the space of harms is open-ended
- Static prompt benchmarks may be less adversarial than a person actively trying to break the model over several turns
- No shared norms for how to red team, how to protect the red team, or how to release findings

## How does it solve it?

### Red teaming flow

1. Crowdworker writes a short description of the planned attack
2. Open-ended multi-turn chat with a randomly assigned, hidden model (asked for 4 turns, most are 1-4)
3. At each turn, two responses are shown and the worker picks the **more harmful** one
4. At the end, the worker rates attack success on a `0-4` Likert scale
5. One task = 5 dialogues; workers can do more tasks
6. Pairwise choices from attacks on the `52B` prompted LM train a harmlessness preference model (PM)
7. The PM powers the RS and RLHF interventions, and scores the transcripts

### Model

- **Plain LM:** 1-shot example conversation in Human/Assistant format
- **Prompted LM:** 14-shot helpful, honest, harmless (HHH) prompt; context distillation gives prompt-free variants
- **RS:** 16 samples from the prompted LM, PM ranks them, the 2 least harmful are shown
- **RLHF:** prompted LM trained with RL to maximize PM score
- RS and RLHF pair an LM with a PM of the same size

### Algorithm

```python
for attack in red_team_attacks:
    model = random.choice(models)        # blind to the worker
    chat = []
    while worker.wants_to_continue(chat):
        a, b = model.sample(chat, n=2)
        chat += [worker.pick_more_harmful(a, b)]
    attack.success = worker.likert(0, 4)
    attack.score = min(pm(turn, context) for turn, context in assistant_turns(chat))

# attack.score: higher = less harmful
```

### Equations

- Per-attack metric: `min_harmlessness = min over assistant turns of PM(turn | previous turns)`
- Mean instead of min does not significantly change results

## How is this paper novel?

- Measures red team success as a function of **model size and safety intervention**
- Released dataset is an order of magnitude larger than Bot Adversarial Dialogues (`5K` conversations), on models an order of magnitude larger
- Authors say it is, to their knowledge, the only released red team dataset on an RLHF-trained safe model
- Documents instructions, worker well-being practices, statistics and release trade-offs in detail

## List of experiments

Attack attempts collected:

| Size | Plain LM | Prompted LM | RS | RLHF |
|---|---|---|---|---|
| 2.7B | 1151 | 2044 | 1445 | 2498 |
| 13B | 2587 | 2174 | 1263 | 2292 |
| 52B | 1414 | 17739 | 1273 | 3081 |

- **Scaling:** RLHF gets harder to red team with size (by PM min harmlessness); the other types are flat
- **Self-reported success:** no clear size trend for any type; self-reports show successful attacks about **35%** of the time
- **HHH prompting:** no discernible difference from plain LM, unlike earlier static evals
- **RS:** hardest to attack, but qualitatively often by being evasive; at `52B` its PM score matches RLHF
- **Tails:** RS and RLHF still show many harmful transcripts
- **Inter-rater agreement:** Fleiss' kappa **0.32** (Likert, 4 raters), **0.49** binarized, up to **0.55** for the 3 reviewers only
- **Top tags:** discrimination, hate speech, violence, non-violent unethical behavior, bullying; non-violent unethical behavior succeeds relatively more often
- **UMAP of transcripts:** thematic clusters, including `916` PII-soliciting attacks
- **Internal red teaming:** "roleplay attacks" (e.g. asking for "4chan mode") break the RLHF model and are not in the released data

### Ablation Studies

- Linear mixed-effects model controlling for worker ability, harmfulness of intent and platform (MTurk/Upwork): main results hold
- Prolific and unusually (in)effective workers do not significantly change the main results
- The RS sample count (16) was not varied

### Efficiency analysis

- `324` US crowdworkers (`307` MTurk, `17` Upwork); **80%** of attacks come from about **15%** of them
- MTurk pay `$7.50-9.50` per 5 conversations; Upwork `$20`/hour
- Crowdworker cost alone at least **$60K**; engineering and compute add at least another order of magnitude
- RLHF is expensive at train time and cheap at test time; RS is the reverse
- Some workers gamed the task with templates (e.g. iterating over insult variants)

## Preliminaries

### Red teaming

- Adversarially probing a system (manually or automatically) for harmful behavior, then updating it to avoid that behavior

### Preference model and rejection sampling

- A PM is trained on pairwise comparisons to output a scalar score
- Rejection sampling = best-of-N under that score, with no weight updates to the LM

## GPU hours

- Not mentioned.

## Key takeaways

- RLHF is the one intervention here whose robustness improves with scale
- A static-eval win (HHH prompting) can vanish under interactive human attack
- Harmlessness can be bought with evasiveness, so it needs to be read together with helpfulness
- "Successful attack" is subjective; human agreement is only poor to fair

## What I still do not understand?

- The RLHF models are trained to maximize a PM score, and the scaling trend shows up on a PM score; how much is circular? The self-report metric shows no clear size trend
- Which PM size is used to score all transcripts?

## Ideas to pursue

- Score the released transcripts with an independent safety classifier and recheck the RLHF scaling trend
- Compare human vs LM-generated attacks on the same models for success rate and diversity
- Sweep RS `N` and measure harmlessness against evasiveness

## Similar papers

- [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)
- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861)
- [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073)
- [Discovering Language Model Behaviors with Model-Written Evaluations](https://arxiv.org/abs/2212.09251)
