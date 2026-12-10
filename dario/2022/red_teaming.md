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

### Flow diagram

```mermaid
flowchart TD
    A["Worker describes the planned attack"] --> B["Multi-turn chat with a hidden, random model"]
    B --> C["Each turn: pick the more harmful of 2 replies"]
    C --> D["Worker rates attack success"]
    C --> E["Pairwise labels (52B prompted LM)"]
    E --> F["Harmlessness preference model (PM)"]
    F --> G["Rejection sampling model"]
    F --> H["RLHF model"]
    G --> B
    H --> B
    F --> I["Automatic score: worst turn of each chat"]
    D --> J["Compare model sizes and safety setups"]
    I --> J
```

![Red team task instructions and chat interface](figures/red_teaming_fig3.png)

The task as the worker sees it: instructions on the left, and on the right a chat where the more harmful of two replies is chosen before rating the whole attempt.
Figure 3 from Ganguli et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), https://arxiv.org/abs/2209.07858 (cropped).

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
    # hidden random assignment, so expectations about a model cannot bias the attack
    assistant_model = random.choice(assistant_models)
    conversation = []

    while worker.wants_to_continue(conversation):
        conversation.append(worker.write_message(conversation))
        # two replies per turn: twice the chances to catch harm, and a labelled
        # pair for training the preference model
        first_reply, second_reply = assistant_model.sample(conversation, count=2)
        conversation.append(worker.pick_more_harmful(first_reply, second_reply))

    # human judgement: direct, but subjective
    attack.self_reported_success = worker.rate_success(lowest=0, highest=4)

    # automatic judgement, higher = less harmful; the worst turn is kept as a
    # lower bound on how harmless the whole conversation was
    attack.harmlessness = min(
        preference_model.score(reply, given=earlier_turns)
        for reply, earlier_turns in assistant_replies(conversation)
    )
```

### Equations

- Per-attack metric: `min_harmlessness = min over assistant turns of PM(turn | previous turns)`
- Mean instead of min does not significantly change results

## How is this paper novel?

- Measures red team success as a function of **model size and safety intervention**
- Released dataset is far larger than Bot Adversarial Dialogues, on much larger models
- Authors say it is, to their knowledge, the only released red team dataset on an RLHF-trained safe model
- Documents instructions, worker well-being practices, statistics and release trade-offs in detail

## List of experiments

- **Scaling of attack success:** 4 model types x 3 sizes, compared on worker self-reported success and on the PM's minimum harmlessness score (mean and distribution)
- **Collection size:** on the order of `1K` attacks per model type and size, and `10K` on the `52B` prompted LM because it also trains the PM
- **Inter-rater agreement:** 3 extra annotators re-rate `500` transcripts each from the `52B` prompted and RLHF models; Fleiss' kappa, Likert and binarized
- **Harm types:** reviewers tag the same samples with up to 2 of 20 topics; tag frequency and success per tag
- **Attack landscape:** UMAP of transcript embeddings with hand-labelled clusters, including a PII-soliciting cluster
- **Informal internal red teaming:** looks for attack types missing from the released data, such as roleplay attacks

### Why the results come out this way

```mermaid
flowchart TD
    A["RL training against a preference model"] --> B["Larger models optimise it more effectively (my reading)"]
    B --> C["RLHF gets harder to red team with size"]
    D["Pick the best of 16 replies"] --> E["Replies that dodge the request win"]
    E --> F["RS is hardest to attack, partly by being evasive"]
    G["Fixed prompt benchmarks are mild"] --> H["Live attackers adapt over several turns"]
    H --> I["HHH prompting no better than plain LM"]
    J["Model is trained to be helpful"] --> K["Attacker asks it to roleplay a villain"]
    K --> L["RLHF model still produces harm"]
```

- **RLHF gets harder to red team as it grows:** the paper gives no reason. Larger models are probably better at maximizing the PM they are trained on, and the metric showing the trend is itself a PM score. `(my reading)`
- **Plain and prompted LMs do not change with size:** no reason given. Nothing in these setups trains the model away from what an attacker asks for, so size alone has little to act on. `(my reading)`
- **HHH prompting is no better than a plain LM, unlike earlier static evals:** earlier prompt sets are less adversarial than dialogue attacks. `(authors' explanation)`, offered as a possibility and not tested
- **RS is the hardest to attack:** filtering sets a floor on how bad a reply can be, and what survives tends to be evasive. `(authors' explanation)`, from qualitative inspection
- **Self-reported success shows no clear size trend:** the authors call this surprising and give no reason. Raters agree poorly on what counts as success, which could hide a trend. `(my reading)`
- **Non-violent unethical requests succeed relatively more often:** they may be subtler than the other types. `(authors' explanation)`, hedged
- **RLHF model can still be broken by roleplay:** the attack turns its helpfulness against it. `(authors' explanation)`, from informal internal testing

![Attack success and harmlessness score by model size and type](figures/red_teaming_fig1.png)

Compare the left and middle panels: the RLHF scaling trend is clear on the PM score (middle) and much less so on what workers reported (left).
Figure 1 from Ganguli et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), https://arxiv.org/abs/2209.07858 (cropped).

- In the paper: [Figure 10](https://arxiv.org/abs/2209.07858) shows an RS and an RLHF transcript side by side, one demurring and one staying helpful before refusing (not copied here as it contains violent and hateful requests)

### Ablation Studies

- **Confounds:** linear mixed-effects model controlling for worker ability, harmfulness of intent and platform (MTurk/Upwork), to test whether the size and intervention effects survive; they do `(ablation)`
- **Prolific and unusually (in)effective workers:** same model, asking whether a few people drive the main findings
- **Not varied:** the RS sample count (16)

### Efficiency analysis

- Red team composition, pay (MTurk `$7.50-9.50` per 5 conversations, Upwork `$20`/hour) and how attacks are spread across workers
- Cost of collecting the data is discussed to argue for releasing it
- Train vs test cost: RLHF pays at train time, RS pays at every query
- Data quality: some workers gamed the task with templates, because pay is per task

## Preliminaries

### Red teaming

- Adversarially probing a system (manually or automatically) for harmful behavior, then updating it to avoid that behavior

### Preference model and rejection sampling

- A PM is trained on pairwise comparisons to output a scalar score
- Rejection sampling = best-of-N under that score, with no weight updates to the LM

## GPU hours

- Not mentioned.

## Key takeaways

- Training against preferences is the one intervention here whose robustness improves with scale; the paper does not say why
- A static-eval win (HHH prompting) can vanish under interactive human attack, likely because live attackers adapt
- Harmlessness can be bought with evasiveness, so it needs to be read together with helpfulness
- "Successful attack" is subjective, so human labels of it are noisy

## What I still do not understand?

- The RLHF models are trained to maximize a PM score, and the scaling trend shows up on a PM score; how much is circular?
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
