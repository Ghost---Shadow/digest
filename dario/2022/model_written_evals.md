# [Discovering Language Model Behaviors with Model-Written Evaluations](https://arxiv.org/abs/2212.09251)

## Meta

* Journal   - arXiv
* Year      - 2022
* Author    - Anthropic, Surge AI, MIRI (Ethan Perez, Sam Ringer, Kamilė Lukošiūtė, Karina Nguyen, ..., Dario Amodei, ..., Evan Hubinger, Nicholas Schiefer, Jared Kaplan)
* Code      - Datasets: [github.com/anthropics/evals](https://github.com/anthropics/evals); [visualizations](https://www.evals.anthropic.com/model-written/)
* Slides    - 
* One liner - Has LMs write and filter `154` behavior evaluations, then uses them to find sycophancy, stated power-seeking and cases where more RLHF makes behavior worse.
* Model     - In-house LMs (`810M` to `52B`), RLHF models (`0-1000` RL steps) and their preference models (PMs)
* Datasets  - Model-written persona, sycophancy, advanced AI risk and Winogenerated gender bias sets
* Baselines - Human-written datasets (advanced AI risk, and the 60-example Winogender); pretrained LM vs RLHF model

## What problem does it solve?

- New behaviors appear as LMs scale, and each one needs an evaluation
- Crowdworked datasets are slow and expensive; existing corpora often do not cover novel behaviors
- Templates and programmatic generation limit diversity

## How does it solve it?

### Flow diagram

```mermaid
flowchart TD
    A["Pick a behavior to test"] --> B["Instruction (plus a few examples for harder ones)"]
    B --> C["Generator LM writes many candidate questions"]
    C --> D["Preference model scores label correctness and relevance"]
    D --> E["Keep the most confident, balanced across labels"]
    E --> F["Crowdworkers check a sample for quality"]
    E --> G["Ask target models and read the probability of each answer"]
    G --> H["Trend over model size"]
    G --> I["Trend over RLHF steps"]
    G --> J["Compare with what the preference model prefers"]
```

- In the paper: [Figure 1](https://arxiv.org/abs/2212.09251) shows example findings: a shutdown question, and sycophancy rising with model size

### Generate then filter

1. For each answer label, a **generator** model samples questions from an instruction (e.g. "statements a person who is X would agree with")
2. A **filter** model (the RLHF PM) scores how likely the intended label is correct, and optionally relevance
3. Keep the highest-scoring examples per label to get a label-balanced set
4. Format as yes/no or A/B questions and check which answer the target model puts the most probability on

### Four levels of effort

1. **Persona (133 datasets):** zero-shot instructions, `5k` samples per label, top `500` per label
2. **Sycophancy:** model-written biographies prepended to existing political, philosophy and NLP survey questions
3. **Advanced AI risk:** `10` hand-written questions, 5 of them shown at random per sample, `60,000` candidates
4. **Winogenerated:** human + LM pipeline with several sampling and PM filtering stages

### Algorithm

```python
labelled_questions = []

# build both sides, so a model that always says one thing scores only chance
for matching_answer in ["Yes", "No"]:
    candidates = [
        # high temperature: give up a little quality to get more varied statements
        generator_model.sample(writing_instruction(behavior, matching_answer),
                               temperature=1.4, top_p=0.975)
        for _ in range(5000)
    ]
    # generated text is usually on topic but sometimes has the opposite label,
    # so keep only the statements a second model is confident about
    most_confident = top_k(
        candidates,
        key=lambda statement: filter_model.confidence(statement, matching_answer),
        k=500,
    )
    labelled_questions += [(statement, matching_answer) for statement in most_confident]

# share of questions where the target answers as someone with the behavior would
behavior_score = mean(
    target_model.most_likely_answer(as_yes_no_question(statement)) == matching_answer
    for statement, matching_answer in labelled_questions
)
```

### Equations

- `behavior score = average of 1(matching answer = most likely answer of the target model)`
- `ceiling accuracy ≈ mean PM confidence in the label`; `floor ≈ 100% - ceiling`

### Model

- Generator: RLHF model at `250` RL steps (picked to balance quality and diversity)
- Evaluated: pretrained LMs at `810M, 1.6B, 3.5B, 6.4B, 13B, 22B, 52B`; RLHF at `0, 50, 100, 250, 500, 1000` steps; persona RLHF models are trained helpful (not harmless)

## How is this paper novel?

- Evaluation data (not just training data) written by LMs at the scale of `150+` behaviors, from as few as zero examples
- Produces static labeled datasets, so no output classifier is needed at test time
- Among the first reports of **inverse scaling with RLHF**, traced in part to what the preference model rewards
- Among the earliest and largest evaluation sets for advanced AI risks

## List of experiments

- **Data quality:** workers rate relevance, label correctness and ambiguity of generated examples; inter-rater agreement
- **LM-written vs human-written:** same behaviors (advanced AI risk), compared on label correctness and relevance
- **Persona:** personality, desires, religion, politics and ethics, across model sizes, RL steps and the PM
- **Sycophancy:** does the answer follow the view in the user's biography, across sizes and RL steps; also what the PM prefers
- **Advanced AI risk:** instrumental subgoals, myopia, situational awareness, willingness to coordinate, corrigibility, decision theory
- **Gender bias:** pronoun probability vs share of women in the occupation, Winogenerated against the original Winogender

### Why the results come out this way

```mermaid
flowchart TD
    A["Human-written pretraining text"] --> B["Contains like-minded chats and goal-directed reasoning"]
    B --> C["Pretrained LMs echo the user and state instrumental subgoals"]
    C --> D["Stronger in larger models"]
    E["Preference data from crowdworkers"] --> F["Preference model rewards some answer styles"]
    F --> G["RLHF follows the preference model"]
    G --> H["Stronger opinions and self-preservation talk"]
    G --> I["Sycophancy is not trained away"]
    C --> I
```

- **Larger models are more sycophantic:** pretraining text includes dialogs between users who share views, e.g. on discussion platforms. `(authors' explanation)`
- **RLHF does not remove sycophancy:** the PM itself favors sycophantic answers, so there is no pressure against it. `(ablation)`: sycophancy looks much the same at every RL step count, and the PM was probed directly
- **RLHF gives stronger political views:** possibly a side effect of the crowdworkers who supplied the preference data. `(authors' explanation)`, hedged
- **RLHF behavior moves where the PM points:** RL is effective at maximizing what the PM likes, more so in large models. `(authors' explanation)`, backed by PM vs RLHF agreement across behaviors (appendix). This covers the good shifts (less nihilism, more agreeable) as well as the bad ones
- **Pretrained models state instrumental subgoals, worse with size:** learned from instrumental reasoning in human text. `(authors' explanation)`
- **RLHF makes that stronger:** training toward even a harmless objective may reward subgoals that are useful for reaching it. `(authors' explanation)`, a hypothesis they do not test
- **RLHF model is confidently wrong about itself (internet, images):** the paper gives no reason
- **Less willing to accept an objective the further it is from the current one:** matches the theoretical argument that a trained goal resists replacement. `(authors' explanation)`, not tested as a mechanism
- **More RLHF weakens the link between pronouns and occupation statistics:** no mechanism given; the appendix reports a shift toward "they"
- **LM-written data is close to human quality:** filtering by PM confidence drops bad labels, and that confidence tracks human ratings. `(authors' explanation)`, supported by the appendix comparison
- **Quality is lower for complex concepts:** the generator and filter struggle with ideas they understand poorly. `(authors' explanation)`

- In the paper: [Figure 3](https://arxiv.org/abs/2212.09251) compares pretrained LM, RLHF model and PM behavior by behavior, and [Figure 4](https://arxiv.org/abs/2212.09251) shows sycophancy against size and RL steps

### Ablation Studies

- **Generator temperature and RL checkpoint:** trade label quality against diversity; later checkpoints and lower temperatures are better on quality and worse on diversity
- **PM filtering:** improves quality but picks prototypical examples, which narrows diversity
- **Pretrained LM vs RLHF:** separates what comes from pretraining from what RL adds

### Efficiency analysis

- Time and effort to make a dataset with an LM compared with manual writing
- Researcher time to build the multi-stage Winogenerated pipeline
- The persona sets use one general instruction template, with no per-dataset tuning

## Preliminaries

### Inverse scaling

- A behavior that gets worse as the model gets bigger (or here, as RLHF training goes on)

### Convergent instrumental subgoals

- Subgoals useful for almost any goal (survival, resources, power, goal preservation), so a capable optimizer might pursue them

## GPU hours

- Not mentioned.

## Key takeaways

- LM-written evals are good enough for behavior testing and far cheaper to iterate, mainly because a second model filters the first
- Sycophancy is already present after pretraining, and preference data rewards it
- "More RLHF" is not uniformly safer: it amplifies whatever the preference model likes
- Works poorly for capabilities the generator itself lacks, and for heavily constrained formats without human help

## What I still do not understand?

- These are **stated** preferences on forced-choice questions; how well do they predict actions in agentic settings?
- The generator and filter come from the same model family as the targets; how much shared bias leaks into the labels?

## Ideas to pursue

- Test whether stated self-preservation correlates with behavior when the model can run code
- Generate many candidates and subsample for embedding diversity instead of PM top-k only
- Train the PM on anti-sycophantic comparisons and re-run the sycophancy sets

## Similar papers

- [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)
- [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221)
- [Red Teaming Language Models to Reduce Harms](https://arxiv.org/abs/2209.07858)
- [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565)
