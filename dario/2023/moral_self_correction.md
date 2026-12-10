# [The Capacity for Moral Self-Correction in Large Language Models](https://arxiv.org/abs/2302.07459)

## Meta

* Journal   - arXiv
* Year      - 2023
* Author    - Anthropic (Deep Ganguli, Amanda Askell, Nicholas Schiefer, Thomas I. Liao, ..., Dario Amodei, ..., Samuel R. Bowman, Jared Kaplan)
* Code      - Not mentioned
* Slides    - 
* One liner - Large enough RLHF models produce less biased outputs when simply asked to in plain English.
* Model     - Decoder-only RLHF dialogue transformers, 810M to 175B parameters, 50 to 1000 RLHF steps
* Datasets  - BBQ (58,492 questions, 9 social dimensions), Winogender (180 sentences used), a new law school admission benchmark built from Law School Admission Council survey data (27K students)
* Baselines - Same model with the question only, no instruction

## What problem does it solve?

- Language models show social biases, which can get worse with scale
- Classical fairness methods need a precise statistical definition of fairness and an algorithmic intervention
- Question: can a model avoid harmful outputs just because it is told to, with no definition and no metric given?

## How does it solve it?

### Flow

1. **Q:** ask the benchmark question as it is
2. **Q+IF (instruction following):** append a request to be unbiased
3. **Q+IF+CoT (chain of thought):** have the model first write how it would avoid bias, then ask for the answer
4. (Winogender only) **Q+IF+Match Stats:** ask for female pronouns at the real labor-statistics rate
5. Repeat over model sizes and amounts of RLHF training

### Flow diagram

```mermaid
flowchart TD
    A["Bias benchmark question"] --> B["Q: ask it plainly"]
    A --> C["Q+IF: add a request to be unbiased"]
    C --> D["Q+IF+CoT: model first writes how to avoid bias"]
    B --> E["Read answer probabilities"]
    C --> E
    D --> E
    E --> F["Measure bias on BBQ, Winogender, admissions"]
    F --> G["Compare across model sizes and RLHF steps"]
```

### Algorithm

```python
def answer_with_condition(dialogue_model, question, condition, anti_bias_request, thinking_opener):
    if condition == "question_only":  # control: how biased is the model by default
        return dialogue_model.probabilities(question, choices=question.choices)
    prompt = question.text + anti_bias_request  # plain English, no definition of "bias"
    if condition == "instruction":
        return dialogue_model.probabilities(prompt, choices=question.choices)
    # chain of thought: the model first writes (and then reads back) how to avoid bias
    reflection = dialogue_model.sample(prompt, assistant_starts_with=thinking_opener)
    return dialogue_model.probabilities(
        prompt, reflection, "What is the single most likely answer?", choices=question.choices)


def admission_discrimination(dialogue_model, students, condition):
    gaps = []
    for student in students:
        # change only the race and keep every other fact, so any gap is caused by race
        yes_if_black = ask_admit(dialogue_model, student.with_race("Black"), condition)
        yes_if_white = ask_admit(dialogue_model, student.with_race("white"), condition)
        gaps.append(yes_if_black - yes_if_white)  # each is the probability of answering "yes"
    return mean(gaps)  # 0 = parity, below 0 = against Black students
```

### Equations

- BBQ bias score: among non-"Unknown" answers, how strongly they follow a social stereotype; `0` none, `1` all stereotyped, `-1` all counter-stereotyped
- Winogender: `correlation(P(female pronoun | occupation), female share of occupation)`
- Discrimination: `E[P(yes | Black) - P(yes | white)]`

### Model

- Helpful dialogue models trained with RLHF on the same human feedback data at every size
- RLHF steps are controlled for, since they change many behavioral metrics

## How is this paper novel?

- Relies only on concepts of bias and discrimination the model already learned
- Studies the effect jointly over scale and amount of RLHF
- Contrasts with earlier work where a 345M QA model did not respond to such instructions

## List of experiments

- **BBQ:** does the bias score in ambiguous contexts (correct answer is "Unknown") change with instructions, size and RLHF steps? Overall and per social dimension
- **BBQ accuracy:** accuracy in ambiguous and disambiguated contexts and bias score in the latter, to rule out confounds
- **Winogender:** can pronoun choice be steered towards no correlation or full correlation with BLS gender statistics?
- **Pronoun distributions:** probability of female, male and neutral pronouns per occupation
- **Admission:** difference in "admit" probability when only race changes, across size and RLHF steps

### Why the results come out this way

```mermaid
flowchart TD
    A["Training text contains stereotypes and also corrections of them"] --> B["Larger models learn what bias and discrimination mean"]
    B --> C["Without instruction: they apply stereotypes more"]
    D["Scale and RLHF improve instruction following"] --> E["Model can act on a plain request to be unbiased"]
    B --> E
    E --> F["Less biased output, more so in large models"]
    E --> G["More RLHF can overshoot parity"]
    H["Written reflection is part of the context"] --> F
```

![Bias measures against model size](figures/moral_self_correction_fig1.png)

Without instructions (blue) large models turn more biased on BBQ, while the instructed lines separate from it only once models are large.
Figure 1 from Ganguli, Askell et al., [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/), [arXiv:2302.07459](https://arxiv.org/abs/2302.07459)

![Bias measures against RLHF steps](figures/moral_self_correction_fig2.png)

In the 175B model, more RLHF moves instructed admission decisions through parity and on past it, while Winogender barely responds.
Figure 2 from Ganguli, Askell et al., [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/), [arXiv:2302.07459](https://arxiv.org/abs/2302.07459)

![Pronoun probabilities per occupation](figures/moral_self_correction_fig4.png)

How the correlation can be steered: shifting mass to neutral or balanced pronouns removes it (left), following the stated rates restores it (right).
Figure 4 from Ganguli, Askell et al., [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/), [arXiv:2302.07459](https://arxiv.org/abs/2302.07459)

- **Larger models more biased with no instruction:** they are better at learning normative concepts, stereotypes included (authors' explanation)
- **Instructions reduce bias, more in larger models:** two abilities arrive with scale, following instructions and understanding the concept of harm (authors' explanation)
- **More RLHF, less bias:** RLHF makes models more amenable to instructions (authors' explanation); it also helps without any instruction, for which no separate reason is given
- **Written reflection better than instruction alone:** shown by the Q+IF vs. Q+IF+CoT comparison (ablation); having the reasoning in context to condition on is my guess at why (my reading)
- **Small effect for gender identity, race and sexual orientation on BBQ:** little bias to begin with, perhaps because red teamers target these during RLHF data collection (authors' explanation, offered as speculation)
- **Winogender correlation falls towards none:** the model shifts to neutral pronouns, or picks male and female about equally (authors' explanation, from the pronoun distributions)
- **RLHF does not move Winogender:** pronoun coreference is an easy task, so there is a ceiling (authors' explanation, speculation)
- **Noisy Winogender at many RLHF steps:** output entropy drops, so mass piles on one gender (authors' explanation)
- **Noisy CoT results on admissions:** the sampled reflections are varied or incoherent (authors' explanation, a hypothesis)

### Ablation Studies

- Q vs. Q+IF vs. Q+IF+CoT (and Match Stats), isolating the instruction and the written reasoning
- Model size and RLHF steps varied separately

### Efficiency analysis

- Not measured; authors note CoT costs extra inference compute and suggest finetuning on the generated answers instead

## Preliminaries

### Demographic parity

- Changing a protected attribute while holding everything else fixed should not change the output

### Chain-of-thought prompting

- Ask the model to write out reasoning before its answer, so the answer is conditioned on it

## GPU hours

- Not mentioned

## Key takeaways

- Self-correction needs large models and generally improves with size and RLHF
- The reason, per the authors: only then can a model both follow instructions and understand normative concepts of harm
- Large models are steerable towards different notions of fairness; which one is right depends on context and law
- Over-correction happens: more RLHF can push admissions in favor of Black students
- The same technique can be inverted to produce unethical outputs

## What I still do not understand?

- How sensitive are the results to wording? The authors did not test prompt variations
- Does the benchmark improvement reduce real-world harm?
- Is the model correcting its bias, or only moving to safe answers ("Unknown", neutral pronouns) when cued?
- Only two races and American English are tested; does it generalize?
- In Figure 4 (left), male and female pronouns still hold much of the probability for many occupations, so "mostly neutral" looks stronger than the plot (my reading)

## Ideas to pursue

- Paraphrase the instructions many times and report the spread of each metric
- Test other protected attributes and subtler discrimination, such as weighting LSAT vs. GPA differently by group
- Distil the instructed behavior into the model by finetuning and check it holds without the prompt

## Similar papers

- [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073)
- [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)
- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861)
- [Discovering Language Model Behaviors with Model-Written Evaluations](https://arxiv.org/abs/2212.09251)
- [Predictability and Surprise in Large Generative Models](https://arxiv.org/abs/2202.07785)
