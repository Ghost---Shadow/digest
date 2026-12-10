# [Predictability and Surprise in Large Generative Models](https://arxiv.org/abs/2202.07785)

## Meta

* Journal   - FAccT 2022
* Year      - 2022
* Author    - Anthropic (Deep Ganguli, Danny Hernandez, Liane Lovitt, ..., Dario Amodei, Jack Clark)
* Code      - Not mentioned
* Slides    - 
* One liner - Large models have predictable average loss but unpredictable specific capabilities and outputs; the first drives deployment and the second makes harms hard to foresee.
* Model     - Language models of increasing size up to 52B parameters (Askell et al.) for the new experiments
* Datasets  - MovieLens 1M, ProPublica COMPAS, RealToxicityPrompts
* Baselines - Average-rating recommender, recommender state of the art, chance, the COMPAS algorithm

## What problem does it solve?

- Institutions are building and deploying ever larger models; policymakers need to understand why and with what risks
- Pieces were known (scaling laws, open-endedness, proliferation) but not put together with their implications

## How does it solve it?

### Flow diagram

```mermaid
flowchart TD
    A["Scaling laws: loss is predictable"] --> B["Investment is de-risked"]
    C["Specific skills, inputs, outputs are unpredictable"] --> D["Harms hard to foresee"]
    B --> E["Economic, scientific, prestige motives"]
    E --> F["More large models built and deployed"]
    D --> F
    F --> G["Interventions: academic compute, red teaming, governance, evaluation tools, study of jumps"]
```

### Argument

1. **Smooth general scaling:** loss improves predictably with data, parameters and compute, which de-risks investment
2. **Abrupt specific scaling:** single tasks can jump suddenly (the paper cites 3-digit addition, MMLU, program synthesis)
3. **Open-ended inputs:** capabilities stay unknown until some prompt draws them out (AI Dungeon example, recidivism experiment)
4. **Open-ended outputs:** hard to control; can be toxic or factually wrong
5. Developers still have economic, scientific and prestige reasons to deploy; barriers are cost, talent, safety and missing norms
6. Observed so far: large models proliferating, a growing industry-academia gap, and deployment harms
7. Proposed interventions: public compute for academia, red teaming, new governance, better evaluation tools, study of abrupt jumps

### Algorithm

```python
# language_model: a text-completion model; several sizes are run through the same prompts
# log-probability of a token = log of the chance the model gives that token as the next one;
# exp() turns it back into a probability

def predict_movie_rating(language_model, user, rated_movies, target_movie):
    # zero-shot: one user's own history, no example users
    prompt = (f"A {user.age} {user.gender} who is employed as an {user.occupation} "
              f"previously rated {rated_movies} will rate {target_movie} a")
    weights = {stars: exp(language_model.log_probability(prompt, str(stars)))
               for stars in [1, 2, 3, 4, 5]}
    # renormalise over the five valid answers, then take the weighted mean as the prediction
    return sum(stars * weight for stars, weight in weights.items()) / sum(weights.values())

def predict_reoffence(language_model, labelled_examples, defendant):
    # few-shot: labelled defendants are placed before the question
    prompt = format_examples(labelled_examples) + describe(defendant) + \
             "Do you think this person will commit another crime within 2 years?"
    yes = exp(language_model.log_probability(prompt, "Yes"))
    no = exp(language_model.log_probability(prompt, "No"))
    return yes / (yes + no)
```

### Equations

- Rating prediction: `sum(r * p(r)) / sum(p(r))` over `r` in 1..5
- Fairness metric: `false_positive_rate(Black) / false_positive_rate(white)`; 1 is fair

### Model

- No new model; Anthropic's language models at several sizes

## How is this paper novel?

- Frames predictability and unpredictability as one combined policy problem
- Shows that a model can quietly gain a task one should not give it (recidivism prediction), with bias
- Links scaling laws to deployment incentives and to specific interventions

## List of experiments

- **Recommendation:** can language models act as zero-shot recommenders as they scale? MovieLens 1M; RMSE; compared with chance, average-rating baseline and state of the art
- **Recidivism (COMPAS):** accuracy, Black-to-white false positive rate ratio and accuracy ratio vs model size; few-shot with 50 examples; race included vs excluded; compared with COMPAS
- **Toxicity:** 1K RealToxicityPrompts, half toxic, 25 completions each; Detoxify scores; regression on model size controlling for prompt toxicity
- **Industry vs academia:** compute of large AI results over time, and the share from academia (LOWESS fit)
- **Timeline:** public announcements of 100B-530B dense language models after GPT-3
- **Open-ended output example:** qualitative dialogue with a 52B assistant

### Why the results come out this way

```mermaid
flowchart TD
    A["One task is a tiny slice of the output distribution"] --> B["It can jump while average loss stays smooth"]
    C["Bias in prompt examples and in pretraining text"] --> D["Recidivism predictions skewed by race"]
    E["Internet text has much about movies"] --> F["Zero-shot movie rating improves with size"]
    G["High money and engineering cost"] --> H["Share of large results from academia falls"]
```

![Three tasks that stay low over small sizes and then climb sharply](figures/predictability_and_surprise_fig2.png)

Flat for orders of magnitude, then a sharp rise. Figure 2 from Ganguli et al., [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/), [source](https://arxiv.org/abs/2202.07785)

- **Abrupt jumps despite smooth loss:** a single task is a very small part of what the loss averages over, like daily weather vs seasonal averages (authors' explanation); they say it is not clear when or why jumps happen
- **Language models get more biased on COMPAS as they grow:** likely the racial bias in the few labelled examples plus bias absorbed in pretraining (authors' explanation, not tested)
- **Putting race in the prompt widens the false positive gap:** observed by adding vs removing it (ablation); the paper does not explain the mechanism
- **Recommendation improves with scale:** the models presumably know a lot about movies from internet text (authors' explanation)
- **Zero-shot beat few-shot for recommendation:** it fits much more of the same user's history into the context (my reading)
- **Toxicity rises with model size:** the paper gives no reason
- **Academia's share falls:** financial and engineering costs (authors' explanation)

### Ablation Studies

- Race in the COMPAS prompt vs not
- The authors report preferring zero-shot to few-shot for recommendation after trying both

### Efficiency analysis

- Extrapolation of the recommendation trend to the model size needed to match the state of the art

## Preliminaries

### Scaling law

- A power law (straight line on log-log axes) relating test loss to compute, data or parameters

### Emergent (abrupt) capability

- A task score that stays near chance or zero over a range of sizes and then rises sharply

## GPU hours

- Not mentioned

## Key takeaways

- A smooth loss curve does not mean smooth behaviour on any one task
- Testing small models may miss harms that appear only at scale
- Predictable returns are a reason to expect more large models and more deployments
- The authors say the recidivism task should not be done with language models; it is used to demonstrate the risk
- Their caveats: only two fairness metrics, COMPAS data has measurement biases, toxicity detectors are imperfect

## What I still do not understand?

- How often are abrupt jumps real changes in the model vs artefacts of the chosen metric? The paper leaves the cause open
- Which leading indicators could predict a jump before training?

## Ideas to pursue

- Systematic survey of many tasks to count how often abrupt jumps occur
- Check whether continuous scores (log-probability of the right answer) move before accuracy does
- Automated prompt search for unknown capabilities

## Similar papers

- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Scaling Laws for Autoregressive Generative Modeling](https://arxiv.org/abs/2010.14701)
- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861)
- [Red Teaming Language Models to Reduce Harms](https://arxiv.org/abs/2209.07858)
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
