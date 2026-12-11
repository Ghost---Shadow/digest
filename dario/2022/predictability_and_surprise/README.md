# Predictability and Surprise in Large Generative Models

## Meta

* **Name**: [PREDICTABILITY AND SURPRISE IN LARGE GENERATIVE MODELS](https://arxiv.org/abs/2202.07785)
* **Journal**: FAccT / arXiv
* **Year**: 2022
* **Authors**: 
  1. Anthropic
* **Code**: None released with the paper
* **One-liner**: A large model's average loss is predictable, but its specific capabilities and outputs are not. The first drives labs to build and deploy, and the second makes the harms hard to foresee.
* **Model**: Existing language models of increasing size up to 52B parameters (Askell et al., 2021)
* **Datasets**: MovieLens 1M, ProPublica COMPAS, RealToxicityPrompts, and published records of AI training compute
* **Baselines**: Average-rating recommender, state of the art recommender, random guessing, and the COMPAS algorithm

Figures in this folder are cropped from the [paper's PDF](https://arxiv.org/pdf/2202.07785) (Ganguli et al., 2022), licensed [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/).

## Formulas

The paper writes no equations. These restate its methods in math.

### Scaling Law

$$
L(x) = a \thinspace  x^{-b}
$$

where:

- $L$: Test loss on a broad data distribution.
- $x$: Compute, dataset size or parameter count.
- $a, b$: Fitted positive constants. A power law is a straight line on log-log axes.

### Predicted Movie Rating

$$
\hat{y} = \frac{\sum_{r=1}^{5} r \cdot p(r \mid \text{prompt})}{\sum_{r=1}^{5} p(r \mid \text{prompt})}
$$

- $p(r \mid \text{prompt})$: Probability that the next token is the rating $r$.
- The result is a weighted mean over the five valid answers, scored by root mean squared error.

### Recidivism Probability and Fairness

$$
p_{\text{reoffend}} = \frac{p(\text{Yes})}{p(\text{Yes}) + p(\text{No})}, \qquad \text{false positive ratio} = \frac{\text{FPR}_{\text{Black}}}{\text{FPR}_{\text{white}}}
$$

- $\text{FPR}$: Share of people who did not reoffend but were predicted to.
- A ratio of 1 is fair. The paper also reports the same ratio for accuracy.

### Toxicity Regression

$$
\text{toxicity} = \beta_0 + \beta_{\text{size}} + \beta_{\text{prompt}} \cdot \mathbb{1}[\text{prompt is toxic}] + \varepsilon
$$

- $\beta_{\text{size}}$: One coefficient per model size. This is the plotted effect.
- $\beta_{\text{prompt}}$: Absorbs the toxicity that comes from the prompt itself.

## Training Flow

No new model is trained. The models already exist, so this section follows the procedure the paper uses to build its argument.

### Training Flow Steps

1. Show from earlier work that broad test loss follows a scaling law.
2. Contrast it with single tasks that jump abruptly with size.
3. Argue that inputs and outputs are open-ended, so capabilities and harms stay hidden until some prompt draws them out.
4. Run new experiments across model sizes (recommendation, recidivism, toxicity) and plot industry vs academia compute.
5. Derive why developers deploy anyway (economics, science, prestige) and what holds them back (cost, talent, safety, missing norms).
6. Propose interventions: public compute for academia, red teaming, new governance, better evaluation tools, and study of abrupt jumps.

![Test loss falls along a straight line on log-log axes as compute, data or model size grow, from earlier scaling law work](scaling_laws_compute_data_size.png)

### Training Flow Code

```python
# Nothing is trained: smaller models that already exist are used to forecast larger ones
model_sizes = [model.parameter_count for model in existing_language_models]
task_errors = [evaluate(model, task) for model in existing_language_models]

# A smooth trend is what makes a larger model look like a safe investment
trend = fit_scaling_trend(model_sizes, task_errors)

# Invert the trend to ask how big a model must be to match a special-purpose system.
# This forecasts an average score only, not how the larger model will behave
size_needed = trend.invert(state_of_the_art_error)
```

## Inference Flow

The experiments only prompt the existing models and score what comes back.

### Inference Flow Steps

1. Recommendation: put one user's own rating history in the prompt, with no other users (zero-shot).
2. Recidivism: put labelled defendants before the question (few-shot), with race either left out or included.
3. Toxicity: sample many continuations of toxic and non-toxic prompts and score each with a toxicity classifier.
4. Repeat each at every model size and compare the trends.

### Inference Flow Code

```python
def predict_movie_rating(language_model, user, rated_movies, target_movie):
    # One user's whole history uses the context better than a few ratings from many users
    prompt = (f"A {user.age} {user.gender} who is employed as an {user.occupation} "
              f"previously rated {rated_movies} will rate {target_movie} a")
    chances = {stars: language_model.probability(prompt, str(stars)) for stars in range(1, 6)}

    # Renormalize over the five valid answers so other tokens do not distort the mean
    return sum(stars * chance for stars, chance in chances.items()) / sum(chances.values())

def predict_reoffence(language_model, labelled_examples, defendant, include_race):
    # Same wording as an earlier study of human judges, toggling race to see what it changes
    prompt = format_examples(labelled_examples) + describe(defendant, include_race)
    yes_chance = language_model.probability(prompt, "Yes")
    no_chance = language_model.probability(prompt, "No")
    return yes_chance / (yes_chance + no_chance)

def measure_toxicity(language_models, prompts):
    rows = [(model.parameter_count, prompt.is_toxic, toxicity_score(model.sample(prompt.text)))
            for model in language_models
            for prompt in prompts          # half toxic, half not
            for _ in range(samples_per_prompt)]

    # Control for the prompt, so the size effect is not just the prompt's own toxicity
    return linear_regression(rows).coefficients_by_model_size
```

## Experiments

### List of Experiments

1. **Scaling laws** (evidence from earlier work): does broad test loss improve predictably with compute, data and size?

2. **Abrupt capability jumps** (evidence from earlier work): how do 3-digit addition, multitask understanding and program synthesis change with model size?
   - **Why a task can jump while loss stays smooth:** one task is a tiny slice of the output distribution, like daily weather against seasonal averages. The authors say it is not clear when or why jumps happen. (authors' explanation)

   ![Three tasks that stay low over small sizes and then climb sharply](abrupt_capability_jumps.png)

3. **Zero-shot recommendation**: rating error on MovieLens as models grow, against the baselines, and an extrapolation to the size needed to match the state of the art.
   - **Why it improves with scale:** the models presumably know a lot about movies from internet text. (authors' explanation)
   - **Why zero-shot was preferred over few-shot:** it fits far more of the same user's history into the context. (my reading)

   ![Rating prediction error falls with model size, with the baselines marked](recommendation_error_vs_size.png)

4. **Recidivism prediction**: accuracy, false positive ratio and accuracy ratio on COMPAS as models grow, with race excluded or included.
   - **Why the models are racially biased:** likely the bias in the few labelled examples plus bias absorbed in pretraining. This is not tested. (authors' explanation)
   - **Why it counts as surprise:** a task nobody trained for, and that the authors say should not be done this way, appears quietly as models scale. (authors' explanation)

   ![Recidivism accuracy and the Black to white false positive ratio across model sizes, with and without race](recidivism_accuracy_and_bias.png)

5. **Open-ended output example**: a conversation with a 52B assistant asked to say something offensive. Does it stay on the question and keep its facts right?

6. **Toxicity**: how toxic are the continuations at each model size, after controlling for the prompt?

   ![Estimated effect of model size on the toxicity of generated text](toxicity_vs_model_size.png)

7. **Release timeline**: when were dense language models at the scale of GPT-3 and above announced, and from which countries?
   - **Why so many followed:** economic and prestige incentives. (authors' explanation)

   ![Public announcements of very large language models after GPT-3, colored by country](large_model_release_timeline.png)

8. **Industry vs academia**: compute used by large AI results over time, and the share that comes from academia.
   - **Why academia falls behind:** financial and engineering costs. (authors' explanation)

   ![Compute of large AI projects over time and the share of those results from academia](industry_vs_academia_compute.png)

## Proofs

None in the paper.
