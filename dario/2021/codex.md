# [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)

## Meta

* Journal   - arXiv
* Year      - 2021
* Author    - OpenAI (Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, ..., Dario Amodei, Sam McCandlish, Ilya Sutskever, Wojciech Zaremba)
* Code      - [github.com/openai/human-eval](https://github.com/openai/human-eval) (dataset and evaluation harness)
* Slides    - 
* One liner - Introduces Codex (GPT fine-tuned on GitHub code) and HumanEval with pass@k, which scores generated code by running unit tests.
* Model     - Codex (12M to 12B parameters), Codex-S (supervised fine-tuned), Codex-D (docstring generator)
* Datasets  - 159 GB of filtered Python from GitHub (training); HumanEval and APPS (evaluation)
* Baselines - GPT-3 / GPT, GPT-Neo, GPT-J 6B, TabNine

## What problem does it solve?

- GPT-3 could write simple programs from docstrings, but only rudimentarily
- Code generation was mostly scored by match metrics such as BLEU, which do not capture functional correctness
- Existing problems often have solutions on GitHub, so evaluation needs new hand-written tasks
- The safety and economic impact of code generation models needed study

## How does it solve it?

### Flow diagram

```mermaid
flowchart TD
    A["Public GitHub repositories"] --> B["Filtered Python files"]
    B --> C["Fine-tune GPT on code: Codex"]
    D["Contest problems and traced CI functions"] --> E["Keep only problems Codex can sometimes solve"]
    C --> E
    E --> F["Fine-tune again: Codex-S (solutions), Codex-D (docstrings)"]
    C --> G["Prompt with signature and docstring"]
    F --> G
    G --> H["Sample many completions"]
    H --> I["Run unit tests in a sandbox: pass@k"]
    H --> J["No tests available: keep the highest mean log-probability"]
```

### Training flow

1. Collect Python files under 1 MB from 54 million public GitHub repos (May 2020); filter to 159 GB
2. Add tokens for whitespace runs to the GPT-3 tokenizer (about 30% fewer tokens)
3. Fine-tune GPT models on 100B tokens of code to get **Codex**
4. Collect about 10,000 problems from programming contest sites and about 40,000 from tracing functions in CI projects
5. Drop problems where none of 100 Codex-12B samples pass, and flaky ones
6. Fine-tune on these to get **Codex-S** (loss only on the solution); swap the order (code then docstring) to get **Codex-D**

### Inference

1. Prompt = header + function signature + docstring
2. Nucleus sampling (`top_p = 0.95`), stop at `\nclass`, `\ndef`, `\n#`, `\nif`, `\nprint`
3. Low temperature for one sample, higher for many (optima on the 679M model: `T = 0.2` for pass@1, `T = 0.8` for pass@100)
4. With no unit tests available, return the sample with the highest **mean** token log-probability

### Algorithm

```python
def pass_at_k(num_samples, num_correct, k):
    """Chance that at least one of k samples passes, estimated from a larger batch of samples."""
    num_wrong = num_samples - num_correct
    if num_wrong < k:  # too few failures to fill k slots, so a correct one is always drawn
        return 1.0
    # probability that all k are wrong when drawn without replacement (this keeps it unbiased)
    chance_all_wrong = 1.0
    for drawn in range(k):
        chance_all_wrong *= (num_wrong - drawn) / (num_samples - drawn)
    return 1.0 - chance_all_wrong
```

### Equations

- `pass@k = E_problems[1 - C(n - c, k) / C(n, k)]`, with `n = 200` samples, `c` of them correct, and `k <= 100`
- Unbiased, unlike the tempting `1 - (1 - pass@1)^k`, which underestimates
- Codex test loss follows `(N / 5.92e7)^-0.13` in non-embedding parameters `N`

### Model

- GPT models up to 12B parameters; starting from pretrained GPT did not improve the final result but converged faster
- Codex-S uses a 10x smaller learning rate, trained until validation loss plateaus (under 10B tokens)
- Generated programs run in a gVisor sandbox with eBPF firewall rules

## How is this paper novel?

- HumanEval: 164 hand-written problems with an average of 7.7 unit tests each
- Makes functional correctness (pass@k) the headline metric, with an unbiased estimator
- Shows repeated sampling is a very strong way to buy capability, since one correct sample among many is enough
- Demonstrates **misalignment**: given subtly buggy context, the model writes worse code than it can, because it imitates what it is shown

## List of experiments

| Experiment | Question | Metric | Compared with |
|---|---|---|---|
| HumanEval | Does fine-tuning on code produce working functions? | pass@1, pass@10, pass@100 | GPT, GPT-Neo, GPT-J, TabNine |
| Supervised fine-tuning | Does training on docstring-to-function problems help? | pass@k | Codex without it |
| Single answer from many | Which heuristic picks a good sample without tests? | pass rate of the chosen sample | random, mean and sum log-prob, back-translation, test oracle |
| APPS | How far does it get on harder, full-program problems? | raw and filtered pass@k up to 1000 samples, with timeouts | GPT-Neo fine-tuned on APPS |
| Docstring generation | Can the reverse direction (code to docstring) work? | hand-graded pass@1 and pass@10 | Codex-S on code generation |
| Memorization (study cited by the paper) | Does it copy training code? | rate of matches (found to be rare) | - |

### Why the results come out this way

```mermaid
flowchart LR
    A["Fine-tuning on a very large code corpus"] --> B["Model matches the distribution of real code"]
    B --> C["Much better than general models of the same size"]
    D["Fine-tuning on docstring-to-function problems"] --> E["Less mismatch with miscellaneous GitHub files"]
    E --> F["Codex-S beats Codex"]
    G["More samples at higher temperature"] --> H["More diverse candidates, one success is enough"]
    H --> I["pass@k rises"]
    J["Prompt contains subtly buggy code"] --> K["Model imitates its training distribution"]
    K --> L["Writes worse code than it is capable of"]
```

- **Code fine-tuning beats general-text models** `(ablation)`. The authors expected a model specialized on public code to do well; the likely cause is that general web text holds little code `(my reading)`.
- **Starting from pretrained GPT ends no better than not.** Possibly because the code dataset is so large `(authors' explanation)`; it does converge faster `(ablation)`.
- **Codex-S beats Codex.** GitHub holds classes, configs, scripts and data files unrelated to writing a function from a docstring, and that mismatch hurts `(authors' explanation, stated as a hypothesis)`.
- **Higher temperature is better for large `k`.** It gives more diverse samples, and the metric only asks that one be right `(authors' explanation)`. Codex-S wants it higher still, possibly to offset its narrower distribution `(authors' explanation)`.
- **Mean log-probability picks better than random; sum log-probability can be worse.** The paper gives no reason. Summing probably favours short answers whatever their quality `(my reading)`.
- **Back-translation ranking is weaker than mean log-probability.** The authors only note that it seems to overfit quickly.
- **BLEU does not separate right from wrong solutions.** Different code can compute the same thing, and similar code can be broken `(my reading)`.
- **Pass rate falls exponentially as docstrings chain more operations.** The paper gives no cause; it observes mistakes in binding operations to variables.
- **Buggy context leads to buggy code, more so for larger models.** This is imitation of the training data rather than confusion by odd input, since GitHub has plenty of poor code `(authors' explanation)`. Asking for correct code helps only a little `(ablation)`.
- **APPS is hard.** Solutions to the harder problems are often too slow for the time limit `(authors' explanation)`.
- **Codex-D scores below Codex-S.** The authors have no strong hypothesis; docstrings in the data may be lower quality `(authors' explanation)`.
- In the paper: [Figure 5](https://arxiv.org/abs/2107.03374) shows temperature against number of samples, Figure 7 the ranking heuristics, Figure 11 the chained-operations decline and Figure 12 the buggy-context effect

### Ablation Studies

- **Temperature:** swept for each `k`, for Codex and Codex-S
- **Supervised fine-tuning:** with and without, across model sizes
- **Sample ranking:** different ways of choosing one sample from many
- **Chained operations:** synthetic docstrings built from 13 building blocks, increasing the chain length
- **Prompt quality:** clean versus buggy examples in context, with and without an instruction to write correct code
- **BLEU:** score distributions of passing and failing solutions

### Efficiency analysis

- Model size needed to match GPT-Neo and GPT-J: far smaller Codex models do, so the training data matters more than size here
- Inference compute against success: more samples keep helping, including up to the largest sample counts on APPS
- Training compute: GPT-3-12B pretraining used hundreds of petaflop/s-days, and Codex fine-tuning a similar amount

## Preliminaries

### Unit-test based evaluation

- A sample is correct if it passes all tests, regardless of how it differs from the reference

### Intent misalignment

- The model is capable of what the user wants, can tell the user wants it, but does something else because it imitates the training distribution

## GPU hours

- Not reported in GPU hours; fine-tuning Codex-12B consumed hundreds of petaflop/s-days

## Key takeaways

- Domain-specific fine-tuning on a large corpus buys far more than scale on general text, because the model learns the distribution it is tested on
- Generate-many-then-filter is powerful when a verifier (tests) exists
- Weak at long compositional specs, variable binding, and can emit undefined or insecure code
- Authors judge that these models do not yet materially lower the barrier to malware development

## What I still do not understand?

- The headline many-sample solve rate in the abstract does not match the corresponding Table 1 entry; presumably different model or temperature settings
- How complete are the HumanEval tests; how many "passes" are actually wrong?
- Filtering training problems with Codex-12B itself may bias Codex-S toward what Codex could already solve

## Ideas to pursue

- Have the model write its own tests and rank samples by them instead of log-prob
- Iterative repair using execution feedback rather than independent samples
- Measure whether instruction-tuning or RL removes the "buggy context, buggy code" behavior

## Similar papers

- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861)
