# [Self-Improvement Memory Enables Continual Recursive Self-Improvement](https://arxiv.org/abs/2611.18856)

## Meta

* Journal   - arXiv
* Year      - 2026
* Author    - Google Cloud AI, Google DeepMind, Penn State (Xin Yu, Fei Xia, Jiaqi Pan, Youbao Tang, Chengzhi Liu, Adams Yu, Sicong Jiang, Yanfei Chen, Lingzhou Xue, Ting Yu)
* Code      - Not separately linked in initial summary
* Slides    - 
* One liner - Solves Continual RSI regressions across model or benchmark upgrades by giving the harness optimizer a structured Self-Improvement Memory (`SIM`) of past edit rationales, root causes, and outcomes.
* Model     - Frozen policy LLMs wrapped in editable agent harnesses (evaluated across pairwise cross-model transitions)
* Datasets  - Four domains: coding / software engineering (e.g., Terminal-Bench 2.1 -> Terminal-Bench 4), text classification, agentic workspace tasks, and engineering design (waveguide routing)
* Baselines - Harness-only continuation (final evolved code only), Root-cause-only continuation, Cold start (optimization from scratch)

## What problem does it solve?

- Traditional RSI / harness optimization assumes a **fixed policy model and fixed benchmark**
- In real deployments, both the underlying LLM (e.g., upgrading model generations) and the evaluation suite evolve—**Continual Recursive Self-Improvement (CRSI)**
- Passing only the final evolved harness code to a new phase causes regressions: the optimizer sees *what* rules/code exist, not *why* they were introduced, what alternatives already failed, or which root causes drove them

## How does it solve it?

### Continual RSI flow with SIM

1. During Phase 1 optimization (on an initial model or benchmark), record every attempted harness edit inside a structured ledger called **Self-Improvement Memory (SIM)**:
   - Group edits by recurring **harness problems (root causes)**
   - Store the **rationale** behind each edit
   - Store **predicted vs. observed outcomes** (both successes and failed attempts) and **evaluation context**
2. When transitioning to Phase 2 (a new benchmark version, a new dataset, or a newer policy model), pass **both** the current harness and the **SIM ledger** to the proposer and selector agents
3. The proposer avoids repeating dead-end edits and adapts existing constraints cleanly to the new model/task regime

### Algorithm (CRSI continuation)

```python
harness, sim_ledger = run_rsi_phase_1(model_v1, bench_v1)
# sim_ledger entries: {root_cause, edit_diff, rationale, predicted_outcome, observed_outcome, eval_context}

# Phase 2: new model or new benchmark
harness_v2, sim_ledger = continue_rsi_phase_2(
    model=model_v2,
    benchmark=bench_v2,
    init_harness=harness,
    memory=sim_ledger,      # fed directly to proposer & selector
)
```

### Model

- Evaluated across cross-model and cross-benchmark transitions with frozen policy LLMs and outer-loop proposer/selector agents

## How is this paper novel?

- Explicitly defines and benchmarks **Continual Recursive Self-Improvement (CRSI)** across changing models and benchmarks rather than a static single-shot loop
- Shows that *optimization history* (rationales, failures, predictions, root causes) is as valuable an artifact as the *final evolved code*
- Isolates the effect of structured memory (`SIM`) against inheriting code alone or root causes alone

## List of experiments

- Evaluated across **4 domains**: coding (e.g., `Terminal-Bench 2.1 -> Terminal-Bench 4`), text classification, agentic workspace tasks, and waveguide-routing engineering design
- **Coding (10 paired continuation runs):** SIM improved final target scores by an average of **`+2.36` points** over harness-only continuation (`p = 0.003`), winning **9 out of 10 pairs**
- **Cross-dataset & pairwise cross-model settings:** SIM consistently outperformed cold starts, harness-only continuation, and root-cause-only continuation, with margins ranging from **`0.20` to `>4.35` points** depending on domain

### Ablation Studies

- **Harness-only continuation:** Inherits final evolved code with no commit/rationale metadata; loses significantly to SIM
- **Root-cause-only continuation:** Keeps problem diagnoses without the track record of failed/succeeded attempts and predictions; underperforms full SIM
- **Cold start:** Starts fresh on the new model/benchmark; slower and lower final scores than SIM continuation

### Efficiency analysis

- Reduces wasted outer-loop search iterations on new benchmarks/models by preventing the proposer from re-trying previously disproven fixes

## Preliminaries

### Harness-only vs. history-aware continuation

- Software engineers rely on git commit messages, ADRs, and postmortems—not just `HEAD` source code—to avoid breaking invariants during refactors; `SIM` gives RSI optimizers the same institutional memory

## GPU hours

- Not mentioned (API / closed-loop agent harness optimization across 4 domains).

## Key takeaways

- Passing only the evolved harness across model or benchmark upgrades leaves the optimizer blind to *why* constraints exist
- Recording root causes, edit rationales, and predicted-vs-observed outcomes in **Self-Improvement Memory (`SIM`)** gives statistically significant continual gains (`+2.36` points on coding, winning 9/10 paired runs)
- Knowing what *failed* in past iterations matters as much as keeping what succeeded

## What I still do not understand?

## Ideas to pursue

- Store `SIM` entries inside git-structured commit trails for coding agents like `AIDE^2` and `DGM` so long-running outer loops preserve provenance
- Combine `SIM` (cross-generation memory) with `GUARD`'s Soft-HURT gate (per-step regression prevention)

## Similar papers

- [GUARD: Stabilizing Recursive Self-Improvement with Regret Guidance](https://arxiv.org/abs/2611.23476)
- [Trustworthy Recursive Self-Improvement with Statistical Guarantees](https://arxiv.org/abs/2611.10787)
- [Recursive self-improvement of AI research agents](https://arxiv.org/abs/2609.26457)
- [RSI-Env: An Open-Ended Environment for Recursive Self-Improvement of Agents](https://arxiv.org/abs/2611.01736)
