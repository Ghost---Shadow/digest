# [US20260147804A1: System(s), Method(s) and Apparatus for Jointly Performing Retrieval Augmented Generation (RAG) and AI Model Fine-Tuning](https://patents.google.com/patent/US20260147804A1/en)

## Meta

* Patent    - US20260147804A1 (Published Application)
* Year      - 2026 (Published May 28, 2026; Filed Dec 3, 2025)
* Assignee  - Intel Corporation
* Inventors - Xia Zhu, Jianfang Zhu, Sudhir Tonse Udupa
* One liner - Closes a bidirectional loop between RAG and fine-tuning: verified runtime RAG outputs fine-tune the LLM/embedder/reranker, then internalized documents are pruned from the vector database.
* Model     - LLM + embedding model + re-ranker model (with LoRA and low-bit quantization such as `INT4`)
* Datasets  - Runtime RAG document corpus, question-answer (`QA`) pairs, and question-context (`QC`) pairs
* Baselines - Static RAG pipelines with unbounded vector-database growth

## What problem does it solve?

- Pure RAG pipelines keep every ingested document in a growing vector database forever, increasing storage cost and retrieval latency
- Conversely, static fine-tuned models go stale as new documents arrive
- Normally, RAG and fine-tuning are run as separate one-off workflows rather than a continuous self-updating loop that converts external context into parametric weights

## How does it solve it?

### Claimed bidirectional loop

1. **Runtime RAG + data capture:** During normal RAG operation (and document ingestion), automatically collect:
   - Question-answer (`QA`) pairs
   - Question-context (`QC`) pairs
2. **Quality assurance:** Filter and verify accumulated `QA` and `QC` pairs before training
3. **Threshold-triggered fine-tuning:** Once verified pairs cross configured thresholds:
   - Fine-tune the **LLM** on verified `QA` pairs (using LoRA, supporting low-bit quantized setups such as `INT4`)
   - Fine-tune the **embedding model and re-ranker** on verified `QC` pairs
4. **Hot-swap replacement:** When fine-tuned components exceed performance thresholds, swap them in to replace older models in the active RAG pipeline
5. **Vector DB pruning:** Once knowledge from a document is successfully internalized and verified in the fine-tuned model weights, **prune/remove that document from the vector database** to shrink storage and cut retrieval latency

### Algorithm (conceptual RAG-to-weights loop)

```python
vector_db = init_vector_db(docs)
llm, embedder, reranker = init_rag_models()

for query in runtime_stream:
    ctx = retrieve_and_rerank(query, vector_db, embedder, reranker)
    ans = llm.generate(query, ctx)

    if passes_qa_verification(query, ctx, ans):
        qa_buffer.append((query, ans))
        qc_buffer.append((query, ctx))

    if len(qa_buffer) >= FINETUNE_THRESHOLD:
        new_llm = lora_finetune(llm, qa_buffer)          # INT4-compatible LoRA
        new_emb, new_rr = finetune_retrieval(embedder, reranker, qc_buffer)
        if exceeds_eval_threshold(new_llm, new_emb, new_rr):
            llm, embedder, reranker = new_llm, new_emb, new_rr
            vector_db.prune_internalized_docs(qa_buffer)
```

### Model

- Generation LLM + dense embedder + cross/bi-encoder re-ranker, updated with LoRA (including low-bit `INT4` operation)

## How is this patent novel?

- Links **RAG** and **continual weight fine-tuning** into a single closed self-improving loop rather than treating retrieval and training as separate stages
- Introduces **post-internalization vector DB pruning**: external memory acts as a temporary staging buffer that gets compacted once distilled into parametric weights
- Jointly updates both generation (`QA`) and retrieval/reranking (`QC`) components

## List of experiments / claimed validation

- Disclosed as system/method/apparatus embodiments covering joint RAG + LoRA/INT4 fine-tuning + vector-store pruning (no public benchmark leaderboard reported in patent abstract summary)

### Ablation Studies

- Not reported in public bibliographic summary

### Efficiency analysis

- Aims to cut long-term vector-database storage footprint and retrieval latency by pruning already-internalized documents, while keeping fine-tuning cheap via LoRA and `INT4` quantization

## Preliminaries

### Non-parametric to parametric knowledge transfer

- In-context retrieval (RAG) is fast to update but costly at inference/storage scale; distilling verified RAG traces into weights turns non-parametric memory into parametric skill (conceptually parallel to `MASS` distilling multi-agent traces into base weights)

## GPU hours

- Not mentioned in patent bibliographic summary.

## Key takeaways

- Intel's May 2026 patent application (`US20260147804A1`) patents a practical **"sleep/consolidation" cycle for RAG agents**: run RAG -> verify `QA`/`QC` traces -> LoRA fine-tune LLM + retriever -> prune consolidated docs
- Pruning internalized documents prevents unbounded external-memory bloat, mirroring the memory-compression problem tackled in agent RSI (`GUARD`, `AIDE^2`)

## What I still do not understand?

## Ideas to pursue

- Check catastrophic forgetting when pruning documents from `vector_db` before re-verifying older tasks (`GUARD` Soft-HURT or `TRUST` statistical noninferiority gate would fit directly as the swap/prune condition)
- Apply the same "external log -> LoRA distillation -> prune log" cycle to in-context memory files (like *Appeasing the Machine Spirit* or `SIM`)

## Similar papers & patents

- [Recursive Self-Improvement through Multi-Agent Self-Supervision](https://arxiv.org/abs/2610.12176)
- [GUARD: Stabilizing Recursive Self-Improvement with Regret Guidance](https://arxiv.org/abs/2611.23476)
- [Self-Improvement Memory Enables Continual Recursive Self-Improvement](https://arxiv.org/abs/2611.18856)
- [US20260017525A1: Validating Autonomous Artificial Intelligence Agents Using Generative AI](https://patents.google.com/patent/US20260017525A1/en)
