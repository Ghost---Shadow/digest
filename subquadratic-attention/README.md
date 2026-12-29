# Sub-quadratic attention

Ten recent papers. In each diagram, rows are queries and columns are keys.

| Paper | Year | Thrown away | Still quadratic |
|---|---|---|---|
| [Gated Delta Networks](gated-delta-networks/README.md) | 2025 | Nothing: old keys go into a fixed state (window layers in hybrids drop them) | Nothing |
| [Log-Linear Attention](log-linear-attention/README.md) | 2026 | Nothing: old keys go into a logarithmic number of states | Nothing |
| [Lightning Attention (MiniMax-01)](lightning-attention/README.md) | 2025 | Nothing: old keys go into a fixed state | 1 in 8 layers is softmax |
| [Kimi Linear](kimi-linear/README.md) | 2025 | Nothing: old keys go into a fixed state | 1 in 4 layers is full attention |
| [Native Sparse Attention](native-sparse-attention/README.md) | 2025 | Nothing: unpicked keys are seen as block summaries | Block summaries and selection |
| [MoBA](moba/README.md) | 2025 | Unpicked blocks | Block gate, and any full layers |
| [InfLLM-V2](infllm-v2/README.md) | 2025 | Unpicked blocks | Block selection |
| [DeepSeek Sparse Attention](deepseek-sparse-attention/README.md) | 2025 | Unpicked tokens | Indexer |
| [MiniMax Sparse Attention](minimax-sparse-attention/README.md) | 2026 | Unpicked blocks | Indexer |
| [DeepSeek-V4 hybrid attention](deepseek-v4-hybrid-attention/README.md) | 2026 | Unpicked compressed entries | Indexer and heavily compressed layers |

The diagrams come from [draw_attention_matrices.py](draw_attention_matrices.py).
