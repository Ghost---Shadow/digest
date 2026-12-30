# Mixture of Experts: how the router is trained

Picking the top k experts is not differentiable. The common answer is not to sample at all: pick deterministically, multiply each picked expert's output by its router score, and let the task loss train the router through that score. The work then goes into keeping experts evenly loaded.

| What trains the router | Papers |
|---|---|
| Score of the picked experts, plus a load balancing loss | [Sparsely-gated MoE](sparsely-gated-moe/README.md), [Switch Transformer](switch-transformer/README.md), [OpenMoE](openmoe/README.md), [DeepSeekMoE](deepseek-moe/README.md), [OLMoE](olmoe/README.md), [Global-batch balancing](global-batch-balancing/README.md) (in [Qwen3](https://arxiv.org/abs/2505.09388)), [MoE++](moe-plus-plus/README.md), [MoSE](mose/README.md) |
| Score of the picked experts; load balanced mostly by a per-expert bias, not by a loss | [Auxiliary-loss-free balancing](aux-loss-free-balancing/README.md) (in [DeepSeek-V3](https://arxiv.org/abs/2412.19437)), [SMEBU](trinity-smebu/README.md) (in Trinity Large), [LatentMoE](latent-moe/README.md) (in Nemotron 3), [Grouped MoE](grouped-moe/README.md) |
| Score of the picked experts; each expert picks its own tokens, or gets a fixed share | [Sparse upcycling](sparse-upcycling/README.md), [Fine-grained scaling laws](fine-grained-scaling-laws/README.md), [MoNE](mone/README.md) |
| Score of the picked experts; the paper describes no balancing | [Mixtral](mixtral/README.md), [Matryoshka MoE](matryoshka-moe/README.md) |
| Skipped experts too, through a stored stand-in output | [Default MoE](default-moe/README.md) |
| Latency loss, plus a surrogate model that predicts the task loss | [Flextron](flextron/README.md) |
| No hard top-k: a ReLU gate, or a weighted average over everything | [ReMoE](relu-moe/README.md), [Soft MoE](soft-moe/README.md) |

**Gumbel-softmax:** none of these uses it. It samples experts and passes a straight-through gradient, as in the recent [StaVER](https://arxiv.org/abs/2612.31670) (not covered here).

## Elastic, growing and merging

| What changes | Papers |
|---|---|
| One set of weights holds many model sizes | [Slimmable networks](slimmable-networks/README.md), [Once-for-All](once-for-all/README.md), [MatFormer](matformer/README.md) |
| MoE whose compute is chosen at inference | [Flextron](flextron/README.md), [MoNE](mone/README.md), [MoSE](mose/README.md), [Matryoshka MoE](matryoshka-moe/README.md) |
| A trained model is grown into a bigger one | [Net2Net](net2net/README.md), [RBDC](rbdc/README.md), [Sparse upcycling](sparse-upcycling/README.md) |
| Experts are merged after training | [SLEM](slem/README.md) |
| Expert size (granularity) | [DeepSeekMoE](deepseek-moe/README.md), [Fine-grained scaling laws](fine-grained-scaling-laws/README.md), [Grouped MoE](grouped-moe/README.md) |

In each routing diagram, rows are tokens and columns are experts: the left panel shows which experts run, the right what the router learns from ([draw_routing_matrices.py](draw_routing_matrices.py)). Papers without a router show which weights each model size uses instead ([draw_weight_matrices.py](draw_weight_matrices.py)).
