# Mixture of Experts: how the router is trained

Picking the top k experts is not differentiable. The common answer is not to sample at all: pick deterministically, multiply each picked expert's output by its router score, and let the task loss train the router through that score. The work then goes into keeping experts evenly loaded.

| What trains the router | Papers |
|---|---|
| Score of the picked experts, plus a load balancing loss | [DeepSeekMoE](deepseek-moe/README.md), [OLMoE](olmoe/README.md), [Global-batch balancing](global-batch-balancing/README.md) (in [Qwen3](https://arxiv.org/abs/2505.09388)), [MoE++](moe-plus-plus/README.md) |
| Score of the picked experts; load balanced mostly by a per-expert bias, not by a loss | [Auxiliary-loss-free balancing](aux-loss-free-balancing/README.md) (in [DeepSeek-V3](https://arxiv.org/abs/2412.19437)), [SMEBU](trinity-smebu/README.md) (in Trinity Large), [LatentMoE](latent-moe/README.md) (in Nemotron 3) |
| Skipped experts too, through a stored stand-in output | [Default MoE](default-moe/README.md) |
| No hard top-k: a ReLU gate, or a weighted average over everything | [ReMoE](relu-moe/README.md), [Soft MoE](soft-moe/README.md) |

**Gumbel-softmax:** none of these ten uses it. It samples experts and passes a straight-through gradient, as in the recent [StaVER](https://arxiv.org/abs/2612.31670) (not covered here).

In each diagram, rows are tokens and columns are experts: the left panel shows which experts run, the right what the router learns from. They come from [draw_routing_matrices.py](draw_routing_matrices.py).
