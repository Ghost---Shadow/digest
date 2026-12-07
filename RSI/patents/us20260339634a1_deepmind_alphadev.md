# [US20260339634A1: Optimizing Algorithms for Target Processors Using Representation Neural Networks](https://patents.google.com/patent/US20260339634A1/en)

## Meta

* Patent    - US20260339634A1 (Published Application, US Class 717/106)
* Year      - 2026 (Published Oct 29, 2026; US Filed Jan 21, 2025; PCT Filed Jul 21, 2023)
* Assignee  - DeepMind Technologies Limited
* Inventors - Andrea Michi, Daniel J. Mankowitz, Anton Zhernov, Marco Oreste Gelmi, Marco Selvi, Cosmin Paduraru, Edouard Leurent, Amol Balkishan Mandhane, Shariq Nadeem Iqbal, David Silver, Martin Riedmiller, Pushmeet Kohli, Oriol Vinyals
* One liner - RL + look-ahead search iteratively constructs and verifies low-level assembly/chip instructions for core routines (sorting, hashing), retaining faster, provably equivalent variants (`AlphaDev` patent).
* Model     - Reinforcement learning agent + state representation neural network (Transformer / GNN) + look-ahead search (MCTS)
* Datasets  - Core algorithmic primitives (sorting, hashing) evaluated on target processor specifications
* Baselines - Human-engineered compiler/standard-library assembly routines

## What problem does it solve?

- Core low-level software routines (sorting, hashing, swap/copy kernels) run everywhere and are traditionally hand-tuned by compiler/assembly experts
- Compilers miss subtle instruction-level shortcuts tied to specific processor registers and instruction sets
- Naive generative code search can break functional correctness unless every candidate sequence is verified against the target specification

## How does it solve it?

### Claimed system & method flow

1. Receive a **target algorithm** (e.g., sorting or hashing) and a **target processor specification** (register constraints and available instruction set)
2. Build a candidate low-level program (assembly / machine instructions) **sequentially, one instruction at a time**
3. At each step, pass the partial draft program (code structure, data flow, memory state, register utilization) through a **state representation neural network** (Transformer or GNN) to produce a latent vector state
4. Use an **RL agent + look-ahead search (e.g., Monte Carlo Tree Search)** to pick the next instruction to append or prune
5. Evaluate completed or partial instruction sequences on two axes:
   - **Correctness check:** Execute against test inputs to verify outputs match the original specification
   - **Performance / latency score:** Measure instruction count or hardware execution latency on the target processor
6. Feed combined correctness + latency reward back to update the RL policy and keep faster, functionally equivalent routines

### Algorithm (claimed optimization loop)

```python
program = empty_instruction_sequence()
state_net = init_representation_network()   # Transformer or GNN
policy = init_rl_policy()

for step in range(max_instructions):
    state_vec = state_net(program, registers, memory_state, target_arch)
    instr = mcts_select_instruction(policy, state_vec, instruction_set)
    program.append(instr)

if verify_correctness(program, test_inputs, reference_fn):
    latency = measure_processor_latency(program, target_arch)
    reward = compute_speed_reward(latency)
    update_policy(policy, state_net, reward)
```

### Model

- State representation neural network (Transformer or graph neural network) paired with a reinforcement learning policy and MCTS look-ahead search

## How is this patent novel?

- Frames assembly-level code synthesis as a sequential RL game over CPU registers/memory rather than high-level text completion
- Combines a neural state encoder over live register/memory flow with hard functional-equivalence checks and real hardware latency rewards
- Covers the foundational `AlphaDev` approach that later fed into automated code/kernel RSI pipelines

## List of experiments / claimed validation

- Patent disclosures cover fundamental routines such as **sorting** and **hashing**, verifying functional equivalence across test distributions while beating human-tuned assembly routines in latency and instruction count
- (Note: patent specification details embodiments rather than standard academic benchmark tables)

### Ablation Studies

- Not reported in standard academic ablation form; specification covers architectural variants (Transformer vs. GNN state encoders, look-ahead search + RL policy updates)

### Efficiency analysis

- Targets direct reduction in instruction count and hardware execution latency on the target processor

## Preliminaries

### Connection to RSI

- Not full self-rewriting RSI by itself (the RL agent optimizes target assembly kernels rather than its own Python training code), but serves as the automated code-synthesis and verifier-gated optimization engine underlying later self-improving coding loops

### State representation of partial programs

- Instead of treating assembly purely as flat text, encoding register allocation and data flow lets the policy reason over valid machine state transitions

## GPU hours

- Not mentioned in patent bibliographic summary.

## Key takeaways

- DeepMind's late-2026 published patent (`US20260339634A1`) protects the `AlphaDev` RL + MCTS assembly-optimization loop rather than using the buzzword "RSI"
- The key pattern—**sequential synthesis + strict equivalence check + hardware latency reward**—is the template behind verifier-gated code self-improvement
- Patent publication lag (~18+ months from PCT filing in July 2023) explains why late-2026 Google Patents results show 2023–2025 core code-optimization inventions

## What I still do not understand?

## Ideas to pursue

- Compare verifier-gated RL kernel search (`AlphaDev`) against LLM harness self-rewriting (`AIDE^2` on GPU kernels) to see where LLM semantic priors replace MCTS over raw instructions

## Similar papers & patents

- [Recursive self-improvement of AI research agents](https://arxiv.org/abs/2609.26457)
- [ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution](https://arxiv.org/abs/2509.19349)
- [US20260277953A1: Generative AI-Based GPU Performance Diagnostics and Code Generation](https://patents.google.com/patent/US20260277953A1/en)
- [US12293169: Self-creating, self-improving, and self-simulating artificial intelligence](https://patents.google.com/?q=US12293169)
