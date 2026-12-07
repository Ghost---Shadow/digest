# [US12641043B2: Automating task generation and execution using autonomous agents](https://patents.google.com/patent/US12641043B2/en)

## Meta

* Patent    - US12641043B2 (Granted US Patent; application published as US20250286837A1)
* Year      - 2026 (Granted May 26, 2026; Filed Mar 7, 2024; Application published Sep 11, 2025)
* Assignee  - Google LLC
* Inventors - Xiaohang Li, Sikun Lin, Haifeng Gong
* One liner - Splits a user objective into prioritized tasks and subtasks for autonomous agents to execute, generate and score candidate digital components, and create follow-on tasks from execution results and stored context.
* Model     - Task-creation, task-prioritization, execution, and summarization agents + generative model
* Datasets  - User objectives, user-provided and contextual digital components, task execution results, and performance data
* Baselines - Manually planned and executed digital-component campaigns

## What problem does it solve?

- Turning a high-level objective into a complete sequence of content-generation and campaign actions requires users to plan, coordinate, and monitor many dependent steps
- A one-shot generative response does not by itself prioritize work, wait for prerequisite tasks, track execution context, or determine what to do after a task completes

## How does it solve it?

### Claimed task-generation & execution flow

1. Receive a **user objective**, such as achieving a target increase in product sales within a budget
2. Use a **task-creation agent** to break the objective into tasks and subtasks, including generation of digital components
3. Use a **task-prioritization agent** to order the subtasks and enforce dependencies
4. Have an **execution agent** retrieve relevant context from memory, prompt a generative model, and carry out each task when its prerequisites are complete
5. Score candidate digital components, select one or more, and assemble the output component
6. Send execution results back to the task-creation agent, which can create later tasks using those results and stored context

### Algorithm (conceptual objective-to-follow-up loop)

```python
pending = task_creation_agent.decompose(objective, user_context)
completed = set()

while pending:
    # Topological scheduling: only tasks whose prerequisites have completed
    # are eligible; the prioritizer orders those currently ready.
    ready = [t for t in pending if prerequisite_ids(t) <= completed]
    if not ready:
        raise RuntimeError("dependency graph is stalled or contains a cycle")

    task = prioritization_agent.order(ready)[0]
    context = execution_memory.retrieve(task)
    result = execution_agent.run(task, context, generative_model)
    if not task_complete(task, result):
        raise RuntimeError(f"task {task.id} did not complete successfully")

    execution_memory.store(task, result)
    completed.add(task.id)
    pending.remove(task)

    # Completed work may produce new tasks; they enter the same ready queue.
    follow_ups = task_creation_agent.update_plan(task, result, execution_memory)
    pending.extend(follow_ups)
```

### Model

- A multi-agent workflow with task creation, prioritization, execution, and summarization roles, connected to a generative model and context memory

## How is this patent novel?

- Claims an end-to-end agent workflow that turns an objective into dependent tasks, executes them in priority order, and uses task results to generate subsequent work
- Applies that workflow to generating and selecting digital components and managing associated campaigns, rather than claiming general-purpose self-modification of an AI model

## List of experiments / claimed validation

- The patent describes system and method embodiments for autonomous task planning, component generation, selection, and execution; it does not report standard ML benchmark results in the patent summary

### Ablation Studies

- Not reported in the patent disclosure as a standard ablation study

### Efficiency analysis

- Intended to automate planning and coordination across dependent campaign tasks; no quantitative efficiency comparison is reported in the patent summary

## Preliminaries

### Bounded agent automation vs. recursive self-improvement

- The disclosure also describes an optional performance-guided refinement path for the task-generation LLM: generate candidate tasks, measure their performance, use a strong candidate to create training data, and refine the LLM
- This is bounded, task-performance-driven model refinement; it is not an agent rewriting its own architecture or training code

### Task dependency and memory

- The execution agent can wait for preceding tasks and use stored execution context to decide when a task is ready and how to carry it out

## GPU hours

- Not mentioned in the patent disclosure.

## Key takeaways

- Google's 2026 grant (`US12641043B2`) protects an objective-to-task-to-execution workflow for autonomous digital-component and campaign operations
- The self-extending task list is a practical agent-orchestration pattern, while the patent's claims remain scoped to task generation/execution rather than open-ended recursive self-improvement

## What I still do not understand?

## Ideas to pursue

- Compare the patent's result-driven follow-up task generation with research agents that update their own code or experiments, and identify what evaluation or approval gate would be needed before autonomous execution in higher-stakes domains

## Similar papers & patents

- [US20260161265A1: Agent control using vision and language models](https://patents.google.com/patent/US20260161265A1/en)
- [US20260017525A1: Validating Autonomous Artificial Intelligence Agents Using Generative AI](https://patents.google.com/patent/US20260017525A1/en)
- [US20260339634A1: Optimizing Algorithms for Target Processors Using Representation Neural Networks](https://patents.google.com/patent/US20260339634A1/en)
