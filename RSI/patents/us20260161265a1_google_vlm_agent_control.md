# [US20260161265A1: Agent control using vision and language models](https://patents.google.com/patent/US20260161265A1/en)

## Meta

* Patent    - US20260161265A1 (Published Application; pending in Google Patents)
* Year      - 2026 (Published Jun 11, 2026; Priority Dec 5, 2024; US Filed Feb 20, 2025)
* Assignee  - Google LLC
* Inventors - Marc Stogaitis, Mimi Sun
* One liner - Grounds a vision-language model's GUI actions by marking and indexing visible interface controls, then uses the updated interface across action iterations to answer a user's request.
* Model     - Vision-language model + annotated GUI image with indexed interactable elements + UI action executor
* Datasets  - User's natural-language task, screenshots or images of the current GUI, and resulting interface state
* Baselines - GUI automation based on unanchored visual interpretation or coordinates alone

## What problem does it solve?

- A model asked to operate an interface must map objects in a visual screenshot to the actual buttons, fields, or other controls that can be acted on
- If that visual-to-control mapping is unclear or the interface changes after an action, the model can select the wrong target or continue using stale screen state

## How does it solve it?

### Claimed visual grounding & action loop

1. Receive a **natural-language query** describing a task to perform through a graphical user interface
2. Capture the current GUI and annotate interactable elements with visible marks and index values
3. Provide the query and annotated GUI image to a **vision-language model**
4. Have the model return one or more actions paired with the index of the interface element for each action
5. Execute an action, obtain the **updated GUI**, and use that new state for subsequent actions and the final response

### Algorithm (conceptual grounded GUI loop)

```python
ui = capture_current_gui()

while not task_complete(query, ui):
    marked_ui, index_map = mark_interactable_elements(ui)
    action = vlm.plan_action(query, marked_ui)  # action + element index
    ui = execute_action(action, index_map, ui)

response = vlm.answer_from_result(query, ui)
return response
```

### Model

- A multimodal model interprets a user request alongside a marked screenshot; an indexed mapping connects the predicted action to a specific GUI control

## How is this patent novel?

- Uses a set-of-marks/indexing scheme to make the mapping between visible UI controls and model-selected actions explicit
- Repeats grounding against the **updated GUI** during interaction, tying later actions and the final answer to the evolving interface state

## List of experiments / claimed validation

- The published application describes methods and embodiments for marked-image GUI control; no standard benchmark results are reported in the patent summary

### Ablation Studies

- Not reported in the public patent summary

### Efficiency analysis

- The index-based grounding is intended to make action targets clearer to the model; no quantitative latency or success-rate comparison is reported in the patent summary

## Preliminaries

### Grounded tool use vs. recursive self-improvement

- This is an interaction and control mechanism: the model selects actions in an external GUI and observes its updated state. It does not claim self-training, code modification, or autonomous model improvement

### Why refresh the GUI state?

- Re-reading the interface after an action lets the next decision depend on what actually appeared or changed, rather than on an assumed transition

## GPU hours

- Not mentioned in the patent disclosure.

## Key takeaways

- Google's June 2026 application (`US20260161265A1`) describes a concrete visual grounding mechanism for language-directed GUI agents
- Marked controls and state refresh provide a useful low-level action loop for agents, but the application is about reliable UI execution rather than recursive self-improvement

## What I still do not understand?

## Ideas to pursue

- Test whether indexed visual targets reduce action errors under layout shifts, occlusion, and similar-looking controls, and track recovery when an action produces an unexpected interface state

## Similar papers & patents

- [US12641043B2: Automating task generation and execution using autonomous agents](https://patents.google.com/patent/US12641043B2/en)
- [US20260017525A1: Validating Autonomous Artificial Intelligence Agents Using Generative AI](https://patents.google.com/patent/US20260017525A1/en)
- [US20260339634A1: Optimizing Algorithms for Target Processors Using Representation Neural Networks](https://patents.google.com/patent/US20260339634A1/en)
