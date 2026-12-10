# [Which Economic Tasks are Performed with AI? Evidence from Millions of Claude Conversations](https://arxiv.org/abs/2503.04761)

## Meta

* Journal   - arXiv
* Year      - 2025
* Author    - Anthropic (Kunal Handa, Alex Tamkin, Miles McCain, Saffron Huang, ..., Dario Amodei, Jared Kaplan, Jack Clark, Deep Ganguli)
* Code      - Data: [huggingface.co/datasets/Anthropic/EconomicIndex](https://huggingface.co/datasets/Anthropic/EconomicIndex/)
* Slides    - 
* One liner - Maps millions of real Claude.ai chats to US occupational tasks to measure what AI is used for and how.
* Model     - Clio, a privacy-preserving analysis tool that uses Claude to classify conversations (Claude 3.5 Haiku for the relevance screen)
* Datasets  - Claude.ai Free and Pro conversations (December 2024 to January 2025); O*NET task database; US Bureau of Labor Statistics employment data
* Baselines - US workforce distribution; earlier forecasts of AI exposure (Webb, Eloundou et al.)

## What problem does it solve?

- Debate about AI and jobs lacked systematic evidence of what people actually use it for
- Forecasts estimate "exposure", controlled trials cover single domains, surveys rely on self-report
- None of these tracks real use across the whole economy as models change

## How does it solve it?

### Flow

1. Sample conversations and keep those that might involve an occupational task
2. The roughly 20K O*NET tasks do not fit in a context window, so build a 3-level hierarchy (12 top, 474 middle, 19,530 base tasks)
3. Assign each conversation to one task by walking down the hierarchy
4. Drop tasks seen in fewer than 5 accounts or 15 conversations (privacy and noise)
5. Roll tasks up into occupations and categories; join wage and "Job Zone" (preparation level) data
6. Separately label each conversation's skills and collaboration pattern

### Flow diagram

```mermaid
flowchart TD
    A["Claude.ai conversations"] --> B["Screen: possibly an occupational task?"]
    H["O*NET task statements"] --> I["Cluster into a 3-level hierarchy"]
    B --> C["Walk the hierarchy to one task"]
    I --> C
    C --> D["Drop rare tasks for privacy"]
    D --> E["Roll up to occupations"]
    E --> F["Join wage, Job Zone and workforce data"]
    A --> G["Label skills and collaboration pattern"]
```

- In the paper: [Figure 1](https://arxiv.org/abs/2503.04761) shows the framework, Figure 9 part of the task hierarchy

### Algorithm

```python
def assign_task(claude_screener, claude_classifier, conversation, task_hierarchy):
    # skip chats with no work-like task, so they are not forced into a category
    if not claude_screener.might_be_occupational(conversation):
        return None
    node = task_hierarchy.root
    while node.children:  # about 20K tasks cannot be listed in one prompt, so go level by level
        node = claude_classifier.pick_best_option(conversation, options=node.children)
    return node  # a single O*NET task


def count_by_occupation(conversations_per_task):
    totals = defaultdict(float)
    for task, count in conversations_per_task.items():
        for occupation in task.occupations:
            # split evenly so a task shared by many jobs is not counted several times
            totals[occupation] += count / len(task.occupations)
    return totals
```

### Equations

- Representation ratio: `share of conversations in a Job Zone / share of occupations in that zone`

### Model

- Hierarchy: embed task names (`all-mpnet-base-v2`), k-means into neighborhoods of about 40, let Claude propose, deduplicate and rename parent tasks
- Five collaboration patterns: **automative** (directive, feedback loop) and **augmentative** (task iteration, learning, validation)

## How is this paper novel?

- Measures observed use rather than predicting exposure
- Works at the task level, so it can say how much of a job is touched
- Separates automation from augmentation using the conversation itself
- Can be rerun over time without people reading the chats

## List of experiments

- **Tasks and occupations:** which O*NET tasks and categories appear, compared with the US workforce distribution
- **Depth:** fraction of occupations with at least a given share of their tasks seen in use
- **Skills:** which of the 35 O*NET skills Claude exhibits
- **Wage and barrier to entry:** usage against median wage and Job Zone
- **Automation vs. augmentation:** share of the five patterns, also per task
- **Model comparison:** task mix of Claude 3.5 Sonnet (new) vs. Claude 3 Opus
- **Dataset composition:** how much is work, coursework or personal use

### Why the results come out this way

```mermaid
flowchart TD
    A["Model is strong at text and code, outputs text only"] --> B["Use concentrates in software and writing"]
    C["Task needs physical manipulation"] --> D["Little use in manual jobs"]
    E["Regulation, sensitive data, readiness barriers"] --> F["Little use at the top of wage and training"]
    C --> F
    G["A job mixes many kinds of task"] --> H["AI touches parts of jobs, rarely most of one"]
    A --> H
```

- **Software and writing dominate:** they match what the model does well; for media jobs, the prevalence of marketing and writing (authors' explanation); software dominance is also tied here to this platform's users (my reading)
- **Little use in physical occupations:** they need manipulation of the environment (authors' explanation)
- **Low use at both wage extremes:** capability limits, physical requirements, or both; for the best paid also implementation cost, regulation and organizational readiness (authors' explanation, offered as possibilities)
- **Peak at bachelor's-level jobs, drop at the most trained:** structured analytical work suits current models, while regulation and sensitive data limit specialists (authors' explanation)
- **Deep use within a job is rare:** AI is used for particular tasks and not others, such as research but not hands-on treatment (authors' explanation)
- **Somewhat more augmentation than automation:** no reason given; users editing outputs outside the chat would raise augmentation further (authors' explanation)
- **Active Listening ranks high:** Claude's default habit of rephrasing and asking questions, not user demand (authors' explanation)
- **Opus vs. Sonnet differ by task:** Opus's character and writing style, Sonnet's coding strength (authors' explanation)
- **Results hold when counting accounts:** so they are not driven by jobs that generate many short chats (ablation)
- **Cluster-based method agrees on categories but poorly on tasks:** O*NET has near-duplicate tasks and many-to-many mappings that average out higher up (authors' explanation)
- In the paper: Figure 4 shows depth of use, Figure 6 wage, Figure 7 collaboration patterns

### Ablation Studies

- Counting conversations vs. unique accounts
- Allowing up to 3 task labels instead of 1
- Direct per-conversation assignment vs. assigning Clio's conversation clusters (about 2.8M conversations), compared by correlation and error
- Human validation of 150 hierarchy assignments and 150 collaboration labels

### Efficiency analysis

- None

## Preliminaries

### O*NET

- US Department of Labor database of occupations, their task statements, skills, wages and preparation levels

### Task-based view of automation

- A job is a bundle of tasks; technology can replace some and complement others

## GPU hours

- Not applicable (no model is trained)

## Key takeaways

- Software development and writing dominate because that is where a text-and-code model fits
- AI reaches many occupations but only some of their tasks, so jobs are more likely reshaped than replaced for now
- Both augmentation and automation are common, with augmentation somewhat ahead
- Physical requirements, regulation and capability limits explain the low-use ends, per the authors
- Limits: one platform, short snapshots, no view of what users do with the output, static US task list

## What I still do not understand?

- A recipe request can count as a chef's task; how much of the occupational mapping is hobby or personal use?
- Directive chats may still be edited afterwards, so how reliable is the augmentation vs. automation split?
- Accuracy of the lowest hierarchy level was validated on feedback conversations; does it hold on normal traffic?
- Does broad usage predict productivity gains or job loss? The authors say this data cannot tell

## Ideas to pursue

- Repeat the measurement over time and test which capability releases move which tasks
- Include API traffic, where automation may look very different
- Surface clusters that match no O*NET task to detect new kinds of work

## Similar papers

- [Clio: Privacy-Preserving Insights into Real-World AI Use](https://arxiv.org/abs/2412.13678)
- [GPTs are GPTs: labor market impact potential of LLMs](https://arxiv.org/abs/2303.10130)
- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861)
