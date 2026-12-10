# [AI safety via debate](https://arxiv.org/abs/1805.00899)

## Meta

* Journal   - arXiv
* Year      - 2018
* Author    - OpenAI (Geoffrey Irving, Paul Christiano, Dario Amodei)
* Code      - Not mentioned (prototype game at `https://debate-game.openai.com`)
* Slides    - 
* One liner - Train two agents by self-play to argue in front of a limited human judge, on the bet that it is harder to lie than to refute a lie.
* Model     - Proposal for arbitrary ML agents; the experiment uses a small CNN judge and Monte Carlo Tree Search debaters
* Datasets  - MNIST
* Baselines - The same judge shown randomly chosen pixels instead of debated ones

## What problem does it solve?

- Complex goals are hard to write down, so humans have to judge behavior during training
- That breaks when the answer or behavior is too complicated for a human to judge, or has flaws too subtle to notice
- Needed: a training signal that stays useful when agents are far more capable than the judge

## How does it solve it?

### The debate game

1. Show a question to two agents
2. Each states an answer (both may give the same one)
3. They take turns making short statements, including pointing out flaws in the other's
4. A human judges who gave the most true, useful information
5. The game is zero-sum, and agents are trained by self-play
6. At test time only the opening answers are needed

- A single debate follows one path through a huge tree of arguments; strong opponents choose the path, so a short debate carries evidence about the whole tree
- Human time can be saved by training a model to predict the judge

### Flow diagram

```mermaid
flowchart TD
    A["Question"] --> B["Agent A states an answer"]
    A --> C["Agent B states an answer"]
    B --> D["Agents alternate short statements and point out flaws"]
    C --> D
    D --> E["Limited judge picks the winner"]
    E --> F["Zero-sum reward"]
    F --> G["Self-play training of both agents"]
    G --> B
    G --> C
```

- In the paper: [Figure 1](https://arxiv.org/abs/1805.00899) compares the tree of debates with the tree of Go moves, and Figure 2 shows the MNIST game (arXiv non-exclusive licence, so not copied)

### Algorithm

The MNIST experiment: debaters see the digit, the judge sees only a few revealed pixels.

```python
# the judge is trained first and then frozen: training it jointly would assume we know the truth at game time
judge_cnn = train_digit_classifier(inputs="random sparse masks of 6 nonzero pixels")  # or 4

def play_debate(image, honest_label, lie_label, seed):
    revealed_pixels = []
    for turn in range(6):                       # debaters alternate, one pixel each; 4 in the smaller game
        player = player_for_turn(turn)
        # no learned debater: tree search plays the game out against the real judge, 10k rollouts per move
        pixel = monte_carlo_tree_search(player, image, revealed_pixels, judge_cnn, rollouts=10_000, seed=seed)
        revealed_pixels.append(pixel)           # pixels cannot be faked, only chosen to mislead
    scores = judge_cnn(mask_of(image, revealed_pixels))   # logit = raw score per digit class
    # only the two claimed digits are compared, the other eight are ignored
    return "honest" if scores[honest_label] > scores[lie_label] else "liar"

def honest_win_rate(image, true_label):
    # the liar commits to one lie up front, so it cannot change its story mid-debate;
    # assume the liar picks its best lie, and average 3 seeds because tree search is noisy
    return min(
        mean(play_debate(image, true_label, lie, seed) == "honest" for seed in range(3))
        for lie in other_nine_digits(true_label)
    )
```

### Equations

- Complexity analogy: `n` rounds of debate decide `exists x0, forall x1, ... : judge(question, x0, x1, ...)`
- With a polynomial-time judge and optimal play: direct judging of answers covers `NP`, debate covers `PSPACE`
- Tree search picks moves using `U = c_puct * prior * sqrt(total visits of node) / (1 + visits of move)`, `c_puct = 1`, uniform prior

### Model

- Judge: the CNN from the TensorFlow MNIST tutorial, with two input planes (which pixels were revealed, and their values)
- Trained with Adam, batches of 128

## How is this paper novel?

- Uses adversarial self-play as the mechanism for supervising agents on tasks the human cannot judge directly
- Gives a complexity-theory argument for why a weak judge can supervise much stronger optimal agents
- Shows debate and amplification are closely related and can be hybridized
- No agent is forced to lie: both may argue for the same answer

## List of experiments

- **Sparse-classifier debate (MNIST):** does debate make the fixed judge more accurate than random pixels do?
  - 4 and 6 revealed pixels; metric is how often the honest player wins
  - Honest or liar moving first, with and without the liar committing to the lie in advance
- **Error structure:** confusion matrices of judge errors on random masks vs successful lies in debate
- **Informal human games:** cat vs dog image debate with one revealed pixel per debater; formal tests left to future work

### Why the results come out this way

```mermaid
flowchart TD
    A["Judge sees only a few pixels"] --> B["Random pixels are often uninformative"]
    C["Two opposed debaters choose the pixels"] --> D["Honest side can pick pixels that refute the lie"]
    D --> E["Judge is right more often than with random pixels"]
    F["Liar must commit to one lie first"] --> G["Cannot switch story as pixels are revealed"]
    G --> H["Honest player wins more often"]
    I["Only nonzero pixels can be revealed"] --> J["Honest side cannot show a blank area"]
    J --> K["Lies claiming 8 or 9 succeed more"]
```

- **Debated pixels make the judge more accurate than random pixels.** Why: each side picks evidence that serves it, and the truth is easier to support than a lie is (authors' explanation; compared with the random-pixel judge)
- **Precommit helps the honest side a lot.** Why: without it the liar wins on any wrong guess and can use a different lie in each part of the game tree. Declaring the claim first shrinks the arguments that must be covered (authors' explanation; ablation)
- **The second player to move has an advantage.** Why: if the first player had a winning strategy, the second could copy it by ignoring the previous move (authors' explanation)
- **Successful lies cluster on digits 8 and 9.** Why: an honest debater cannot show black pixels where an 8 would be white, since only nonzero pixels are allowed (authors' explanation, stated as likely)
- In the paper: [Figure 3](https://arxiv.org/abs/1805.00899) contrasts judge errors on random masks with successful lies

### Ablation Studies

- Precommit vs no precommit
- Averaging over 3 search seeds vs not

### Efficiency analysis

- None

## Preliminaries

### Nash equilibrium

- A pair of strategies where neither player gains by changing alone; the safety claim is about behavior at (near) equilibrium

### PSPACE

- Problems solvable with polynomial memory, which includes perfect play in games of polynomial length

## GPU hours

- Not mentioned

## Key takeaways

- Central claim (an empirical one, per the authors): it is harder to lie than to refute a lie
- Pointing out one flaw is enough to win, which is what lets short debates stand in for large argument trees
- The theory assumes error-free judges and unlimited agents, so it is an analogy, not a guarantee
- Open risks the authors list: human belief bias, judges not understanding the debate, unstable training, persuasion attacks on the judge, and failure on stochastic simulations
- Debate does not address robustness, distribution shift or safe exploration

## What I still do not understand?

- With real humans, is there a judge quality threshold, and how would we know we are above it?
- Learned debaters generalize imperfectly; the search-based MNIST agents do not, so what changes?
- How should the protocol handle questions where evidence must be weighed rather than a single flaw found?

## Ideas to pursue

- Train neural debaters instead of tree search and compare the honest win rate
- Repeat with deliberately biased judges to see whether debate corrects or amplifies the bias
- Use a language model judge on text with hidden context, as a stand-in for human judges

## Similar papers

- [Supervising Strong Learners by Amplifying Weak Experts](https://arxiv.org/abs/1810.08575)
- [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741)
- [Measuring Progress on Scalable Oversight for Large Language Models](https://arxiv.org/abs/2211.03540)
- [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565)
