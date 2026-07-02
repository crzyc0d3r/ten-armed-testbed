# ten-armed-testbed

The multi-armed bandit is the smallest setting that still contains the heart
of reinforcement learning: the **exploration–exploitation tradeoff**. This
repo implements the classic 10-armed Gaussian testbed and compares four
action-selection strategies head-to-head.

## Why bandits first

A bandit strips RL down to a single repeated decision: `k` slot-machine arms,
each with an unknown mean payout. There are no states and no long-term
consequences — every step you just choose an arm and see a noisy reward. That
isolates one question: *how much should you keep sampling arms you believe
are worse, in case your beliefs are wrong?* Every strategy below is a
different answer, and the same tension reappears in full RL (and in LLM
post-training, A/B testing, ad serving, clinical trials...).

## The testbed

- 10 arms, true values `q*(a) ~ N(0, 1)`, rewards `N(q*(a), 1)`.
- Agents keep **sample-average** estimates `Q(a)` (incremental update).
- Results are averaged over 2000 independent bandit problems, 1000 steps each.

## Strategies compared

| Strategy | Idea | Failure mode it fixes / has |
|---|---|---|
| Greedy | always take the current best `Q` | locks onto a lucky early arm, never recovers |
| ε-greedy (0.1, 0.01) | random arm with probability ε | keeps exploring forever; ε trades speed vs. ceiling |
| Optimistic init (`Q1=5`, ε=0) | start all estimates absurdly high | forces early systematic exploration, then goes greedy |
| UCB (`c=2`) | pick `argmax Q(a) + c·sqrt(ln t / N(a))` | explores arms *because* they are under-sampled, not at random |

Typical outcome after 1000 steps: greedy plateaus lowest, ε-greedy(0.1)
climbs fast but caps (it wastes 10% of pulls exploring), ε-greedy(0.01)
climbs slower to a higher ceiling, optimistic and UCB do best on this
stationary problem.

## Code map

| File | Purpose |
|---|---|
| `bandit.py` | `KArmedBandit` environment + `ActionValueAgent` (greedy / ε-greedy / optimistic / UCB in one class) |
| `run_testbed.py` | Experiment driver: runs all strategies, prints a summary table, saves the two standard plots |
| `requirements.txt` | numpy, matplotlib |

```mermaid
flowchart LR
    subgraph loop [one step, repeated 1000x]
        A[Agent selects arm] --> E[Bandit returns reward]
        E --> U[Update Q via sample average]
        U --> A
    end
    loop --> R[2000-run averages]
    R --> P1[avg_reward.png]
    R --> P2[optimal_action.png]
```

## Run it

```bash
pip install -r requirements.txt
python run_testbed.py           # full 2000-run experiment
python run_testbed.py --quick   # 200 runs, fast smoke test
```

Outputs: a console summary table plus `avg_reward.png` and
`optimal_action.png`.

## Further reading

The testbed follows the setup popularized in Sutton & Barto,
*Reinforcement Learning: An Introduction* (chapter 2), freely available at
<http://incompleteideas.net/book/the-book.html>.
