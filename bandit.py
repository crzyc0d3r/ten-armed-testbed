"""Multi-armed bandit environment and action-value agents.

The environment is the classic k-armed testbed: each arm's true value
q*(a) is drawn from N(0, 1) and pulling arm a returns a reward drawn
from N(q*(a), 1).

The agent keeps sample-average estimates Q(a) and supports four
action-selection strategies:

- greedy               (epsilon = 0, Q1 = 0)
- epsilon-greedy       (epsilon > 0)
- optimistic greedy    (epsilon = 0, Q1 >> 0)
- UCB                  (upper confidence bound with exploration constant c)
"""

import numpy as np


class KArmedBandit:
    """Stationary k-armed Gaussian bandit."""

    def __init__(self, k=10, rng=None):
        self.k = k
        self.rng = rng if rng is not None else np.random.default_rng()
        self.q_true = self.rng.normal(0.0, 1.0, size=k)
        self.best_action = int(np.argmax(self.q_true))

    def pull(self, action):
        return self.rng.normal(self.q_true[action], 1.0)


class ActionValueAgent:
    """Sample-average agent with greedy / eps-greedy / optimistic / UCB rules."""

    def __init__(self, k=10, epsilon=0.0, initial_q=0.0, ucb_c=None, rng=None):
        self.k = k
        self.epsilon = epsilon
        self.initial_q = initial_q
        self.ucb_c = ucb_c
        self.rng = rng if rng is not None else np.random.default_rng()
        self.reset()

    def reset(self):
        self.q = np.full(self.k, float(self.initial_q))
        self.n = np.zeros(self.k, dtype=int)
        self.t = 0

    def select(self):
        self.t += 1
        if self.ucb_c is not None:
            untried = np.flatnonzero(self.n == 0)
            if untried.size > 0:
                return int(self.rng.choice(untried))
            ucb = self.q + self.ucb_c * np.sqrt(np.log(self.t) / self.n)
            return int(np.argmax(ucb))
        if self.epsilon > 0 and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.k))
        # break ties randomly, otherwise greedy always picks arm 0 early on
        best = np.flatnonzero(self.q == self.q.max())
        return int(self.rng.choice(best))

    def update(self, action, reward):
        self.n[action] += 1
        self.q[action] += (reward - self.q[action]) / self.n[action]
