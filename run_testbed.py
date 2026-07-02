"""Run the 10-armed testbed and compare four action-selection strategies.

For each strategy we average over many independent bandit problems and
report (a) average reward per step and (b) how often the truly best arm
was chosen. Plots are written to avg_reward.png and optimal_action.png.

Run:
    python run_testbed.py            # 2000 runs x 1000 steps (~a minute)
    python run_testbed.py --quick    # 200 runs, for a fast smoke test
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bandit import ActionValueAgent, KArmedBandit

STRATEGIES = {
    "greedy":                 dict(epsilon=0.0),
    "eps-greedy (0.1)":       dict(epsilon=0.1),
    "eps-greedy (0.01)":      dict(epsilon=0.01),
    "optimistic (Q1=5)":      dict(epsilon=0.0, initial_q=5.0),
    "UCB (c=2)":              dict(ucb_c=2.0),
}


def run_strategy(kwargs, runs, steps, k=10, seed=0):
    rng = np.random.default_rng(seed)
    rewards = np.zeros((runs, steps))
    optimal = np.zeros((runs, steps))
    for r in range(runs):
        env = KArmedBandit(k=k, rng=rng)
        agent = ActionValueAgent(k=k, rng=rng, **kwargs)
        for t in range(steps):
            a = agent.select()
            reward = env.pull(a)
            agent.update(a, reward)
            rewards[r, t] = reward
            optimal[r, t] = a == env.best_action
    return rewards.mean(axis=0), optimal.mean(axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--quick", action="store_true", help="200 runs only")
    args = parser.parse_args()
    runs = 200 if args.quick else args.runs

    results = {}
    for i, (name, kwargs) in enumerate(STRATEGIES.items()):
        print(f"running {name:20s} ({runs} runs x {args.steps} steps)...")
        results[name] = run_strategy(kwargs, runs, args.steps, seed=i)

    fig, ax = plt.subplots(figsize=(9, 5))
    for name, (avg_r, _) in results.items():
        ax.plot(avg_r, label=name, linewidth=1)
    ax.set_xlabel("step")
    ax.set_ylabel("average reward")
    ax.set_title(f"10-armed testbed, {runs} runs")
    ax.legend()
    fig.tight_layout()
    fig.savefig("avg_reward.png", dpi=130)

    fig, ax = plt.subplots(figsize=(9, 5))
    for name, (_, opt) in results.items():
        ax.plot(100 * opt, label=name, linewidth=1)
    ax.set_xlabel("step")
    ax.set_ylabel("% optimal action")
    ax.set_title(f"10-armed testbed, {runs} runs")
    ax.legend()
    fig.tight_layout()
    fig.savefig("optimal_action.png", dpi=130)

    print("\nfinal-100-step summary")
    print(f"{'strategy':22s} {'avg reward':>11s} {'% optimal':>10s}")
    for name, (avg_r, opt) in results.items():
        print(f"{name:22s} {avg_r[-100:].mean():11.3f} "
              f"{100 * opt[-100:].mean():9.1f}%")
    print("\nwrote avg_reward.png and optimal_action.png")


if __name__ == "__main__":
    main()
