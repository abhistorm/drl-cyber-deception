"""Train the DQN defender and evaluate it against a random baseline.

Usage: python train.py [--episodes 6000] [--seed 42]
Writes results/metrics.json and results/reward_curve.csv, and prints a
summary. All numbers reported in the README come from this script.
"""

import argparse
import csv
import json
import os

import numpy as np

from deception.env import CyberDeceptionEnv
from deception.dqn import DQNAgent


def run_episode(env, policy):
    obs, _ = env.reset()
    total, outcome = 0.0, "timeout"
    while True:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        total += reward
        outcome = info["outcome"]
        if terminated or truncated:
            return total, outcome


def evaluate(env, policy, episodes=500):
    rewards, outcomes = [], {"caught": 0, "breach": 0, "timeout": 0}
    for _ in range(episodes):
        r, outcome = run_episode(env, policy)
        rewards.append(r)
        outcomes[outcome] += 1
    return {
        "mean_reward": round(float(np.mean(rewards)), 3),
        "catch_rate": round(outcomes["caught"] / episodes, 3),
        "breach_rate": round(outcomes["breach"] / episodes, 3),
        "timeout_rate": round(outcomes["timeout"] / episodes, 3),
        "episodes": episodes,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    env = CyberDeceptionEnv(seed=args.seed)
    agent = DQNAgent(env.obs_dim, env.n_actions, seed=args.seed)
    rng = np.random.default_rng(args.seed)

    rewards = []
    for ep in range(args.episodes):
        epsilon = max(0.05, 1.0 - ep / (0.7 * args.episodes))
        obs, _ = env.reset()
        total = 0.0
        while True:
            action = agent.act(obs, epsilon)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            agent.remember(obs, action, reward, next_obs,
                           terminated or truncated)
            agent.learn()
            obs, total = next_obs, total + reward
            if terminated or truncated:
                break
        rewards.append(total)

    eval_env = CyberDeceptionEnv(seed=1234)  # held-out evaluation seeds
    trained = evaluate(eval_env, lambda o: agent.act(o, 0.0))
    random = evaluate(CyberDeceptionEnv(seed=1234),
                      lambda o: int(rng.integers(0, env.n_actions)))
    metrics = {
        "episodes_trained": args.episodes,
        "seed": args.seed,
        "train_mean_reward_first_100": round(float(np.mean(rewards[:100])), 3),
        "train_mean_reward_last_100": round(float(np.mean(rewards[-100:])), 3),
        "trained_policy_eval": trained,
        "random_policy_eval": random,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    with open("results/reward_curve.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode", "reward", "mean_reward_50"])
        for i, r in enumerate(rewards):
            window = rewards[max(0, i - 49):i + 1]
            w.writerow([i + 1, r, round(float(np.mean(window)), 3)])
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
