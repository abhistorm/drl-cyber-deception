"""Generate README images from actual training results.

Run train.py first. Usage: python make_images.py
Writes docs/images/*.png from results/reward_curve.csv + metrics.json.
"""

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "docs", "images")
os.makedirs(OUT, exist_ok=True)


def reward_curve():
    episodes, rewards, means = [], [], []
    with open("results/reward_curve.csv") as fh:
        for row in csv.DictReader(fh):
            episodes.append(int(row["episode"]))
            rewards.append(float(row["reward"]))
            means.append(float(row["mean_reward_50"]))
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(episodes, rewards, color="#90caf9", lw=0.5, alpha=0.6,
            label="episode reward")
    ax.plot(episodes, means, color="#1565c0", lw=2,
            label="mean reward (50-episode window)")
    ax.axhline(10, color="#2e7d32", ls="--", lw=1, label="catch (+10)")
    ax.axhline(-10, color="#c62828", ls="--", lw=1, label="breach (-10)")
    ax.set_xlabel("training episode")
    ax.set_ylabel("episode reward")
    ax.set_title("DQN defender learning curve (seed 42)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "reward_curve.png"), dpi=160)
    plt.close(fig)


def policy_comparison():
    with open("results/metrics.json") as fh:
        m = json.load(fh)
    trained, random = m["trained_policy_eval"], m["random_policy_eval"]
    labels = ["catch rate", "breach rate"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.bar(x - 0.19, [trained["catch_rate"], trained["breach_rate"]],
           width=0.38, color="#1565c0", label="trained DQN")
    ax.bar(x + 0.19, [random["catch_rate"], random["breach_rate"]],
           width=0.38, color="#bdbdbd", label="random decoy movement")
    for i, vals in enumerate([(trained["catch_rate"],
                               trained["breach_rate"]),
                              (random["catch_rate"],
                               random["breach_rate"])]):
        for j, v in enumerate(vals):
            ax.text(j + (i - 0.5) * 0.38, v + 0.02, f"{v:.1%}",
                    ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("share of 500 evaluation episodes")
    ax.set_title("Trained DQN vs random baseline (held-out seeds)")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "policy_comparison.png"), dpi=160)
    plt.close(fig)


def environment_diagram():
    rows, cols = 4, 5
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for r in range(rows):
        for c in range(cols):
            node = r * cols + c
            color = "#eeeeee"
            if node == 0:
                color = "#ffcdd2"          # attacker entry
            elif node == rows * cols - 1:
                color = "#c8e6c9"          # target
            ax.add_patch(plt.Rectangle((c, rows - 1 - r), 0.92, 0.92,
                                       facecolor=color, edgecolor="#777"))
            ax.text(c + 0.46, rows - 1 - r + 0.46, str(node),
                    ha="center", va="center", fontsize=10)
    ax.annotate("attacker\nentry", xy=(0.46, rows - 0.54),
                xytext=(-0.9, rows - 0.2), fontsize=10, color="#c62828",
                arrowprops=dict(arrowstyle="->", color="#c62828"))
    ax.annotate("target\nserver", xy=(cols - 0.54, 0.46),
                xytext=(cols - 0.4, -0.85), fontsize=10, color="#2e7d32",
                arrowprops=dict(arrowstyle="->", color="#2e7d32"))
    ax.text(2.46, 1.46, "decoy\n(honeypot)", ha="center", va="center",
            fontsize=9, color="#1565c0", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#e3f2fd",
                      edgecolor="#1565c0"))
    ax.set_xlim(-1.2, cols + 0.6)
    ax.set_ylim(-1.2, rows + 0.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Simulated network: 4x5 host grid\n"
                 "attacker moves toward target, defender moves the decoy "
                 "one host/step", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "environment.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    reward_curve()
    policy_comparison()
    environment_diagram()
    print("wrote", sorted(os.listdir(OUT)))
