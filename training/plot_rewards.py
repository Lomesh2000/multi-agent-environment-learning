"""
plot_rewards.py — Visualise GRPO training progress
====================================================
Reads reward_log.jsonl written by train_grpo.py and
produces two plots:

  1. Mean reward per step (with min/max band)
  2. Reward by difficulty level

Run:
    python training/plot_rewards.py
    python training/plot_rewards.py --log ./reward_log.jsonl --out ./plots/
"""

import argparse
import json
import os
from collections import defaultdict

def load_log(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def plot(log_path: str, out_dir: str):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("❌ matplotlib not installed.  pip install matplotlib")
        return

    os.makedirs(out_dir, exist_ok=True)
    records = load_log(log_path)

    if not records:
        print(f"❌ No records found in {log_path}")
        return

    # Accept both legacy {"step": ...} entries and new {"tag": ...} entries.
    # When the new schema is in use, we synthesise an integer "step" from
    # the record index so the plot still renders.
    for i, r in enumerate(records):
        r.setdefault("step", i + 1)

    steps        = [r["step"]        for r in records]
    means        = [r["mean_reward"] for r in records]
    maxes        = [r["max_reward"]  for r in records]
    mins         = [r["min_reward"]  for r in records]
    difficulties = [r["difficulty"]  for r in records]

    # --- Plot 1: mean reward with band ---
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, means, label="Mean reward", color="#4C6EF5", linewidth=2)
    ax.fill_between(steps, mins, maxes, alpha=0.2, color="#4C6EF5", label="Min/Max band")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)

    # Mark difficulty changes
    prev_d = None
    for s, d in zip(steps, difficulties):
        if d != prev_d:
            ax.axvline(s, color="orange", linestyle=":", linewidth=1.2, alpha=0.7)
            ax.text(s + 0.5, ax.get_ylim()[0] * 0.9, f"D{d}", fontsize=8, color="orange")
            prev_d = d

    ax.set_xlabel("Training Step")
    ax.set_ylabel("Episode Reward")
    ax.set_title("SalesPath GRPO — Mean Reward per Step")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path1 = os.path.join(out_dir, "reward_curve.png")
    plt.savefig(path1, dpi=150)
    print(f"✅ Saved: {path1}")

    # --- Plot 2: per-difficulty box ---
    by_diff = defaultdict(list)
    for r in records:
        by_diff[r["difficulty"]].append(r["mean_reward"])

    fig2, ax2 = plt.subplots(figsize=(7, 5))
    labels = sorted(by_diff.keys())
    data   = [by_diff[d] for d in labels]
    ax2.boxplot(data, labels=[f"Difficulty {d}" for d in labels], patch_artist=True)
    ax2.set_ylabel("Mean Episode Reward")
    ax2.set_title("Reward Distribution by Difficulty Level")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    path2 = os.path.join(out_dir, "reward_by_difficulty.png")
    plt.savefig(path2, dpi=150)
    print(f"✅ Saved: {path2}")

    # Print quick stats
    print(f"\n📊 Training summary ({len(records)} steps)")
    print(f"   Start mean reward : {means[0]:+.3f}")
    print(f"   End mean reward   : {means[-1]:+.3f}")
    print(f"   Best mean reward  : {max(means):+.3f}  (step {steps[means.index(max(means))]})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="./reward_log.jsonl")
    parser.add_argument("--out", default="./plots")
    args = parser.parse_args()
    plot(args.log, args.out)
