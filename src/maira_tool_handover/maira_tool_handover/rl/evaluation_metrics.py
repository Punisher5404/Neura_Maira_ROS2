from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path

import numpy as np

from maira_tool_handover.rl.rl_config import save_json


def safe_mean(values):
    return float(statistics.fmean(values)) if values else 0.0


def compute_safety_score(row):
    score = 100.0
    score -= 20.0 * float(row.get("dropped_count", 0.0))
    score -= 15.0 * float(row.get("order_violation_count", 0.0))
    score -= 10.0 * float(row.get("blocked_count", 0.0))
    score -= 5.0 * float(row.get("smoothness", 0.0))
    score -= 4.0 * float(row.get("force_proxy", 0.0))
    return max(0.0, score)


def summarize_rows(rows):
    if not rows:
        return {}
    summary = {}
    numeric_keys = [
        "completion_rate",
        "average_reward",
        "joint_cost",
        "joint_cost_squared",
        "makespan",
        "path_length",
        "task_completion_time",
        "average_time_per_object",
        "force_proxy",
        "peak_force_proxy",
        "average_force_proxy",
        "sequencing_accuracy",
        "tracking_error",
        "smoothness",
        "latency_ms",
        "retry_count",
        "reward_efficiency_per_second",
        "reward_efficiency_per_meter",
        "reward_efficiency_per_joint_cost",
        "ambiguity_success_rate",
        "order_violation_count",
        "success_rate",
    ]
    for key in numeric_keys:
        summary[key] = safe_mean([float(row.get(key, 0.0)) for row in rows])
    summary["episode_count"] = len(rows)
    summary["safety_score"] = safe_mean([compute_safety_score(row) for row in rows])
    return summary


def make_episode_row(policy_name, episode_index, metrics):
    row = {"policy_name": policy_name, "episode_index": episode_index}
    row.update(metrics)
    row["safety_score"] = compute_safety_score(row)
    return row


def write_episode_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_json(path: Path, payload):
    save_json(path, payload)


def write_report_txt(path: Path, sections):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for title, lines in sections:
            handle.write(f"{title}\n")
            handle.write("=" * len(title))
            handle.write("\n")
            for line in lines:
                handle.write(f"{line}\n")
            handle.write("\n")


def maybe_plot(path: Path, policy_summaries):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False
    path.mkdir(parents=True, exist_ok=True)
    metrics = ["completion_rate", "average_reward", "joint_cost", "makespan", "path_length", "latency_ms", "safety_score"]
    names = list(policy_summaries.keys())
    for metric in metrics:
        plt.figure(figsize=(10, 4))
        values = [policy_summaries[name].get(metric, 0.0) for name in names]
        plt.bar(names, values)
        plt.xticks(rotation=35, ha="right")
        plt.ylabel(metric)
        plt.tight_layout()
        plt.savefig(path / f"{metric}.png")
        plt.close()
    return True


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |")
    return "\n".join(lines)

