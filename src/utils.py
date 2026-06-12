"""Utility functions for logging, tables, and figures."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def values_to_dataframe(values, prefix="s"):
    rows = []
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            rows.append({"state": f"{prefix}{i},{j}", "row": i, "column": j, "value": round(float(values[i,j]), 3)})
    return pd.DataFrame(rows)

def write_log(log_path, *log_groups):
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        for group in log_groups:
            for line in group:
                f.write(str(line) + "\n")
            f.write("\n")

def save_grid_figure(values, policy, path, title):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(values, alpha=0.15)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i,j]:.2f}\n{policy[i,j]}", ha="center", va="center", fontsize=10)
    ax.set_xticks(range(values.shape[1]))
    ax.set_yticks(range(values.shape[0]))
    ax.set_title(title)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return str(path)
