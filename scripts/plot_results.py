from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import REPORTS_DIR


def _compute_pareto_frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Compute Pareto frontier minimizing x (p95 latency) and maximizing y (nDCG@10)."""
    sorted_pts = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier: list[tuple[float, float]] = []
    best_y = float("-inf")
    for x, y in sorted_pts:
        if y > best_y:
            frontier.append((x, y))
            best_y = y
    return frontier


def _backend_group(row: dict[str, Any]) -> str:
    note = str(row.get("backend_note", row.get("backend", "")))
    if "sqlite" in note:
        return "SQLite FTS5"
    if "fallback" in note:
        return "PyTorch (mxbai fallback)"
    if "onnx" in note:
        return "ONNX INT8"
    return "PyTorch"


def plot_pareto(
    eval_results_path: Path = REPORTS_DIR / "eval_results.json",
    output_path: Path = REPORTS_DIR / "pareto.png",
) -> Path:
    """Plot p95 Latency (ms) vs nDCG@10 comparing PyTorch vs ONNX INT8."""
    with eval_results_path.open("r", encoding="utf-8") as f:
        eval_data: dict[str, Any] = json.load(f)

    summary: list[dict[str, Any]] = eval_data["summary"]
    xs = [float(row["p95_latency_ms"]) for row in summary]
    ys = [float(row["ndcg_10"]) for row in summary]
    labels = [str(row["config"]) for row in summary]
    by_name = {row["config"]: row for row in summary}

    fig, ax = plt.subplots(figsize=(10, 6), dpi=160)

    min_x = min(x for x in xs if x > 0)
    max_x = max(xs)
    use_log = (max_x / min_x) >= 10.0
    if use_log:
        ax.set_xscale("log")

    # Pareto frontier line
    frontier = _compute_pareto_frontier(list(zip(xs, ys, strict=True)))
    if len(frontier) >= 2:
        fx, fy = zip(*frontier, strict=True)
        ax.plot(
            fx,
            fy,
            linestyle="--",
            color="#374151",
            linewidth=1.5,
            label="Pareto frontier",
            zorder=2,
        )

    # PyTorch -> ONNX INT8 shift arrows for matched pairs
    for pt_name, onnx_name in [
        ("dense", "dense_onnx"),
        ("hybrid", "hybrid_onnx"),
        ("hybrid_rerank_10", "hybrid_rerank_minilm_onnx_10"),
    ]:
        if pt_name in by_name and onnx_name in by_name:
            ax.annotate(
                "",
                xy=(by_name[onnx_name]["p95_latency_ms"], by_name[onnx_name]["ndcg_10"]),
                xytext=(by_name[pt_name]["p95_latency_ms"], by_name[pt_name]["ndcg_10"]),
                arrowprops={
                    "arrowstyle": "->",
                    "color": "#059669",
                    "lw": 1.3,
                    "linestyle": ":",
                    "shrinkA": 6,
                    "shrinkB": 6,
                },
                zorder=3,
            )

    style_map = {
        "SQLite FTS5": {"color": "#4b5563", "marker": "s"},
        "PyTorch": {"color": "#2563eb", "marker": "o"},
        "ONNX INT8": {"color": "#059669", "marker": "D"},
        "PyTorch (mxbai fallback)": {"color": "#ea580c", "marker": "^"},
    }
    plotted_groups: set[str] = set()
    for row in summary:
        grp = _backend_group(row)
        st = style_map[grp]
        lbl = grp if grp not in plotted_groups else None
        plotted_groups.add(grp)
        ax.scatter(
            [float(row["p95_latency_ms"])],
            [float(row["ndcg_10"])],
            s=80,
            color=st["color"],
            marker=st["marker"],
            edgecolors="white",
            linewidth=1.1,
            label=lbl,
            zorder=4,
        )

    # Custom tuned offsets to guarantee zero label overlap
    custom_offsets: dict[str, tuple[int, int]] = {
        "lexical": (10, 8),
        "dense_onnx": (-6, 22),
        "hybrid_tuned_onnx": (-12, 22),
        "hybrid_onnx": (10, -24),
        "dense": (10, -18),
        "hybrid": (12, 10),
        "hybrid_rerank_minilm_onnx_10": (-14, -22),
        "hybrid_rerank_10": (-14, 18),
        "hybrid_rerank_mxbai_10": (12, 14),
        "hybrid_rerank_mxbai_25": (-16, -16),
    }

    fallback_offsets = [(8, 12), (8, -16), (-10, 14), (-10, -16)]
    for idx, (x, y, name) in enumerate(zip(xs, ys, labels, strict=True)):
        dx, dy = custom_offsets.get(name, fallback_offsets[idx % len(fallback_offsets)])
        ha = "right" if dx < 0 else "left"
        ax.annotate(
            f"{name}\n({y:.4f}, {x:.1f} ms)",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            ha=ha,
            va="center",
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#d1d5db", "alpha": 0.92},
            arrowprops={"arrowstyle": "-", "color": "#9ca3af", "lw": 0.8},
            zorder=5,
        )

    y_min, y_max = min(ys), max(ys)
    y_pad = max((y_max - y_min) * 0.25, 0.015)
    ax.set_ylim(max(0.0, y_min - y_pad), min(1.0, y_max + y_pad))

    if use_log:
        ax.set_xlim(min_x * 0.55, max_x * 1.8)
    else:
        x_pad = max((max_x - min_x) * 0.15, 1.0)
        ax.set_xlim(max(0.0, min_x - x_pad), max_x + x_pad)

    ax.set_xlabel("p95 Latency (ms)" + (" [log scale]" if use_log else ""))
    ax.set_ylabel("nDCG@10")
    ax.set_title("BEIR SciFact: PyTorch vs. ONNX INT8 — Quality (nDCG@10) vs. Tail Latency (p95)")
    ax.grid(True, which="major", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.95)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def main() -> None:
    out = plot_pareto()
    print(f"Saved Pareto plot to {out.resolve()}")


if __name__ == "__main__":
    main()
