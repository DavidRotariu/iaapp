"""Matplotlib figure builders for TSP routes and performance charts."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


ALGO_COLORS = {
    "BKT": "#534AB7",
    "NN":  "#0F6E56",
    "HC":  "#854F0B",
    "SA":  "#993C1D",
    "GA":  "#993556",
}


def _base_fig(cities, title="", figsize=(6, 5)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor("#F8F8F6")
    fig.patch.set_facecolor("#F8F8F6")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.axis("off")
    xs = [c[0] for c in cities]
    ys = [c[1] for c in cities]
    ax.scatter(xs, ys, s=60, color="#378ADD", zorder=5, edgecolors="white", linewidths=1)
    return fig, ax


def draw_route(cities, route, title="", algo_key="NN",
               city_names=None, highlight_start=True, figsize=(6, 5)):
    """Draw a complete TSP route on a city map.

    Args:
        cities: List of (x, y) tuples.
        route: Ordered list of city indices.
        title: Plot title.
        algo_key: Algorithm name for colour coding.
        city_names: Optional list of city label strings.
        highlight_start: Whether to mark city 0 in gold.
        figsize: Matplotlib figure size.

    Returns:
        matplotlib Figure.
    """
    fig, ax = _base_fig(cities, title, figsize)
    color = ALGO_COLORS.get(algo_key, "#378ADD")

    if route:
        n = len(route)
        for i in range(n):
            a = cities[route[i]]
            b = cities[route[(i + 1) % n]]
            ax.plot([a[0], b[0]], [a[1], b[1]],
                    color=color, linewidth=1.8, alpha=0.75, zorder=2)

    if city_names:
        for idx, (x, y) in enumerate(cities):
            ax.annotate(city_names[idx], (x, y),
                        textcoords="offset points", xytext=(5, 5),
                        fontsize=7, color="#3d3d3a")

    if highlight_start and route:
        s = cities[route[0]]
        ax.scatter([s[0]], [s[1]], s=120, color="#EF9F27",
                   zorder=6, edgecolors="white", linewidths=1.5)

    for idx, (x, y) in enumerate(cities):
        ax.annotate(str(idx), (x, y), textcoords="offset points",
                    xytext=(4, 4), fontsize=6.5, color="#5F5E5A")

    plt.tight_layout()
    return fig


def draw_partial_route(cities, visited_edges, current_city=None,
                       title="", algo_key="NN", figsize=(6, 5)):
    """Draw a partially-built route (for step-by-step animation).

    Args:
        cities: List of (x, y) tuples.
        visited_edges: List of (from_idx, to_idx) pairs already traversed.
        current_city: Index of current position (highlighted).
        title: Plot title.
        algo_key: Algorithm name.
        figsize: Figure size.

    Returns:
        matplotlib Figure.
    """
    fig, ax = _base_fig(cities, title, figsize)
    color = ALGO_COLORS.get(algo_key, "#378ADD")

    for a_idx, b_idx in visited_edges:
        a = cities[a_idx]
        b = cities[b_idx]
        ax.plot([a[0], b[0]], [a[1], b[1]],
                color=color, linewidth=1.8, alpha=0.75, zorder=2)

    if current_city is not None:
        cx, cy = cities[current_city]
        ax.scatter([cx], [cy], s=140, color="#EF9F27",
                   zorder=7, edgecolors="white", linewidths=1.5)

    for idx, (x, y) in enumerate(cities):
        ax.annotate(str(idx), (x, y), textcoords="offset points",
                    xytext=(4, 4), fontsize=6.5, color="#5F5E5A")

    plt.tight_layout()
    return fig


def draw_convergence(history, algo_key="HC", title="Cost over iterations"):
    """Line chart of cost vs iteration.

    Args:
        history: List of (iteration, cost) or just list of costs.
        algo_key: Algorithm name.
        title: Chart title.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.set_facecolor("#F8F8F6")
    fig.patch.set_facecolor("#F8F8F6")
    color = ALGO_COLORS.get(algo_key, "#378ADD")

    if history and isinstance(history[0], (list, tuple)):
        xs = [h[0] for h in history]
        ys = [h[1] for h in history]
    else:
        xs = list(range(len(history)))
        ys = history

    ax.plot(xs, ys, color=color, linewidth=1.5, alpha=0.9)
    ax.fill_between(xs, ys, alpha=0.08, color=color)
    ax.set_xlabel("Iteration", fontsize=10)
    ax.set_ylabel("Route cost", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.25, color="#D3D1C7")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def draw_race_comparison(results, cities):
    """Side-by-side mini route maps for all algorithms.

    Args:
        results: Dict {algo_key: (route, cost, time_s)}.
        cities: List of (x, y) tuples.

    Returns:
        matplotlib Figure.
    """
    algos = list(results.keys())
    n = len(algos)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.2))
    fig.patch.set_facecolor("#F8F8F6")

    for ax, key in zip(axes, algos):
        route, cost, elapsed = results[key]
        color = ALGO_COLORS.get(key, "#378ADD")
        ax.set_facecolor("#F8F8F6")
        ax.set_xlim(-2, 102)
        ax.set_ylim(-2, 102)
        ax.axis("off")
        ax.set_title(f"{key}\n{cost:.1f} | {elapsed:.2f}s",
                     fontsize=9, fontweight="bold", color=color)

        xs = [c[0] for c in cities]
        ys = [c[1] for c in cities]
        ax.scatter(xs, ys, s=30, color="#378ADD", zorder=5,
                   edgecolors="white", linewidths=0.5)

        if route:
            r = list(route)
            for i in range(len(r)):
                a = cities[r[i]]
                b = cities[r[(i + 1) % len(r)]]
                ax.plot([a[0], b[0]], [a[1], b[1]],
                        color=color, linewidth=1.2, alpha=0.8, zorder=2)

    plt.tight_layout()
    return fig


def draw_performance_chart(bt_data, nn_data, hc_data, sa_data, ga_data):
    """Dual subplot runtime comparison (linear + log scale).

    Args:
        Each *_data: List of (n, time_s) tuples. Pass empty list if not available.

    Returns:
        matplotlib Figure.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    fig.patch.set_facecolor("#F8F8F6")

    datasets = [
        ("BKT", bt_data),
        ("NN",  nn_data),
        ("HC",  hc_data),
        ("SA",  sa_data),
        ("GA",  ga_data),
    ]

    for key, data in datasets:
        if not data:
            continue
        color = ALGO_COLORS[key]
        xs = [d[0] for d in data]
        ys = [d[1] for d in data]
        for ax in (ax1, ax2):
            ax.plot(xs, ys, marker="o", markersize=4, linewidth=1.8,
                    color=color, label=key, alpha=0.9)

    for ax, scale, title in [
        (ax1, "linear", "Runtime vs N  (linear scale)"),
        (ax2, "log",    "Runtime vs N  (log scale)"),
    ]:
        ax.set_facecolor("#F8F8F6")
        ax.set_xlabel("N (cities)", fontsize=10)
        ax.set_ylabel("Time (s)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_yscale(scale)
        ax.grid(True, alpha=0.25, color="#D3D1C7")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8)

    plt.tight_layout()
    return fig


def draw_gap_chart(gap_data):
    """Bar chart of gap% from optimal for each algorithm.

    Args:
        gap_data: Dict {algo_key: [(n, gap_pct), ...]}.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_facecolor("#F8F8F6")
    fig.patch.set_facecolor("#F8F8F6")

    all_ns = sorted({d[0] for vals in gap_data.values() for d in vals})
    x = np.arange(len(all_ns))
    width = 0.18
    algos = [k for k in gap_data if gap_data[k]]
    offsets = np.linspace(-(len(algos)-1)/2, (len(algos)-1)/2, len(algos)) * width

    for algo, offset in zip(algos, offsets):
        gaps = {d[0]: d[1] for d in gap_data[algo]}
        ys = [gaps.get(n, 0) for n in all_ns]
        ax.bar(x + offset, ys, width, label=algo,
               color=ALGO_COLORS.get(algo, "#888"), alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in all_ns])
    ax.set_xlabel("N (cities)", fontsize=10)
    ax.set_ylabel("Gap from optimal (%)", fontsize=10)
    ax.set_title("Solution quality gap vs BKT optimal", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.25, color="#D3D1C7")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig
