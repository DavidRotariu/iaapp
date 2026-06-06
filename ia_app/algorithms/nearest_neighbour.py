"""Nearest Neighbour (NN) greedy TSP heuristic.

Constructive greedy: builds tour by always visiting the nearest unvisited city.
Yields one edge at a time for step-by-step animation.
"""

import time
from utils.tsp_utils import route_cost


def solve(matrix, start: int = 0, animate: bool = True):
    """Run Nearest Neighbour from a given start city.

    Args:
        matrix: NxN distance matrix.
        start: Starting city index.
        animate: Yield intermediate states if True.

    Yields:
        dict with keys:
            'current_route': cities visited so far
            'edges': list of (from, to) edges drawn
            'current_city': city index currently at
            'best_cost': final tour cost (only on last yield)
            'done': True on final yield
    """
    n = len(matrix)
    visited = [False] * n
    route = [start]
    visited[start] = True
    edges = []
    current = start
    partial_cost = 0.0
    start_time = time.perf_counter()

    for step in range(n - 1):
        best_dist = float("inf")
        best_city = -1
        for city in range(n):
            if not visited[city] and matrix[current][city] < best_dist:
                best_dist = matrix[current][city]
                best_city = city

        edges.append((current, best_city))
        partial_cost += best_dist
        route.append(best_city)
        visited[best_city] = True
        current = best_city

        if animate:
            yield {
                "current_route": route[:],
                "edges": edges[:],
                "current_city": current,
                "partial_cost": partial_cost,
                "step": step + 1,
                "elapsed": time.perf_counter() - start_time,
                "done": False,
            }

    # Close tour
    return_cost = matrix[current][start]
    edges.append((current, start))
    total_cost = partial_cost + return_cost
    elapsed = time.perf_counter() - start_time

    yield {
        "current_route": route[:],
        "edges": edges[:],
        "current_city": start,
        "best_cost": total_cost,
        "partial_cost": total_cost,
        "step": n,
        "elapsed": elapsed,
        "done": True,
    }


def solve_multistart(matrix, animate: bool = False):
    """Run NN from every possible start city, return best.

    Args:
        matrix: NxN distance matrix.
        animate: Yield per-start snapshots if True.

    Yields / Returns:
        dict with best_route, best_cost, best_start, elapsed.
    """
    n = len(matrix)
    best = {"route": None, "cost": float("inf"), "start": 0}
    start_time = time.perf_counter()

    for start in range(n):
        result = None
        for snap in solve(matrix, start, animate=False):
            result = snap
        if result and result["best_cost"] < best["cost"]:
            best["cost"] = result["best_cost"]
            best["route"] = result["current_route"]
            best["start"] = start

        if animate:
            yield {
                "current_start": start,
                "best_route": best["route"],
                "best_cost": best["cost"],
                "elapsed": time.perf_counter() - start_time,
                "done": False,
            }

    yield {
        "best_route": best["route"],
        "best_cost": best["cost"],
        "best_start": best["start"],
        "elapsed": time.perf_counter() - start_time,
        "done": True,
    }


def solve_instant(matrix, start: int = 0):
    """Return final result dict without animation."""
    result = None
    for snap in solve(matrix, start, animate=False):
        result = snap
    return result
