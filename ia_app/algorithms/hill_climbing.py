"""Hill Climbing (HC) TSP solver with random restarts.

Local search: starts from a random tour, iteratively applies 2-opt swaps
that improve cost, stops at local optimum. Restarts from new random tours
to escape local optima.
"""

import random
import time
from utils.tsp_utils import route_cost


def _two_opt_neighbours(route):
    """Generate all 2-opt neighbour routes (swap segments i..j).

    Args:
        route: Current tour as list of city indices.

    Yields:
        New route with one 2-opt swap applied.
    """
    n = len(route)
    for i in range(1, n - 1):
        for j in range(i + 1, n):
            new_route = route[:i] + route[i:j + 1][::-1] + route[j + 1:]
            yield new_route


def _steepest_ascent(route, matrix):
    """One pass of steepest-ascent HC: find and apply best 2-opt swap.

    Args:
        route: Current tour.
        matrix: Distance matrix.

    Returns:
        (best_route, best_cost, improved) tuple.
    """
    current_cost = route_cost(route, matrix)
    best_route = route
    best_cost = current_cost
    improved = False

    for neighbour in _two_opt_neighbours(route):
        c = route_cost(neighbour, matrix)
        if c < best_cost:
            best_cost = c
            best_route = neighbour
            improved = True

    return best_route, best_cost, improved


def solve(matrix, restarts: int = 20, seed: int = 42, animate: bool = True):
    """Hill Climbing with random restarts on TSP.

    Args:
        matrix: NxN distance matrix.
        restarts: Number of random restart attempts.
        seed: Random seed.
        animate: Yield intermediate states if True.

    Yields:
        dict with keys:
            'current_route': current tour
            'current_cost': current tour cost
            'best_route': best tour found across all restarts
            'best_cost': best cost found
            'restart': current restart index (0-based)
            'iteration': iteration within current restart
            'cost_history': list of costs in this restart
            'done': True on final yield
    """
    rng = random.Random(seed)
    n = len(matrix)
    best_global = {"route": None, "cost": float("inf")}
    start_time = time.perf_counter()

    for restart in range(restarts):
        # Random initial tour (city 0 always first)
        others = list(range(1, n))
        rng.shuffle(others)
        route = [0] + others
        cost = route_cost(route, matrix)
        cost_history = [cost]
        iteration = 0

        while True:
            route, cost, improved = _steepest_ascent(route, matrix)
            cost_history.append(cost)
            iteration += 1

            if animate and iteration % max(1, n // 5) == 0:
                yield {
                    "current_route": route[:],
                    "current_cost": cost,
                    "best_route": best_global["route"][:] if best_global["route"] else route[:],
                    "best_cost": best_global["cost"] if best_global["route"] else cost,
                    "restart": restart,
                    "iteration": iteration,
                    "cost_history": cost_history[:],
                    "elapsed": time.perf_counter() - start_time,
                    "done": False,
                }

            if not improved:
                break

        if cost < best_global["cost"]:
            best_global["cost"] = cost
            best_global["route"] = route[:]

        if animate:
            yield {
                "current_route": route[:],
                "current_cost": cost,
                "best_route": best_global["route"][:],
                "best_cost": best_global["cost"],
                "restart": restart,
                "iteration": iteration,
                "cost_history": cost_history[:],
                "elapsed": time.perf_counter() - start_time,
                "done": False,
            }

    elapsed = time.perf_counter() - start_time
    yield {
        "current_route": best_global["route"],
        "current_cost": best_global["cost"],
        "best_route": best_global["route"],
        "best_cost": best_global["cost"],
        "restart": restarts - 1,
        "iteration": 0,
        "cost_history": [],
        "elapsed": elapsed,
        "done": True,
    }


def solve_instant(matrix, restarts: int = 20, seed: int = 42):
    """Return final result without animation."""
    result = None
    for snap in solve(matrix, restarts, seed, animate=False):
        result = snap
    return result
