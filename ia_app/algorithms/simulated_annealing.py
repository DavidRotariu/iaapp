"""Simulated Annealing (SA) TSP solver.

Uses Metropolis criterion: always accept improvements, accept deteriorations
with probability exp(-delta/T). Temperature decreases geometrically.
"""

import math
import random
import time
from utils.tsp_utils import route_cost


def _swap_neighbour(route, rng):
    """Random 2-opt swap neighbour.

    Args:
        route: Current tour list.
        rng: Random instance.

    Returns:
        New route with one random segment reversed.
    """
    n = len(route)
    i = rng.randint(1, n - 2)
    j = rng.randint(i + 1, n - 1)
    return route[:i] + route[i:j + 1][::-1] + route[j + 1:]


def acceptance_probability(delta, temperature):
    """Metropolis acceptance probability for a worsening move.

    Args:
        delta: Cost increase (positive = worse).
        temperature: Current temperature T > 0.

    Returns:
        Float in (0, 1).
    """
    return math.exp(-delta / temperature)


def solve(matrix, T_initial: float = 500.0, alpha: float = 0.995,
          max_iter: int = 50000, seed: int = 42, animate: bool = True,
          animate_every: int = 500):
    """Simulated Annealing for TSP.

    Args:
        matrix: NxN distance matrix.
        T_initial: Starting temperature.
        alpha: Cooling rate (0 < alpha < 1).
        max_iter: Maximum iterations.
        seed: Random seed.
        animate: Yield intermediate states if True.
        animate_every: Yield a snapshot every N iterations.

    Yields:
        dict with keys:
            'current_route': current tour
            'current_cost': current cost
            'best_route': best tour found
            'best_cost': best cost found
            'temperature': current temperature
            'iteration': current iteration
            'accepted_worse': count of accepted worsening moves
            'cost_history': sampled cost history list
            'temp_history': sampled temperature history list
            'done': True on final yield
    """
    rng = random.Random(seed)
    n = len(matrix)

    # Start from nearest-neighbour solution for better initial quality
    from algorithms.nearest_neighbour import solve_instant as nn_instant
    nn = nn_instant(matrix, start=0)
    current_route = nn["current_route"] if nn else list(range(n))
    current_cost = route_cost(current_route, matrix)

    best_route = current_route[:]
    best_cost = current_cost

    T = T_initial
    accepted_worse = 0
    cost_history = [current_cost]
    temp_history = [T]
    start_time = time.perf_counter()

    for iteration in range(1, max_iter + 1):
        neighbour = _swap_neighbour(current_route, rng)
        neighbour_cost = route_cost(neighbour, matrix)
        delta = neighbour_cost - current_cost

        if delta < 0:
            # Improvement — always accept
            current_route = neighbour
            current_cost = neighbour_cost
        else:
            # Deterioration — accept with Metropolis probability
            if rng.random() < acceptance_probability(delta, T):
                current_route = neighbour
                current_cost = neighbour_cost
                accepted_worse += 1

        if current_cost < best_cost:
            best_cost = current_cost
            best_route = current_route[:]

        T *= alpha

        if animate and iteration % animate_every == 0:
            cost_history.append(current_cost)
            temp_history.append(T)
            yield {
                "current_route": current_route[:],
                "current_cost": current_cost,
                "best_route": best_route[:],
                "best_cost": best_cost,
                "temperature": T,
                "iteration": iteration,
                "accepted_worse": accepted_worse,
                "cost_history": cost_history[:],
                "temp_history": temp_history[:],
                "elapsed": time.perf_counter() - start_time,
                "done": False,
            }

    elapsed = time.perf_counter() - start_time
    yield {
        "current_route": best_route[:],
        "current_cost": best_cost,
        "best_route": best_route[:],
        "best_cost": best_cost,
        "temperature": T,
        "iteration": max_iter,
        "accepted_worse": accepted_worse,
        "cost_history": cost_history,
        "temp_history": temp_history,
        "elapsed": elapsed,
        "done": True,
    }


def solve_instant(matrix, T_initial: float = 500.0, alpha: float = 0.995,
                  max_iter: int = 50000, seed: int = 42):
    """Return final result without animation."""
    result = None
    for snap in solve(matrix, T_initial, alpha, max_iter, seed, animate=False):
        result = snap
    return result
