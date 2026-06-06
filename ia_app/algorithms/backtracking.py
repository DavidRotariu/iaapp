"""Backtracking (BKT) exact TSP solver.

Yields intermediate states so the UI can animate progress.
Supports four stop modes: 'first', 'all', 'time', 'y_solutions'.
"""

import time
from utils.tsp_utils import route_cost


def solve(matrix, start: int = 0, mode: str = "all",
          time_limit: float = 30.0, y_solutions: int = 10,
          animate: bool = True):
    """Run backtracking TSP and yield progress snapshots.

    Args:
        matrix: NxN distance matrix (numpy array).
        start: Starting city index (fixed).
        mode: One of 'first' | 'all' | 'time' | 'y_solutions'.
        time_limit: Seconds limit (used when mode='time').
        y_solutions: Solution count limit (used when mode='y_solutions').
        animate: If True, yield partial states; if False, only yield final.

    Yields:
        dict with keys:
            'current_route': partial or full route list
            'best_route': best complete route found so far
            'best_cost': cost of best route
            'solutions_found': count of complete solutions examined
            'done': bool, True on final yield
    """
    n = len(matrix)
    best = {"route": None, "cost": float("inf")}
    state = {"solutions": 0, "done": False}
    start_time = time.perf_counter()

    def _backtrack(path, visited, current_cost):
        if state["done"]:
            return

        # Check stop conditions
        if mode == "time" and (time.perf_counter() - start_time) >= time_limit:
            state["done"] = True
            return
        if mode == "y_solutions" and state["solutions"] >= y_solutions:
            state["done"] = True
            return

        if len(path) == n:
            # Close the tour
            total = current_cost + matrix[path[-1]][start]
            state["solutions"] += 1
            if total < best["cost"]:
                best["cost"] = total
                best["route"] = path[:]
            if mode == "first":
                state["done"] = True
            return

        for city in range(n):
            if city in visited:
                continue
            new_cost = current_cost + matrix[path[-1]][city]
            # Branch and bound pruning
            if new_cost >= best["cost"]:
                continue
            path.append(city)
            visited.add(city)
            _backtrack(path, visited, new_cost)
            path.pop()
            visited.remove(city)

    # Use a generator wrapper so we can yield periodically
    # We run BKT in chunks and yield between them
    path = [start]
    visited = {start}

    def _backtrack_gen(path, visited, current_cost, depth):
        """Generator version that yields after each leaf."""
        if state["done"]:
            return

        if mode == "time" and (time.perf_counter() - start_time) >= time_limit:
            state["done"] = True
            return

        if mode == "y_solutions" and state["solutions"] >= y_solutions:
            state["done"] = True
            return

        if len(path) == n:
            total = current_cost + matrix[path[-1]][start]
            state["solutions"] += 1
            if total < best["cost"]:
                best["cost"] = total
                best["route"] = path[:]
            if mode == "first":
                state["done"] = True
            yield {
                "current_route": path[:],
                "best_route": best["route"][:] if best["route"] else [],
                "best_cost": best["cost"],
                "solutions_found": state["solutions"],
                "elapsed": time.perf_counter() - start_time,
                "done": False,
            }
            return

        for city in range(n):
            if city in visited:
                continue
            if state["done"]:
                return
            new_cost = current_cost + matrix[path[-1]][city]
            if new_cost >= best["cost"]:
                continue
            path.append(city)
            visited.add(city)
            yield from _backtrack_gen(path, visited, new_cost, depth + 1)
            path.pop()
            visited.remove(city)

    frame_counter = 0
    for snap in _backtrack_gen(path, visited, 0.0, 0):
        frame_counter += 1
        if animate and frame_counter % 20 == 0:
            yield snap
        if state["done"]:
            break

    elapsed = time.perf_counter() - start_time
    yield {
        "current_route": best["route"] if best["route"] else [],
        "best_route": best["route"] if best["route"] else [],
        "best_cost": best["cost"] if best["cost"] < float("inf") else 0,
        "solutions_found": state["solutions"],
        "elapsed": elapsed,
        "done": True,
    }


def solve_instant(matrix, start: int = 0, mode: str = "all",
                  time_limit: float = 30.0, y_solutions: int = 10):
    """Run BKT to completion and return final result dict.

    Convenience wrapper for benchmarks (no animation overhead).
    """
    result = None
    for snap in solve(matrix, start, mode, time_limit, y_solutions, animate=False):
        result = snap
    return result
