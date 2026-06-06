"""Genetic Algorithm (GA) TSP solver.

Population-based evolutionary approach:
- Selection: tournament selection
- Crossover: Order Crossover (OX1)
- Mutation: 2-opt swap
- Elitism: top k individuals always survive
"""

import random
import time
from utils.tsp_utils import route_cost


def _random_tour(n, start, rng):
    """Random tour starting at city `start`."""
    others = list(range(n))
    others.remove(start)
    rng.shuffle(others)
    return [start] + others


def _tournament_select(population, fitnesses, k, rng):
    """Tournament selection: pick best of k random individuals.

    Args:
        population: List of tours.
        fitnesses: Corresponding cost values (lower = better).
        k: Tournament size.
        rng: Random instance.

    Returns:
        Selected tour (list).
    """
    candidates = rng.sample(range(len(population)), k)
    best = min(candidates, key=lambda i: fitnesses[i])
    return population[best][:]


def _order_crossover(parent1, parent2, rng):
    """OX1 crossover: preserves relative order of cities from both parents.

    Args:
        parent1, parent2: Parent tours (lists starting with city 0).
        rng: Random instance.

    Returns:
        Child tour (list).
    """
    n = len(parent1)
    # Keep city 0 fixed, work on indices 1..n-1
    p1 = parent1[1:]
    p2 = parent2[1:]
    size = len(p1)

    a, b = sorted(rng.sample(range(size), 2))
    child = [None] * size
    child[a:b + 1] = p1[a:b + 1]
    segment = set(p1[a:b + 1])

    fill = [c for c in p2 if c not in segment]
    fi = 0
    for i in range(size):
        if child[i] is None:
            child[i] = fill[fi]
            fi += 1

    return [parent1[0]] + child


def _mutate(tour, mutation_rate, rng):
    """Random 2-opt swap mutation.

    Args:
        tour: Tour list.
        mutation_rate: Probability of applying mutation.
        rng: Random instance.

    Returns:
        Possibly mutated tour.
    """
    if rng.random() < mutation_rate:
        n = len(tour)
        i = rng.randint(1, n - 2)
        j = rng.randint(i + 1, n - 1)
        tour = tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]
    return tour


def solve(matrix, pop_size: int = 50, generations: int = 300,
          mutation_rate: float = 0.15, elitism_k: int = 5,
          tournament_k: int = 5, seed: int = 42, animate: bool = True,
          animate_every: int = 10):
    """Genetic Algorithm for TSP.

    Args:
        matrix: NxN distance matrix.
        pop_size: Number of individuals in population.
        generations: Number of generations to evolve.
        mutation_rate: Probability of mutating a child.
        elitism_k: How many best individuals survive unchanged.
        tournament_k: Tournament size for selection.
        seed: Random seed.
        animate: Yield intermediate states if True.
        animate_every: Yield snapshot every N generations.

    Yields:
        dict with keys:
            'best_route': best tour found so far
            'best_cost': best cost found so far
            'avg_cost': average population cost this generation
            'generation': current generation number
            'population_costs': list of all individual costs this generation
            'cost_history': [(generation, best_cost)] history
            'done': True on final yield
    """
    rng = random.Random(seed)
    n = len(matrix)
    start_time = time.perf_counter()

    # Initialize population
    population = [_random_tour(n, 0, rng) for _ in range(pop_size)]
    fitnesses = [route_cost(t, matrix) for t in population]

    best_idx = min(range(pop_size), key=lambda i: fitnesses[i])
    best_route = population[best_idx][:]
    best_cost = fitnesses[best_idx]
    cost_history = [(0, best_cost)]

    for gen in range(1, generations + 1):
        # Elitism: carry over top-k
        elite_indices = sorted(range(pop_size), key=lambda i: fitnesses[i])[:elitism_k]
        new_pop = [population[i][:] for i in elite_indices]

        # Fill rest with crossover + mutation
        while len(new_pop) < pop_size:
            p1 = _tournament_select(population, fitnesses, tournament_k, rng)
            p2 = _tournament_select(population, fitnesses, tournament_k, rng)
            child = _order_crossover(p1, p2, rng)
            child = _mutate(child, mutation_rate, rng)
            new_pop.append(child)

        population = new_pop
        fitnesses = [route_cost(t, matrix) for t in population]

        gen_best_idx = min(range(pop_size), key=lambda i: fitnesses[i])
        gen_best_cost = fitnesses[gen_best_idx]
        if gen_best_cost < best_cost:
            best_cost = gen_best_cost
            best_route = population[gen_best_idx][:]

        avg_cost = sum(fitnesses) / pop_size
        cost_history.append((gen, best_cost))

        if animate and gen % animate_every == 0:
            yield {
                "best_route": best_route[:],
                "best_cost": best_cost,
                "avg_cost": avg_cost,
                "generation": gen,
                "population_costs": fitnesses[:],
                "cost_history": cost_history[:],
                "elapsed": time.perf_counter() - start_time,
                "done": False,
            }

    elapsed = time.perf_counter() - start_time
    yield {
        "best_route": best_route[:],
        "best_cost": best_cost,
        "avg_cost": sum(fitnesses) / pop_size,
        "generation": generations,
        "population_costs": fitnesses[:],
        "cost_history": cost_history[:],
        "elapsed": elapsed,
        "done": True,
    }


def solve_instant(matrix, pop_size: int = 50, generations: int = 300,
                  mutation_rate: float = 0.15, seed: int = 42):
    """Return final result without animation."""
    result = None
    for snap in solve(matrix, pop_size, generations, mutation_rate,
                      seed=seed, animate=False):
        result = snap
    return result
