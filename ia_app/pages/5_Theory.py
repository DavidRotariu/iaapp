"""Page 5 — Theory Reference.

Algorithm cards with pseudocode and complexity comparison table.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st

st.set_page_config(page_title="Theory", page_icon="📚", layout="wide")
st.title("📚 Theory Reference")
st.markdown("Algorithm reference cards based on labs 3–6.")

# ── Complexity table ───────────────────────────────────────────────────────────
st.subheader("Algorithm comparison")
st.markdown("""
| Algorithm | Type | Time complexity | Space | Optimal? | Notes |
|---|---|---|---|---|---|
| **BKT** | Systematic exhaustive | O((N−1)!) | O(N) | ✅ Yes | With B&B pruning |
| **NN** | Constructive greedy | O(N²) | O(N) | ❌ No | ~20–25% above optimal |
| **HC** | Local search | O(k·N²) per restart | O(1) | ❌ No | k = restarts |
| **SA** | Probabilistic local | O(max\_iter) | O(1) | ❌ Probabilistic | Escapes local optima |
| **GA** | Evolutionary | O(gen·pop·N²) | O(pop·N) | ❌ Probabilistic | Population-based |
""")

# ── Algorithm cards ────────────────────────────────────────────────────────────
st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs(["BKT", "NN", "HC", "SA", "GA"])

with tab1:
    st.subheader("Backtracking (BKT)")
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("""
**Classification:** Systematic exhaustive search

**How it works:**  
Recursively builds all possible tours from a fixed start city.
Uses branch-and-bound pruning: abandons any partial path whose
current cost already exceeds the best complete tour found so far.

**Stop modes:**
- `first` — return the first complete tour found
- `all` — explore everything, return optimal
- `time` — best tour found within a time limit
- `y_solutions` — best of first Y complete tours

**Key property:** Guarantees the global optimum when mode = `all`.
        """)
    with col2:
        st.code("""
BACKTRACKING(matrix, n, start):
    path = [start]
    visited = {start}
    best_cost = ∞
    best_route = None

    RECURSE(path, visited, cost):
        if len(path) == n:
            total = cost + matrix[path[-1]][start]
            if total < best_cost:
                best_cost = total
                best_route = copy(path)
            return
        for city in 0..n-1:
            if city not in visited:
                new_cost = cost + matrix[path[-1]][city]
                if new_cost < best_cost:  # pruning
                    path.append(city)
                    visited.add(city)
                    RECURSE(path, visited, new_cost)
                    path.pop()
                    visited.remove(city)

    RECURSE(path, visited, 0)
    return best_route, best_cost
        """, language="python")

with tab2:
    st.subheader("Nearest Neighbour (NN)")
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("""
**Classification:** Constructive greedy (informed heuristic)

**How it works:**  
Builds the tour step by step. From the current city, always move
to the nearest unvisited city. When all cities are visited, return
to start.

**Variants:**
- Single start (city 0)
- Multi-start (try every city as start, keep best)
- Time-limited multi-start

**Key property:** O(N²) — extremely fast.  
Typically 15–25% above the optimal tour on random instances.
        """)
    with col2:
        st.code("""
NEAREST_NEIGHBOUR(matrix, n, start):
    visited = {start}
    route = [start]
    current = start
    cost = 0

    repeat n-1 times:
        best_dist = ∞
        best_city = -1
        for city in 0..n-1:
            if city not in visited:
                if matrix[current][city] < best_dist:
                    best_dist = matrix[current][city]
                    best_city = city
        cost += best_dist
        route.append(best_city)
        visited.add(best_city)
        current = best_city

    cost += matrix[current][start]  # close tour
    return route, cost
        """, language="python")

with tab3:
    st.subheader("Hill Climbing (HC)")
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("""
**Classification:** Local search (informed)

**How it works:**  
Starts from a random complete tour. Evaluates all 2-opt
neighbours (reverse a segment) and moves to the best one.
Stops when no neighbour improves the cost (local optimum).

**2-opt neighbour:** reverse the sub-tour between cities i and j,
generating O(N²) neighbours per iteration.

**Random restarts:** run HC multiple times from different random
starting tours, keep the best result across all runs.

**Key property:** O(1) space. Fast convergence but trapped by
local optima — restarts help escape them.
        """)
    with col2:
        st.code("""
HILL_CLIMBING(matrix, restarts):
    best_route = None
    best_cost = ∞

    for r in 1..restarts:
        route = random_tour()
        cost = tour_cost(route)

        improved = True
        while improved:
            improved = False
            for i in 1..n-1:
                for j in i+1..n-1:
                    neighbour = 2opt_swap(route, i, j)
                    if tour_cost(neighbour) < cost:
                        route = neighbour
                        cost = tour_cost(neighbour)
                        improved = True

        if cost < best_cost:
            best_cost = cost
            best_route = route

    return best_route, best_cost
        """, language="python")

with tab4:
    st.subheader("Simulated Annealing (SA)")
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("""
**Classification:** Probabilistic local search (Monte Carlo)

**How it works:**  
Extends HC with the **Metropolis criterion**: worsening moves
are accepted with probability exp(−Δ/T), where T is the current
temperature. T decreases geometrically each iteration (α · T).

**Cooling schedule:** T(t+1) = α · T(t), where α ∈ (0,1).

**Key insight:**
- High T → explore freely (accept almost anything)
- Low T → converge like HC (accept almost nothing bad)

**Key property:** Can escape local optima. Quality depends
strongly on T₀, α, and max_iter.
        """)
    with col2:
        st.code("""
SIMULATED_ANNEALING(matrix, T0, alpha, max_iter):
    route = nearest_neighbour(matrix)  # warm start
    cost = tour_cost(route)
    best_route, best_cost = route, cost
    T = T0

    for iteration in 1..max_iter:
        neighbour = random_2opt_swap(route)
        delta = tour_cost(neighbour) - cost

        if delta < 0:
            route = neighbour    # improvement
            cost += delta
        else:
            P = exp(-delta / T)
            if random() < P:    # Metropolis
                route = neighbour
                cost += delta

        if cost < best_cost:
            best_cost = cost
            best_route = copy(route)

        T = T * alpha

    return best_route, best_cost
        """, language="python")

with tab5:
    st.subheader("Genetic Algorithm (GA)")
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("""
**Classification:** Evolutionary / population-based metaheuristic

**How it works:**  
Maintains a population of candidate tours. Each generation:

1. **Selection:** Tournament — pick best of k random individuals
2. **Crossover (OX1):** Copy a segment from parent 1; fill remaining
   cities in the order they appear in parent 2
3. **Mutation:** Random 2-opt swap with probability p_mut
4. **Elitism:** Top-k individuals always survive unchanged

**Key parameters:**
- Population size: more diversity vs slower per-generation
- Generations: more time to evolve
- Mutation rate: too low = premature convergence; too high = random search
- Elitism: ensures best is never lost

**Key property:** Explores many regions of the search space simultaneously.
        """)
    with col2:
        st.code("""
GENETIC_ALGORITHM(matrix, pop_size, generations,
                  mut_rate, elite_k):
    population = [random_tour() for _ in range(pop_size)]
    best = min(population, key=tour_cost)

    for gen in 1..generations:
        new_pop = top_k(population, elite_k)  # elitism

        while len(new_pop) < pop_size:
            p1 = tournament_select(population)
            p2 = tournament_select(population)
            child = OX1_crossover(p1, p2)
            if random() < mut_rate:
                child = 2opt_swap(child)
            new_pop.append(child)

        population = new_pop
        gen_best = min(population, key=tour_cost)
        if tour_cost(gen_best) < tour_cost(best):
            best = gen_best

    return best, tour_cost(best)
        """, language="python")

# ── Key formulas ───────────────────────────────────────────────────────────────
st.divider()
st.subheader("Key formulas")
fc1, fc2 = st.columns(2)

with fc1:
    st.markdown("**Metropolis acceptance probability (SA)**")
    st.latex(r"P = e^{\,\Delta f \,/\, T}")
    st.markdown("where Δf = f(neighbour) − f(current) < 0, T = temperature")

    st.markdown("**Geometric cooling schedule (SA)**")
    st.latex(r"T_{t+1} = \alpha \cdot T_t, \quad \alpha \in (0, 1)")

with fc2:
    st.markdown("**Gap from optimal (quality metric)**")
    st.latex(r"\text{gap\%} = \frac{cost_{heuristic} - cost_{BKT}}{cost_{BKT}} \times 100")

    st.markdown("**Tour cost**")
    st.latex(r"C(\pi) = \sum_{i=0}^{N-1} d(\pi_i,\, \pi_{(i+1)\bmod N})")
