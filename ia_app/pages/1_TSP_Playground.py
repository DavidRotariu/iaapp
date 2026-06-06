"""Page 1 — TSP Playground.

Interactive step-by-step visualisation of all five TSP algorithms.
"""

import time
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

from utils.tsp_utils import (
    generate_random_cities, get_romanian_cities,
    build_distance_matrix, route_cost,
)
from utils.plot_utils import draw_route, draw_partial_route, draw_convergence, ALGO_COLORS
import algorithms.backtracking as bkt
import algorithms.nearest_neighbour as nn
import algorithms.hill_climbing as hc
import algorithms.simulated_annealing as sa
import algorithms.genetic_algorithm as ga

st.set_page_config(page_title="TSP Playground", page_icon="🗺", layout="wide")
st.title("🗺 TSP Playground")
st.markdown("Configure an algorithm, generate cities, and watch it solve the Travelling Salesman Problem live.")

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    algo = st.selectbox(
        "Algorithm",
        ["BKT — Backtracking", "NN — Nearest Neighbour",
         "HC — Hill Climbing", "SA — Simulated Annealing",
         "GA — Genetic Algorithm"],
    )
    algo_key = algo.split(" — ")[0]

    st.divider()
    city_mode = st.radio("City set", ["Random cities", "Romanian cities"])

    if city_mode == "Random cities":
        n_cities = st.slider("Number of cities", 5, 30,
                             8 if algo_key == "BKT" else 15)
        seed = st.number_input("Random seed", 0, 9999, 42)
        city_names = None
        cities = generate_random_cities(n_cities, int(seed))
    else:
        n_ro = st.slider("Romanian cities", 5, 20, 15)
        city_names, cities = get_romanian_cities(n_ro)
        n_cities = len(cities)

    matrix = build_distance_matrix(cities)

    st.divider()
    st.subheader("Algorithm parameters")

    if algo_key == "BKT":
        bkt_mode = st.selectbox("Stop mode",
                                ["all (optimal)", "first", "y_solutions", "time"])
        bkt_mode_map = {"all (optimal)": "all", "first": "first",
                        "y_solutions": "y_solutions", "time": "time"}
        bkt_time = st.slider("Time limit (s)", 1, 60, 10) if "time" in bkt_mode else 30
        bkt_y = st.slider("Max solutions (y)", 1, 100, 10) if "y_solutions" in bkt_mode else 10
        if n_cities > 13:
            st.warning("BKT is exponential — keep N ≤ 13 for reasonable speed.")

    elif algo_key == "NN":
        nn_start = st.slider("Start city", 0, n_cities - 1, 0)
        nn_multi = st.checkbox("Multi-start (try all starts)", value=False)

    elif algo_key == "HC":
        hc_restarts = st.slider("Random restarts", 1, 100, 20)
        hc_seed = st.number_input("HC seed", 0, 9999, 42)

    elif algo_key == "SA":
        sa_T = st.slider("Initial temperature T₀", 10.0, 2000.0, 500.0, step=10.0)
        sa_alpha = st.slider("Cooling rate α", 0.90, 0.9999, 0.995, step=0.001, format="%.4f")
        sa_iter = st.select_slider("Max iterations", [5000, 10000, 25000, 50000, 100000], 25000)

    elif algo_key == "GA":
        ga_pop = st.slider("Population size", 10, 200, 50)
        ga_gens = st.slider("Generations", 50, 1000, 200)
        ga_mut = st.slider("Mutation rate", 0.01, 0.50, 0.15, step=0.01)
        ga_elite = st.slider("Elitism (top-k)", 1, 10, 5)

    st.divider()
    anim_speed = st.slider("Animation speed (s/frame)", 0.0, 0.5, 0.05, step=0.01)
    show_anim = st.checkbox("Enable animation", value=True)

# ── Layout ────────────────────────────────────────────────────────────────────
col_map, col_info = st.columns([3, 2])

with col_map:
    st.subheader("City map")
    map_placeholder = st.empty()

with col_info:
    st.subheader("Live stats")
    metric_cost = st.empty()
    metric_time = st.empty()
    metric_extra = st.empty()
    st.divider()
    st.subheader("Cost convergence")
    chart_placeholder = st.empty()

# Show initial city map
def show_initial():
    fig = draw_route(cities, [], title="Cities (no route yet)",
                     algo_key=algo_key, city_names=city_names)
    map_placeholder.pyplot(fig)
    plt.close(fig)

show_initial()

# ── Run button ────────────────────────────────────────────────────────────────
run_col, clear_col, export_col = st.columns([2, 1, 1])
with run_col:
    run_btn = st.button(f"▶ Run {algo_key}", type="primary", use_container_width=True)
with clear_col:
    if st.button("↺ Reset", use_container_width=True):
        show_initial()
        st.stop()
with export_col:
    import io as _io
    _buf = _io.StringIO()
    for _row in matrix:
        _buf.write(" ".join(f"{v:.4f}" for v in _row) + "\n")
    st.download_button("⬇️ matrix.txt", data=_buf.getvalue(),
                       file_name="matrix.txt", mime="text/plain",
                       use_container_width=True)

if not run_btn:
    st.stop()

# ── Execute selected algorithm ────────────────────────────────────────────────
color = ALGO_COLORS.get(algo_key, "#378ADD")
cost_history = []
start_wall = time.perf_counter()

progress_bar = st.progress(0, text="Running…")

if algo_key == "BKT":
    mode_str = bkt_mode_map[bkt_mode]
    total_steps_est = min(100, n_cities * 10)
    step = 0
    for snap in bkt.solve(matrix, mode=mode_str, time_limit=bkt_time,
                          y_solutions=bkt_y, animate=show_anim):
        route = snap["best_route"]
        cost = snap["best_cost"]
        sols = snap["solutions_found"]
        elapsed = snap["elapsed"]

        if cost < float("inf"):
            cost_history.append(cost)

        if show_anim or snap["done"]:
            fig = draw_route(cities, route,
                             title=f"BKT — best so far: {cost:.1f}",
                             algo_key="BKT", city_names=city_names)
            map_placeholder.pyplot(fig)
            plt.close(fig)

        metric_cost.metric("Best cost", f"{cost:.2f}" if cost < 1e9 else "—")
        metric_time.metric("Elapsed", f"{elapsed:.2f}s")
        metric_extra.metric("Solutions found", sols)
        step = min(step + 1, total_steps_est)
        progress_bar.progress(min(step / total_steps_est, 1.0))

        if snap["done"]:
            break
        if show_anim:
            time.sleep(anim_speed)

elif algo_key == "NN":
    if nn_multi:
        gen = nn.solve_multistart(matrix, animate=show_anim)
    else:
        gen = nn.solve(matrix, start=nn_start, animate=show_anim)

    total_steps = n_cities
    for snap in gen:
        route = snap.get("current_route", snap.get("best_route", []))
        edges = snap.get("edges", [])
        cost = snap.get("partial_cost", snap.get("best_cost", 0))
        elapsed = snap.get("elapsed", 0)
        step_n = snap.get("step", n_cities)

        cost_history.append(cost)

        if show_anim or snap["done"]:
            current_city = snap.get("current_city")
            if snap["done"]:
                fig = draw_route(cities, route,
                                 title=f"NN — tour cost: {cost:.1f}",
                                 algo_key="NN", city_names=city_names)
            else:
                fig = draw_partial_route(cities, edges, current_city,
                                         title=f"NN — step {step_n}/{n_cities}",
                                         algo_key="NN")
            map_placeholder.pyplot(fig)
            plt.close(fig)

        metric_cost.metric("Tour cost", f"{cost:.2f}")
        metric_time.metric("Elapsed", f"{elapsed:.4f}s")
        metric_extra.metric("Step", f"{step_n} / {n_cities}")
        progress_bar.progress(min(step_n / total_steps, 1.0))

        if snap["done"]:
            break
        if show_anim:
            time.sleep(anim_speed)

elif algo_key == "HC":
    total_restarts = int(hc_restarts)
    for snap in hc.solve(matrix, restarts=total_restarts,
                         seed=int(hc_seed), animate=show_anim):
        route = snap["best_route"]
        cost = snap["best_cost"]
        restart = snap["restart"]
        elapsed = snap["elapsed"]

        if snap["cost_history"]:
            cost_history.extend(snap["cost_history"])

        if show_anim or snap["done"]:
            fig = draw_route(cities, route,
                             title=f"HC — restart {restart+1}/{total_restarts} | best: {cost:.1f}",
                             algo_key="HC", city_names=city_names)
            map_placeholder.pyplot(fig)
            plt.close(fig)

            if len(cost_history) > 1:
                fig2 = draw_convergence(cost_history, "HC", "HC cost history")
                chart_placeholder.pyplot(fig2)
                plt.close(fig2)

        metric_cost.metric("Best cost", f"{cost:.2f}")
        metric_time.metric("Elapsed", f"{elapsed:.2f}s")
        metric_extra.metric("Restart", f"{restart+1} / {total_restarts}")
        progress_bar.progress(min((restart + 1) / total_restarts, 1.0))

        if snap["done"]:
            break
        if show_anim:
            time.sleep(anim_speed)

elif algo_key == "SA":
    for snap in sa.solve(matrix, T_initial=sa_T, alpha=sa_alpha,
                         max_iter=int(sa_iter), animate=show_anim,
                         animate_every=max(1, int(sa_iter) // 80)):
        route = snap["best_route"]
        cost = snap["best_cost"]
        temp = snap["temperature"]
        iteration = snap["iteration"]
        elapsed = snap["elapsed"]

        cost_history = snap["cost_history"]

        if show_anim or snap["done"]:
            fig = draw_route(cities, route,
                             title=f"SA — T={temp:.1f} | best: {cost:.1f}",
                             algo_key="SA", city_names=city_names)
            map_placeholder.pyplot(fig)
            plt.close(fig)

            if len(cost_history) > 1:
                fig2 = draw_convergence(cost_history, "SA", "SA cost history")
                chart_placeholder.pyplot(fig2)
                plt.close(fig2)

        metric_cost.metric("Best cost", f"{cost:.2f}")
        metric_time.metric("Elapsed", f"{elapsed:.2f}s")
        metric_extra.metric("Temperature", f"{temp:.2f}")
        progress_bar.progress(min(iteration / int(sa_iter), 1.0))

        if snap["done"]:
            break
        if show_anim:
            time.sleep(anim_speed)

elif algo_key == "GA":
    for snap in ga.solve(matrix, pop_size=ga_pop, generations=ga_gens,
                         mutation_rate=ga_mut, elitism_k=ga_elite,
                         animate=show_anim,
                         animate_every=max(1, ga_gens // 40)):
        route = snap["best_route"]
        cost = snap["best_cost"]
        avg = snap["avg_cost"]
        gen = snap["generation"]
        elapsed = snap["elapsed"]

        cost_history = [h[1] for h in snap["cost_history"]]

        if show_anim or snap["done"]:
            fig = draw_route(cities, route,
                             title=f"GA — gen {gen}/{ga_gens} | best: {cost:.1f}",
                             algo_key="GA", city_names=city_names)
            map_placeholder.pyplot(fig)
            plt.close(fig)

            if len(cost_history) > 1:
                fig2 = draw_convergence(cost_history, "GA", "GA best cost per generation")
                chart_placeholder.pyplot(fig2)
                plt.close(fig2)

        metric_cost.metric("Best cost", f"{cost:.2f}")
        metric_time.metric("Elapsed", f"{elapsed:.2f}s")
        metric_extra.metric("Generation", f"{gen} / {ga_gens}")
        progress_bar.progress(min(gen / ga_gens, 1.0))

        if snap["done"]:
            break
        if show_anim:
            time.sleep(anim_speed)

# ── Final summary ─────────────────────────────────────────────────────────────
progress_bar.progress(1.0, text="Done!")
total_time = time.perf_counter() - start_wall

st.success(f"✅ **{algo_key} finished** in {total_time:.3f}s")

# Final convergence chart if not yet shown
if len(cost_history) > 1 and algo_key in ("BKT", "NN"):
    fig2 = draw_convergence(cost_history, algo_key, f"{algo_key} cost history")
    chart_placeholder.pyplot(fig2)
    plt.close(fig2)
