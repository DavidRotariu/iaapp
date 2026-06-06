"""Page 2 — Algorithm Race.

Run all five TSP algorithms on the same city set and compare cost, time,
and solution quality side by side.
"""

import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from utils.tsp_utils import generate_random_cities, get_romanian_cities, build_distance_matrix
from utils.plot_utils import draw_race_comparison, ALGO_COLORS
import algorithms.backtracking as bkt
import algorithms.nearest_neighbour as nn
import algorithms.hill_climbing as hc
import algorithms.simulated_annealing as sa
import algorithms.genetic_algorithm as ga

st.set_page_config(page_title="Algorithm Race", page_icon="🏁", layout="wide")
st.title("🏁 Algorithm Race")
st.markdown("Run all five algorithms on the **same city set** and compare cost, time, and solution quality.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Race settings")
    city_mode = st.radio("City set", ["Random cities", "Romanian cities"])

    if city_mode == "Random cities":
        n_cities = st.slider("Number of cities", 5, 25, 12)
        seed = st.number_input("Seed", 0, 9999, 42)
        city_names = None
        cities = generate_random_cities(n_cities, int(seed))
    else:
        n_ro = st.slider("Romanian cities", 5, 20, 12)
        city_names, cities = get_romanian_cities(n_ro)
        n_cities = len(cities)

    matrix = build_distance_matrix(cities)

    st.divider()
    st.subheader("Algorithm params")
    run_bkt = st.checkbox("BKT", value=n_cities <= 12)
    bkt_mode = st.selectbox("BKT mode", ["all (optimal)", "time"], index=1)
    bkt_time_lim = st.slider("BKT time limit (s)", 1, 30, 10)

    hc_restarts = st.slider("HC restarts", 5, 100, 30)
    sa_iter = st.select_slider("SA iterations", [5000, 10000, 25000, 50000], 10000)
    ga_gens = st.slider("GA generations", 50, 500, 150)
    ga_pop = st.slider("GA population", 20, 150, 50)

    if n_cities > 12 and run_bkt:
        st.warning("BKT may be slow for N > 12")

race_btn = st.button("🚀 Start Race", type="primary", use_container_width=True)
if not race_btn:
    st.info("Configure settings in the sidebar, then click **Start Race**.")
    st.stop()

# ── Run all algorithms ────────────────────────────────────────────────────────
results = {}
progress = st.progress(0, "Starting race…")
status = st.empty()

bkt_mode_map = {"all (optimal)": "all", "time": "time"}

algos_to_run = []
if run_bkt:
    algos_to_run.append("BKT")
algos_to_run += ["NN", "HC", "SA", "GA"]
n_total = len(algos_to_run)

for i, key in enumerate(algos_to_run):
    status.info(f"⏳ Running **{key}**…")
    t0 = time.perf_counter()

    if key == "BKT":
        snap = bkt.solve_instant(matrix, mode=bkt_mode_map[bkt_mode],
                                 time_limit=bkt_time_lim)
        route = snap["best_route"]
        cost = snap["best_cost"]

    elif key == "NN":
        snap = nn.solve_instant(matrix, start=0)
        route = snap["current_route"]
        cost = snap["best_cost"]

    elif key == "HC":
        snap = hc.solve_instant(matrix, restarts=hc_restarts)
        route = snap["best_route"]
        cost = snap["best_cost"]

    elif key == "SA":
        snap = sa.solve_instant(matrix, max_iter=int(sa_iter))
        route = snap["best_route"]
        cost = snap["best_cost"]

    elif key == "GA":
        snap = ga.solve_instant(matrix, pop_size=ga_pop, generations=ga_gens)
        route = snap["best_route"]
        cost = snap["best_cost"]

    elapsed = time.perf_counter() - t0
    results[key] = (route, cost, elapsed)
    progress.progress((i + 1) / n_total, f"Done: {key}")

status.success("✅ Race complete!")

# ── Results table ─────────────────────────────────────────────────────────────
st.subheader("Results")

opt_cost = results["BKT"][1] if "BKT" in results else None

rows = []
for key, (route, cost, elapsed) in results.items():
    gap = ((cost - opt_cost) / opt_cost * 100) if (opt_cost and opt_cost < 1e9) else None
    rows.append({
        "Algorithm": key,
        "Best cost": round(cost, 2),
        "Time (s)": round(elapsed, 4),
        "Gap from optimal (%)": round(gap, 2) if gap is not None else "—",
    })

df = pd.DataFrame(rows)
best_cost_val = df["Best cost"].min()

def highlight_best(row):
    return ["background-color: #E1F5EE" if row["Best cost"] == best_cost_val
            else "" for _ in row]

st.dataframe(df.style.apply(highlight_best, axis=1), use_container_width=True)

# ── Route maps ────────────────────────────────────────────────────────────────
st.subheader("Route comparison")
fig = draw_race_comparison(results, cities)
st.pyplot(fig)
plt.close(fig)

# ── Cost bar chart ────────────────────────────────────────────────────────────
st.subheader("Cost comparison")
fig2, ax = plt.subplots(figsize=(8, 3.5))
fig2.patch.set_facecolor("#F8F8F6")
ax.set_facecolor("#F8F8F6")
keys = list(results.keys())
costs = [results[k][1] for k in keys]
colors = [ALGO_COLORS.get(k, "#888") for k in keys]
bars = ax.bar(keys, costs, color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
ax.axhline(y=min(costs), color="#444", linestyle="--", linewidth=1, alpha=0.6, label="Best")
for bar, cost in zip(bars, costs):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(costs) * 0.01,
            f"{cost:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylabel("Tour cost", fontsize=10)
ax.set_title("Algorithm cost comparison", fontsize=11, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(True, axis="y", alpha=0.25)
ax.legend(fontsize=9)
plt.tight_layout()
st.pyplot(fig2)
plt.close(fig2)

# ── Cost vs Time scatter ──────────────────────────────────────────────────────
st.subheader("Cost versus timp de execuție")
st.markdown("Fiecare punct reprezintă un algoritm. Colțul stânga-jos este ideal — cost mic ȘI timp mic.")
fig3, ax3 = plt.subplots(figsize=(7, 4))
fig3.patch.set_facecolor("#F8F8F6")
ax3.set_facecolor("#F8F8F6")
for key, (route, cost, elapsed) in results.items():
    color = ALGO_COLORS.get(key, "#888")
    ax3.scatter(elapsed, cost, s=180, color=color, zorder=5,
                edgecolors="white", linewidths=1.5)
    ax3.annotate(key, (elapsed, cost),
                 textcoords="offset points", xytext=(8, 4),
                 fontsize=10, fontweight="bold", color=color)
ax3.set_xlabel("Timp de execuție (s)", fontsize=10)
ax3.set_ylabel("Cost tur", fontsize=10)
ax3.set_title("Cost vs Timp — toți algoritmii", fontsize=11, fontweight="bold")
ax3.grid(True, alpha=0.25, color="#D3D1C7")
ax3.spines[["top", "right"]].set_visible(False)
# Annotate ideal corner
ax3.annotate("← ideal", xy=(0, 0), xycoords="axes fraction",
             xytext=(0.02, 0.04), fontsize=8, color="#888",
             textcoords="axes fraction")
plt.tight_layout()
st.pyplot(fig3)
plt.close(fig3)

# ── Matrix export ─────────────────────────────────────────────────────────────
st.subheader("Export matrice de adiacență")
import io
matrix_arr = build_distance_matrix(cities)
buf = io.StringIO()
for row in matrix_arr:
    buf.write(" ".join(f"{v:.4f}" for v in row) + "\n")
st.download_button(
    label="⬇️ Descarcă matrix.txt",
    data=buf.getvalue(),
    file_name="matrix.txt",
    mime="text/plain",
    help="Matricea de distanțe în format text, compatibilă cu hillclimbing_multiple_restarts.py",
)

# ── Winner callout ────────────────────────────────────────────────────────────
winner = min(results.items(), key=lambda x: x[1][1])
st.success(f"🥇 **Câștigător: {winner[0]}** cu costul **{winner[1][1]:.2f}** "
           f"în **{winner[1][2]:.4f}s**")
