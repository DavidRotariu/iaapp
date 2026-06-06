"""Page 4 — Performance Benchmarks.

Runtime vs N (linear + log), cost vs time scatter, gap% from BKT optimal.
Supports N up to 200 for heuristics.
"""

import sys, os, time, io
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from utils.tsp_utils import generate_random_cities, build_distance_matrix, generate_int_matrix
from utils.plot_utils import draw_performance_chart, draw_gap_chart, ALGO_COLORS
import algorithms.backtracking as bkt
import algorithms.nearest_neighbour as nn
import algorithms.hill_climbing as hc
import algorithms.simulated_annealing as sa
import algorithms.genetic_algorithm as ga

st.set_page_config(page_title="Performance", page_icon="📊", layout="wide")
st.title("📊 Benchmark-uri de Performanță")
st.markdown(
    "Comparație **timp de execuție vs N** (scară liniară + logaritmică), "
    "**cost vs timp**, și **gap% față de optimul BKT**."
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Setări benchmark")
    seed = int(st.number_input("Seed aleatoriu", 0, 9999, 42))
    bkt_time_limit = st.slider("BKT limită timp/N (s)", 1, 60, 15)
    hc_restarts    = st.slider("HC restarturi", 5, 50, 20)
    sa_iter        = st.select_slider("SA iterații", [5000, 10000, 25000, 50000], 10000)
    ga_gens        = st.slider("GA generații", 50, 300, 100)
    ga_pop         = st.slider("GA populație", 20, 100, 40)

    st.divider()
    st.subheader("Valori N — BKT (exact)")
    bkt_ns = st.multiselect("N pentru BKT", [5,6,7,8,9,10,11,12],
                             default=[5,7,9,11])

    st.subheader("Valori N — euristici")
    heuristic_ns = st.multiselect(
        "N pentru NN/HC/SA/GA",
        [5,8,10,15,20,30,50,75,100,150,200],
        default=[5,8,10,15,20,30,50,100],
    )

    st.subheader("Valori N — gap% (necesită BKT)")
    gap_ns = st.multiselect("N pentru gap%", [5,6,7,8,9,10,11,12],
                             default=[5,7,9,11])

run_btn = st.button("▶ Rulează benchmark-urile", type="primary", use_container_width=True)
if not run_btn:
    st.info(
        "Configurează setările în bara laterală și apasă **Rulează benchmark-urile**.\n\n"
        "> BKT este exponențial — limitează N ≤ 12 pentru el. "
        "Euristicile suportă N până la 200."
    )
    st.stop()

# ── Runtime benchmark ─────────────────────────────────────────────────────────
st.subheader("1. Timp de execuție vs N")
all_ns = sorted(set(bkt_ns) | set(heuristic_ns))
total_runs = len(bkt_ns) + len(heuristic_ns) * 4
run_idx = 0
progress = st.progress(0)
status   = st.empty()

bt_data, nn_data, hc_data, sa_data, ga_data = [], [], [], [], []

for n in all_ns:
    matrix = generate_int_matrix(n, seed=seed + n)

    if n in bkt_ns:
        status.info(f"BKT N={n}…")
        t0 = time.perf_counter()
        bkt.solve_instant(matrix, mode="all", time_limit=bkt_time_limit)
        bt_data.append((n, time.perf_counter() - t0))
        run_idx += 1; progress.progress(run_idx / total_runs)

    if n in heuristic_ns:
        for label, solver, kwargs, store in [
            ("NN",  nn.solve_instant,  {},                         nn_data),
            ("HC",  hc.solve_instant,  {"restarts": hc_restarts},  hc_data),
            ("SA",  sa.solve_instant,  {"max_iter": int(sa_iter)}, sa_data),
            ("GA",  ga.solve_instant,  {"pop_size": ga_pop, "generations": ga_gens}, ga_data),
        ]:
            status.info(f"{label} N={n}…")
            t0 = time.perf_counter()
            solver(matrix, **kwargs)
            store.append((n, time.perf_counter() - t0))
            run_idx += 1; progress.progress(run_idx / total_runs)

status.success("✅ Runtime benchmark complet")
fig = draw_performance_chart(bt_data, nn_data, hc_data, sa_data, ga_data)
st.pyplot(fig); plt.close(fig)

# Runtime table
rt_rows = []
for key, data in [("BKT",bt_data),("NN",nn_data),("HC",hc_data),("SA",sa_data),("GA",ga_data)]:
    for n, t in data:
        rt_rows.append({"Algoritm": key, "N": n, "Timp (s)": round(t, 5)})
if rt_rows:
    rt_df = pd.DataFrame(rt_rows).pivot(index="N", columns="Algoritm", values="Timp (s)")
    with st.expander("📋 Tabel timpi de execuție"):
        st.dataframe(rt_df.style.format("{:.5f}"), use_container_width=True)
        # Download
        csv_buf = io.StringIO()
        rt_df.to_csv(csv_buf)
        st.download_button("⬇️ Descarcă CSV", csv_buf.getvalue(),
                           "runtime_benchmark.csv", "text/csv")

# ── Cost vs Time scatter ──────────────────────────────────────────────────────
st.subheader("2. Cost versus timp de execuție")
st.markdown("Compară calitatea soluției față de viteza de execuție pentru un N fix reprezentativ.")

# Pick a representative N available for all heuristics
common_n = sorted(set(heuristic_ns))
if common_n:
    rep_n = st.select_slider("N reprezentativ pentru cost vs timp",
                             common_n, value=common_n[len(common_n)//2])
    rep_matrix = generate_int_matrix(rep_n, seed=seed + rep_n)

    cost_time = {}
    with st.spinner(f"Rulare algoritmi pentru N={rep_n}…"):
        for label, solver, kwargs in [
            ("NN",  nn.solve_instant,  {}),
            ("HC",  hc.solve_instant,  {"restarts": hc_restarts}),
            ("SA",  sa.solve_instant,  {"max_iter": int(sa_iter)}),
            ("GA",  ga.solve_instant,  {"pop_size": ga_pop, "generations": ga_gens}),
        ]:
            t0 = time.perf_counter()
            snap = solver(rep_matrix, **kwargs)
            elapsed = time.perf_counter() - t0
            cost = snap.get("best_cost", 0)
            cost_time[label] = (cost, elapsed)

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    fig2.patch.set_facecolor("#F8F8F6"); ax2.set_facecolor("#F8F8F6")
    for key, (cost, elapsed) in cost_time.items():
        color = ALGO_COLORS.get(key, "#888")
        ax2.scatter(elapsed, cost, s=200, color=color, zorder=5,
                    edgecolors="white", linewidths=1.5)
        ax2.annotate(key, (elapsed, cost),
                     textcoords="offset points", xytext=(8, 4),
                     fontsize=11, fontweight="bold", color=color)
    ax2.set_xlabel("Timp de execuție (s)", fontsize=10)
    ax2.set_ylabel("Cost tur", fontsize=10)
    ax2.set_title(f"Cost vs Timp pentru N={rep_n}", fontsize=11, fontweight="bold")
    ax2.grid(True, alpha=0.25, color="#D3D1C7")
    ax2.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig2); plt.close(fig2)

    ct_df = pd.DataFrame(
        [(k, round(v[0],2), round(v[1],5)) for k,v in cost_time.items()],
        columns=["Algoritm","Cost","Timp (s)"]
    )
    st.dataframe(ct_df, use_container_width=True)

# ── Gap% analysis ─────────────────────────────────────────────────────────────
st.subheader("3. Gap% față de optimul BKT")
st.markdown(
    "Gap% = (cost euristică − cost optim BKT) / cost optim BKT × 100. "
    "Calculabil doar pentru N unde BKT finalizează în timp util."
)

gap_data = {"NN": [], "HC": [], "SA": [], "GA": []}
status2  = st.empty()
progress2 = st.progress(0)
total_gap = len(gap_ns) * 5
gap_run   = 0

for n in sorted(gap_ns):
    gap_matrix = generate_int_matrix(n, seed=seed + n * 7)
    status2.info(f"Calculez optimal BKT pentru N={n}…")
    opt = bkt.solve_instant(gap_matrix, mode="all", time_limit=30)
    opt_cost = opt["best_cost"] if opt else None
    gap_run += 1; progress2.progress(gap_run / total_gap)

    if not opt_cost or opt_cost >= 1e9:
        continue

    for key, solver, kwargs in [
        ("NN",  nn.solve_instant,  {}),
        ("HC",  hc.solve_instant,  {"restarts": hc_restarts}),
        ("SA",  sa.solve_instant,  {"max_iter": int(sa_iter)}),
        ("GA",  ga.solve_instant,  {"pop_size": ga_pop, "generations": ga_gens}),
    ]:
        status2.info(f"{key} N={n}…")
        snap = solver(gap_matrix, **kwargs)
        cost = snap.get("best_cost", None)
        if cost:
            gap_data[key].append((n, round((cost - opt_cost) / opt_cost * 100, 2)))
        gap_run += 1; progress2.progress(gap_run / total_gap)

status2.success("✅ Analiză gap% completă")
progress2.progress(1.0)

if any(gap_data[k] for k in gap_data):
    fig3 = draw_gap_chart(gap_data)
    st.pyplot(fig3); plt.close(fig3)

    gap_rows = []
    for algo, vals in gap_data.items():
        for n, g in vals:
            gap_rows.append({"Algoritm": algo, "N": n, "Gap (%)": g})
    if gap_rows:
        gap_df = pd.DataFrame(gap_rows).pivot(index="N", columns="Algoritm", values="Gap (%)")
        with st.expander("📋 Tabel gap%"):
            st.dataframe(gap_df.style.format("{:.2f}"), use_container_width=True)
            csv2 = io.StringIO()
            gap_df.to_csv(csv2)
            st.download_button("⬇️ Descarcă CSV", csv2.getvalue(),
                               "gap_benchmark.csv", "text/csv")
else:
    st.warning("Nu s-au putut calcula gap-uri — BKT a depășit limita de timp pentru toate N-urile selectate.")

progress.progress(1.0)

# ── Convergence comparison ─────────────────────────────────────────────────────
st.subheader("4. Convergența algoritmilor iterativi")
st.markdown("Evoluția costului în timp pentru HC, SA și GA pe același set de date.")

if common_n:
    conv_n = rep_n if 'rep_n' in dir() else common_n[0]
    conv_matrix = generate_int_matrix(conv_n, seed=seed + 999)

    fig4, ax4 = plt.subplots(figsize=(9, 4))
    fig4.patch.set_facecolor("#F8F8F6"); ax4.set_facecolor("#F8F8F6")

    with st.spinner("Generez grafic de convergență…"):
        # HC
        hc_costs = []
        for snap in hc.solve(conv_matrix, restarts=hc_restarts, animate=True):
            hc_costs.extend(snap["cost_history"])
            if snap["done"]: break
        if hc_costs:
            ax4.plot(range(len(hc_costs)), hc_costs,
                     color=ALGO_COLORS["HC"], label="HC", linewidth=1.5, alpha=0.9)

        # SA
        for snap in sa.solve(conv_matrix, max_iter=int(sa_iter), animate=True,
                             animate_every=max(1, int(sa_iter)//60)):
            if snap["done"]:
                sa_costs = snap["cost_history"]
                break
        if sa_costs:
            ax4.plot(range(len(sa_costs)), sa_costs,
                     color=ALGO_COLORS["SA"], label="SA", linewidth=1.5, alpha=0.9)

        # GA
        for snap in ga.solve(conv_matrix, pop_size=ga_pop, generations=ga_gens,
                             animate=True, animate_every=max(1,ga_gens//60)):
            if snap["done"]:
                ga_costs = [h[1] for h in snap["cost_history"]]
                break
        if ga_costs:
            ax4.plot(range(len(ga_costs)), ga_costs,
                     color=ALGO_COLORS["GA"], label="GA", linewidth=1.5, alpha=0.9)

    ax4.set_xlabel("Iterație / Restart / Generație", fontsize=10)
    ax4.set_ylabel("Cost tur", fontsize=10)
    ax4.set_title(f"Convergență HC vs SA vs GA  (N={conv_n})", fontsize=11, fontweight="bold")
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.25, color="#D3D1C7")
    ax4.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig4); plt.close(fig4)
