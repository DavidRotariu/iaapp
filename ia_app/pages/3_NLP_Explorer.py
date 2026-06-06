"""Page 3 — NLP Explorer."""

import sys, os


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd

from nlp.datasets import DATASETS
from nlp.dictionaries import ALL_DICTIONARIES, score_text
from nlp.classifier import train_and_evaluate, predict_single, CLASSIFIERS, DATASET_TYPE_MAP

st.set_page_config(page_title="NLP Explorer", page_icon="💬", layout="wide")
st.title("💬 NLP Explorer")
st.markdown("Clasificare de text cu **TF-IDF + dicționare explicite** pe trei seturi de date în engleză.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Setări NLP")
    dataset_name = st.selectbox("Dataset", list(DATASETS.keys()))
    n_samples = st.slider("Număr de eșantioane", 200, 3000, 1000, step=100)
    seed = int(st.number_input("Seed", 0, 9999, 42))
    st.divider()
    clf_name = st.selectbox("Clasificator", list(CLASSIFIERS.keys()))
    test_size = st.slider("Test split", 0.10, 0.40, 0.25, step=0.05)
    max_features = st.select_slider("TF-IDF max features", [1000, 3000, 5000, 10000, 20000], 5000)
    ngram_min = st.selectbox("N-gram min", [1, 2], index=0)
    ngram_max = st.selectbox("N-gram max", [1, 2, 3], index=1)
    if ngram_max < ngram_min:
        ngram_max = ngram_min
    st.divider()
    if clf_name == "Naive Bayes":
        alpha = st.slider("Smoothing α", 0.01, 5.0, 1.0, step=0.01)
        clf_params = {"alpha": alpha}
    elif clf_name == "Logistic Regression":
        C = st.slider("Regularizare C", 0.01, 10.0, 1.0, step=0.01)
        clf_params = {"C": C, "max_iter": 1000, "random_state": seed}
    else:
        C_svm = st.slider("SVM C", 0.01, 10.0, 1.0, step=0.01)
        clf_params = {"C": C_svm, "random_state": seed}

train_btn = st.button("🚀 Antrenează modelul", type="primary", use_container_width=True)

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Se încarcă dataset-ul…")
def load_dataset(name, n, s):
    return DATASETS[name](n_samples=n, seed=s)

texts, labels, label_names = load_dataset(dataset_name, n_samples, seed)
dataset_type = DATASET_TYPE_MAP.get(dataset_name, "tech")

st.info(f"**{dataset_name}** — {len(texts)} eșantioane | {len(label_names)} clase: {', '.join(label_names)}")

with st.expander("📄 Exemple din dataset"):
    for i in range(min(3, len(texts))):
        st.markdown(f"**[{label_names[labels[i]]}]** {texts[i][:300]}…")

# ── Dictionary browser ────────────────────────────────────────────────────────
with st.expander("📖 Dicționare utilizate"):
    st.markdown("Aceste dicționare sunt folosite pentru extragerea de features suplimentare față de TF-IDF.")
    if dataset_type == "sentiment":
        relevant = {"Cuvinte pozitive": "positive_sentiment", "Cuvinte negative": "negative_sentiment"}
    elif dataset_type == "spam":
        relevant = {"Indicatori spam": "spam_indicators", "Indicatori legitim (ham)": "ham_indicators"}
    else:
        relevant = {"AI": "ai_tech", "Cybersecurity": "cybersecurity", "Space": "space", "Medicine": "medicine"}

    dcols = st.columns(len(relevant))
    for col, (title, key) in zip(dcols, relevant.items()):
        with col:
            d = ALL_DICTIONARIES[key]
            top = sorted(d.items(), key=lambda x: -x[1])[:15]
            st.markdown(f"**{title}**")
            for word, weight in top:
                st.markdown(f"- `{word}` ({weight:.1f})")

if not train_btn:
    st.stop()

# ── Train ─────────────────────────────────────────────────────────────────────
with st.spinner(f"Antrenare {clf_name}…"):
    results = train_and_evaluate(
        texts, labels, label_names,
        classifier_name=clf_name,
        test_size=test_size,
        max_features=max_features,
        ngram_min=ngram_min,
        ngram_max=ngram_max,
        seed=seed,
        clf_params=clf_params,
        dataset_name=dataset_name,
    )

# ── Metrics ───────────────────────────────────────────────────────────────────
st.subheader("Performanța modelului")
mc1, mc2, mc3 = st.columns(3)
mc1.metric("Acuratețe", f"{results['accuracy']:.3f}")
mc2.metric("F1 (macro)", f"{results['f1_macro']:.3f}")
mc3.metric("Eșantioane test", len(results["test_labels"]))

# ── Confusion matrix ──────────────────────────────────────────────────────────
st.subheader("Matricea de confuzie")
cm = results["confusion"]
fig, ax = plt.subplots(figsize=(max(4, len(label_names)*1.5), max(3, len(label_names)*1.2)))
fig.patch.set_facecolor("#F8F8F6"); ax.set_facecolor("#F8F8F6")
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(label_names))); ax.set_yticks(range(len(label_names)))
ax.set_xticklabels(label_names, rotation=30, ha="right", fontsize=9)
ax.set_yticklabels(label_names, fontsize=9)
ax.set_xlabel("Prezis", fontsize=10); ax.set_ylabel("Real", fontsize=10)
ax.set_title("Matricea de confuzie", fontsize=11, fontweight="bold")
for i in range(len(label_names)):
    for j in range(len(label_names)):
        ax.text(j, i, str(cm[i,j]), ha="center", va="center", fontsize=11,
                color="white" if cm[i,j] > cm.max()*0.5 else "#3d3d3a")
plt.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout()
st.pyplot(fig); plt.close(fig)

with st.expander("📋 Raport complet de clasificare"):
    st.code(results["report"])

# ── Dictionary scores per class ───────────────────────────────────────────────
if results.get("dict_summary"):
    st.subheader("📖 Scoruri dicționar per clasă")
    st.markdown("Scorul mediu al fiecărui dicționar pentru textele din fiecare clasă (features suplimentare față de TF-IDF).")
    dict_df = pd.DataFrame(results["dict_summary"]).T
    fig2, ax2 = plt.subplots(figsize=(max(6, len(dict_df.columns)*1.5), 3.5))
    fig2.patch.set_facecolor("#F8F8F6"); ax2.set_facecolor("#F8F8F6")
    x = np.arange(len(dict_df))
    w = 0.8 / max(len(dict_df.columns), 1)
    colors = ["#534AB7","#0F6E56","#854F0B","#993C1D","#993556","#378ADD","#EF9F27","#888"]
    for ci, col in enumerate(dict_df.columns):
        offset = (ci - len(dict_df.columns)/2 + 0.5) * w
        ax2.bar(x + offset, dict_df[col], w, label=col,
                color=colors[ci % len(colors)], alpha=0.85)
    ax2.set_xticks(x); ax2.set_xticklabels(dict_df.index, fontsize=9)
    ax2.set_ylabel("Scor mediu dicționar", fontsize=9)
    ax2.set_title("Scoruri dicționar medii per clasă", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.spines[["top","right"]].set_visible(False)
    ax2.grid(True, axis="y", alpha=0.2)
    plt.tight_layout()
    st.pyplot(fig2); plt.close(fig2)

# ── Top TF-IDF features ───────────────────────────────────────────────────────
if results["top_features"]:
    st.subheader("Cele mai predictive cuvinte (TF-IDF)")
    n_cls = len(results["top_features"])
    cols = st.columns(min(n_cls, 4))
    for idx, (cls_name, features) in enumerate(results["top_features"].items()):
        with cols[idx % len(cols)]:
            st.markdown(f"**{cls_name}**")
            top10 = features[:10]
            words = [f[0] for f in top10]; weights = [f[1] for f in top10]
            fig3, ax3 = plt.subplots(figsize=(3.5, 3))
            fig3.patch.set_facecolor("#F8F8F6"); ax3.set_facecolor("#F8F8F6")
            ax3.barh(words[::-1], weights[::-1], color="#378ADD", alpha=0.8)
            ax3.set_xlabel("Weight", fontsize=8)
            ax3.set_title(cls_name, fontsize=9, fontweight="bold")
            ax3.tick_params(labelsize=7)
            ax3.spines[["top","right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig3); plt.close(fig3)

# ── Live predictor ────────────────────────────────────────────────────────────
st.subheader("🔮 Predicție live")
user_text = st.text_area("Introdu text pentru clasificare:", height=100,
                          placeholder="Scrie orice text în engleză…")
if user_text.strip():
    pred = predict_single(results, user_text, label_names)
    st.success(f"**Clasă prezisă: {pred['label']}** (încredere: {pred['confidence']:.1%})")
    if pred["probabilities"]:
        prob_df = pd.DataFrame(pred["probabilities"], columns=["Clasă","Probabilitate"])
        prob_df = prob_df.sort_values("Probabilitate", ascending=False)
        fig4, ax4 = plt.subplots(figsize=(5, 2.5))
        fig4.patch.set_facecolor("#F8F8F6"); ax4.set_facecolor("#F8F8F6")
        ax4.barh(prob_df["Clasă"], prob_df["Probabilitate"],
                 color=["#1D9E75" if i==0 else "#B5D4F4" for i in range(len(prob_df))], alpha=0.85)
        ax4.set_xlim(0,1); ax4.set_xlabel("Probabilitate", fontsize=9)
        ax4.set_title("Probabilități per clasă", fontsize=10, fontweight="bold")
        ax4.spines[["top","right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig4); plt.close(fig4)

    # Show dictionary scores for input text
    st.markdown("**Scoruri dicționar pentru textul introdus:**")
    from nlp.dictionaries import extract_dictionary_features
    feat = extract_dictionary_features([user_text], dataset_type)[0]
    score_cols = st.columns(len(feat))
    for col, (k, v) in zip(score_cols, feat.items()):
        col.metric(k.replace("dict_",""), f"{v:.4f}")
