"""AI Lab — main entry point.

Run with:  streamlit run app.py
"""

import streamlit as st

st.set_page_config(
    page_title="AI Lab — TSP & NLP Explorer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🧠 Inteligenta Artificiala — Lab Explorer")
st.markdown(
    """
    Welcome to the **AI Lab interactive explorer** covering all algorithms studied in labs 1–6.

    Use the sidebar to navigate between sections.

    ---

    ### What's inside

    | Page | Content |
    |---|---|
    | 🗺 **TSP Playground** | Pick an algorithm, tune parameters, watch it solve TSP step by step |
    | 🏁 **Algorithm Race** | Run all 5 algorithms on the same cities and compare results |
    | 💬 **NLP Explorer** | Train text classifiers on 3 English datasets, tune hyperparameters |
    | 📊 **Performance** | Runtime complexity charts and solution quality gap analysis |
    | 📚 **Theory** | Algorithm reference cards, pseudocode, and complexity tables |

    ---
    """
)

col1, col2, col3 = st.columns(3)
with col1:
    st.info("**Algorithms covered**\n\nBKT · NN · HC · SA · GA")
with col2:
    st.info("**Applied to**\n\nTravelling Salesman Problem (TSP)")
with col3:
    st.info("**NLP models**\n\nNaive Bayes · Logistic Regression · SVM")
