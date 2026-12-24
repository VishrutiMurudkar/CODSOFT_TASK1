import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.set_page_config(page_title="Movie Genre Classifier", page_icon="🎬", layout="centered")

@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load("tfidf_vectorizer.joblib")
    model = joblib.load("linear_svm_genre_model.joblib")
    return vectorizer, model

vectorizer, model = load_artifacts()
feature_names = np.array(vectorizer.get_feature_names_out())

# Sidebar: Model summary
with st.sidebar:
    st.header("About the Model")
    st.write("**Algorithm:** Linear SVM (`C=0.5`)")
    st.write("**Features:** TF-IDF (unigrams + bigrams, sublinear TF, 100k max)")
    st.write("**Dataset:** IMDb Genre Classification (54,214 train / 54,200 test, 27 genres)")
    st.divider()
    st.metric("Test Accuracy", "60.66%")
    st.metric("Weighted F1", "0.5729")
    st.metric("Macro F1", "0.3507")
    st.caption("CodSoft ML Internship — Task 1")

# Sample plots
SAMPLES = {
    "Rom-Com": "Two rival wedding planners accidentally book the same venue on the same weekend and fall in love while fixing the chaos.",
    "Western": "A lone sheriff arrives in a dusty border town to stop an outlaw gang terrorizing local ranchers.",
    "Horror": "A family moves into an old house and soon realizes a terrifying evil presence is haunting the basement.",
    "Space Survival": "A lonely astronaut stranded on Mars must use science and grit to survive while NASA races to mount a rescue mission.",
    "Documentary": "A documentary crew follows deep-sea researchers exploring uncharted hydrothermal vents in the Pacific Ocean.",
}

st.title("Movie Genre Classifier")
st.write("Paste a movie plot summary (or pick a sample below) to see the top predicted genres and the words that drove the prediction.")

# Quick sample buttons
st.caption("Try a sample plot:")
cols = st.columns(len(SAMPLES))
if "plot_input" not in st.session_state:
    st.session_state.plot_input = ""

for col, (label, text) in zip(cols, SAMPLES.items()):
    if col.button(label, use_container_width=True):
        st.session_state.plot_input = text

plot = st.text_area(
    "Plot summary",
    value=st.session_state.plot_input,
    placeholder="Enter at least a sentence or two for better accuracy...",
    height=140,
)

def get_top_contributing_terms(vec, class_idx, top_n=6):
    nonzero_idx = vec.nonzero()[1]
    if len(nonzero_idx) == 0:
        return []
    contributions = vec.toarray()[0, nonzero_idx] * model.coef_[class_idx, nonzero_idx]
    order = np.argsort(contributions)[::-1]
    terms = []
    for pos in order:
        if contributions[pos] > 0:
            terms.append((feature_names[nonzero_idx[pos]], float(contributions[pos])))
        if len(terms) >= top_n:
            break
    return terms

if st.button("Predict Genre", type="primary"):
    if not plot.strip():
        st.warning("Please enter a plot summary first.")
    else:
        vec = vectorizer.transform([plot])
        scores = model.decision_function(vec)[0]
        top_idx = np.argsort(scores)[-5:][::-1]

        best_idx = top_idx[0]
        best_genre = model.classes_[best_idx]
        best_score = float(scores[best_idx])

        st.subheader(f"Top Prediction: {best_genre.title()}")
        if best_score < 0:
            st.warning(
                f"Low confidence (decision score: `{best_score:.3f}`). "
                "Try adding more descriptive plot details."
            )
        else:
            st.success(f"Decision score: `{best_score:.3f}`")

        # Top 3 breakdown
        st.markdown("### Top 3 Genres")
        for rank, i in enumerate(top_idx[:3], start=1):
            st.write(f"**{rank}. {model.classes_[i].title()}** — `{scores[i]:.3f}`")

        # Bar chart of top 5 scores
        st.markdown("### Top 5 Decision Scores")
        chart_df = pd.DataFrame({
            "Genre": [model.classes_[i].title() for i in top_idx],
            "Decision Score": [float(scores[i]) for i in top_idx],
        }).set_index("Genre")
        st.bar_chart(chart_df)

        # Explainability: words from this plot pushing toward the top genre
        st.markdown(f"### Words Pushing Toward **{best_genre.title()}**")
        top_terms = get_top_contributing_terms(vec, best_idx, top_n=6)
        if top_terms:
            st.write(", ".join([f"`{term}` (+{val:.3f})" for term, val in top_terms]))
        else:
            st.caption("No strong positive keyword matches found for this genre.")
