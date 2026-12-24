import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Movie Genre Classifier", page_icon="🎬")

@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load("tfidf_vectorizer.joblib")
    model = joblib.load("linear_svm_genre_model.joblib")
    return vectorizer, model

vectorizer, model = load_artifacts()

st.title("Movie Genre Classifier")
st.write("Paste a movie plot summary to get the top 3 predicted genres from the trained Linear SVM model.")

plot = st.text_area(
    "Plot summary",
    placeholder="e.g., A lonely astronaut stranded on Mars must use science and grit to survive...",
    height=150,
)

if st.button("Predict Genre", type="primary"):
    if not plot.strip():
        st.warning("Please enter a plot summary first.")
    else:
        vec = vectorizer.transform([plot])
        scores = model.decision_function(vec)[0]
        top_idx = np.argsort(scores)[-3:][::-1]

        st.subheader("Top 3 Predicted Genres")
        for rank, i in enumerate(top_idx, start=1):
            genre = model.classes_[i]
            score = float(scores[i])
            st.write(f"**{rank}. {genre.title()}** — decision score: `{score:.3f}`")
