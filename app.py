"""
Streamlit web UI for the News Classification System.

Run:  streamlit run app.py
"""
import io

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from news_classifier import MODEL_PATH, RANDOM_STATE, candidate_models

st.set_page_config(page_title="News Classifier", page_icon="📰", layout="wide")

SAMPLES = {
    "Sports": "The striker scored a late goal to help the team win the cup final after a dramatic penalty shootout.",
    "Politics": "Parliament passed the new tax bill after a heated debate, with the opposition demanding an inquiry.",
    "Technology": "The company unveiled a new smartphone with a faster processor and new artificial intelligence features.",
    "Business": "Stock markets closed higher as the central bank held interest rates steady and quarterly earnings beat forecasts.",
    "Health": "Doctors recommend a new vaccine for children as the hospital opens a clinic for heart disease patients.",
}


# ---------------------------------------------------------------- helpers
SAMPLE_DATA = [
    ('Olympic sprinter breaks national record at the athletics meet', 'sports'),
    ('Health ministry warns of rise in dengue cases during monsoon', 'health'),
    ('Senate committee reviews the proposed immigration law', 'politics'),
    ('New cybersecurity flaw found in popular web browser software', 'technology'),
    ('President signs the budget into law amid protests from the opposition', 'politics'),
    ('Opposition party demands inquiry into the government spending scandal', 'politics'),
    ('Rupee gains against the dollar on foreign investment inflows', 'business'),
    ('Company rolls out artificial intelligence features in its mobile app', 'technology'),
    ('Parliament passes the new tax bill after a heated debate', 'politics'),
    ('Voters head to the polls as the election campaign ends', 'politics'),
    ('Patients benefit from new drug approved after successful clinical trials', 'health'),
    ('India beat Australia by five wickets in the final cricket match', 'sports'),
    ('Retail sales grow during the festive season boosting the economy', 'business'),
    ('Coalition talks continue as parties negotiate ministry posts', 'politics'),
    ('Nutrition experts urge people to reduce sugar and salt intake', 'health'),
    ('Researchers release open source library for machine learning developers', 'technology'),
    ('Developers praise the latest programming language update and new compiler', 'technology'),
    ('Manufacturers cut forecasts as supply costs and tariffs rise', 'business'),
    ('Oil prices fall as global demand weakens and exports rise', 'business'),
    ('Stock market closes higher as investors cheer strong quarterly earnings', 'business'),
    ('Startup launches cloud platform to simplify software deployment', 'technology'),
    ('Doctors recommend new vaccine for children to prevent seasonal flu', 'health'),
    ('Hockey side defeats rivals in overtime to top the standings', 'sports'),
    ('Company reports record profit and plans to hire more staff', 'business'),
    ('Clinic offers free screening camp for cancer and blood pressure', 'health'),
    ('Chief minister inaugurates welfare scheme for farmers', 'politics'),
    ('Star striker scores twice as the club advances to the cup semi-final', 'sports'),
    ('Local football team wins the league title after a dramatic penalty shootout', 'sports'),
    ('Hospital opens specialised clinic for heart disease patients', 'health'),
    ('Tech giant unveils new smartphone with faster processor and better camera', 'technology'),
    ('Bank shares rally after merger announcement with rival lender', 'business'),
    ('Researchers develop new treatment for diabetes with fewer side effects', 'health'),
    ('Data center expansion boosts demand for high speed network hardware', 'technology'),
    ('Basketball team extends winning streak to ten games this season', 'sports'),
    ('Study links regular exercise and balanced diet to longer life', 'health'),
    ('Coach praises players after the team clinches the championship', 'sports'),
    ('Tennis champion survives five-set thriller to reach the final', 'sports'),
    ('Central bank holds interest rates steady to curb inflation', 'business'),
    ('Prime minister announces cabinet reshuffle ahead of the election', 'politics'),
    ('Chipmaker announces next generation processor for laptops and servers', 'technology'),
]

def load_sample():
    """Built-in demo data, so the app needs no extra files."""
    return [t for t, _ in SAMPLE_DATA], [l for _, l in SAMPLE_DATA]


@st.cache_resource
def load_model(mtime):
    return joblib.load(MODEL_PATH)


def get_probs(pipe, texts):
    clf = pipe.named_steps["clf"]
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(texts)
    d = pipe.decision_function(texts)
    if d.ndim == 1:
        d = np.vstack([-d, d]).T
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def top_words(pipe, text, class_idx, n=8):
    """Words that pushed the prediction toward the chosen class (linear models)."""
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return None
    vec = pipe.named_steps["tfidf"].transform([text])
    coef = clf.coef_
    w = coef[0] if coef.shape[0] == 1 else coef[class_idx]
    if coef.shape[0] == 1 and class_idx == 0:
        w = -w
    contrib = vec.multiply(w).toarray()[0]
    vocab = pipe.named_steps["tfidf"].get_feature_names_out()
    idx = np.argsort(contrib)[::-1][:n]
    idx = [i for i in idx if contrib[i] > 0]
    return pd.DataFrame({"word": vocab[idx], "influence": contrib[idx]}) if idx else None


def train_from(texts, labels):
    min_df = 1 if len(texts) < 1000 else 2
    X_tr, X_te, y_tr, y_te = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=RANDOM_STATE)
    rows, fitted = [], {}
    for name, pipe in candidate_models(min_df).items():
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        rows.append({"Algorithm": name,
                     "Accuracy": round(accuracy_score(y_te, pred), 4),
                     "Macro-F1": round(f1_score(y_te, pred, average="macro"), 4)})
        fitted[name] = pipe
    res = pd.DataFrame(rows).sort_values("Macro-F1", ascending=False)
    best = res.iloc[0]["Algorithm"]
    final = candidate_models(min_df)[best]
    final.fit(texts, labels)          # refit best on all data
    joblib.dump(final, MODEL_PATH)
    return res, best


# ---------------------------------------------------------------- sidebar
st.sidebar.title("📰 News Classifier")
st.sidebar.caption("TF-IDF + classical ML (Naive Bayes, Logistic Regression, Linear SVM, SGD)")

st.sidebar.subheader("Train a model")
src = st.sidebar.radio("Training data", ["Sample CSV (demo)", "Upload my CSV"])
upload = None
if src == "Upload my CSV":
    upload = st.sidebar.file_uploader("CSV with 'text' and 'label' columns", type="csv")

if st.sidebar.button("🚀 Train", use_container_width=True):
    try:
        if src == "Upload my CSV":
            if upload is None:
                st.sidebar.error("Please upload a CSV first.")
                st.stop()
            df = pd.read_csv(upload).dropna(subset=["text", "label"])
            texts, labels = df["text"].astype(str).tolist(), df["label"].astype(str).tolist()
        else:
            texts, labels = load_sample()
        with st.spinner("Training 5 algorithms..."):
            res, best = train_from(texts, labels)
        st.session_state["train_result"] = (res, best, len(texts))
        load_model.clear()
        st.sidebar.success(f"Done. Best: {best}")
    except Exception as e:
        st.sidebar.error(f"Training failed: {e}")

# ---------------------------------------------------------------- main
st.title("News Classification System")

if "train_result" in st.session_state:
    res, best, n = st.session_state["train_result"]
    with st.expander(f"Latest training results ({n} articles) - best: {best}", expanded=False):
        st.dataframe(res, hide_index=True, use_container_width=True)

if not MODEL_PATH.exists():
    st.info("No trained model yet. Click **Train** in the sidebar "
            "(the demo sample works offline), or run "
            "`python news_classifier.py train` in the terminal.")
    st.stop()

pipe = load_model(MODEL_PATH.stat().st_mtime)
classes = list(pipe.named_steps["clf"].classes_)
algo = type(pipe.named_steps["clf"]).__name__
st.caption(f"Model: **{algo}** | Categories: {', '.join(classes)}")

tab1, tab2 = st.tabs(["Single article", "Batch (CSV)"])

with tab1:
    st.write("Try a sample:")
    cols = st.columns(len(SAMPLES))
    for col, (name, txt) in zip(cols, SAMPLES.items()):
        if col.button(name, use_container_width=True):
            st.session_state["article"] = txt

    text = st.text_area("Paste a news article or headline", key="article", height=180)

    if st.button("Classify", type="primary"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            probs = get_probs(pipe, [text])[0]
            order = np.argsort(probs)[::-1]
            top = order[0]
            c1, c2 = st.columns([1, 2])
            with c1:
                st.metric("Predicted category", classes[top].title())
                st.metric("Confidence", f"{probs[top]:.1%}")
            with c2:
                chart = pd.DataFrame({"category": [classes[i] for i in order],
                                      "probability": [probs[i] for i in order]}).set_index("category")
                st.bar_chart(chart)
            words = top_words(pipe, text, top)
            if words is not None:
                st.subheader("Words that drove this prediction")
                st.dataframe(words, hide_index=True, use_container_width=True)

with tab2:
    st.write("Upload a CSV with a **text** column to classify many articles at once.")
    f = st.file_uploader("CSV file", type="csv", key="batch")
    if f is not None:
        df = pd.read_csv(f)
        if "text" not in df.columns:
            st.error("The CSV needs a 'text' column.")
        else:
            texts = df["text"].fillna("").astype(str).tolist()
            probs = get_probs(pipe, texts)
            df["predicted_category"] = [classes[i] for i in probs.argmax(axis=1)]
            df["confidence"] = probs.max(axis=1).round(3)
            st.dataframe(df, use_container_width=True)
            st.bar_chart(df["predicted_category"].value_counts())
            buf = io.StringIO()
            df.to_csv(buf, index=False)
            st.download_button("Download results", buf.getvalue(),
                               "predictions.csv", "text/csv")