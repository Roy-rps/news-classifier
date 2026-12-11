"""
News Classification System (classical machine learning only)

Pipeline:  raw text -> TF-IDF (word 1-2 grams) -> classifier -> news category

Algorithms compared (all classical ML, no deep learning / LLMs / hand-written rules):
  1. Multinomial Naive Bayes
  2. Complement Naive Bayes   (good for imbalanced text classes)
  3. Logistic Regression
  4. Linear SVM               (usually the best for TF-IDF text)
  5. SGD Classifier           (SVM-style, very fast on large data)

Usage:
  pip install scikit-learn pandas joblib matplotlib

  python news_classifier.py train                       # trains on 20 Newsgroups (auto-download)
  python news_classifier.py train --csv news.csv        # trains on your CSV (columns: text,label)
  python news_classifier.py predict "Messi scores twice in the final"
  python news_classifier.py predict --file article.txt
"""

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

MODEL_PATH = Path("news_model.joblib")
RANDOM_STATE = 42


# ----------------------------------------------------------------------------
# 1. DATA
# ----------------------------------------------------------------------------
# Group the 20 newsgroups into broad news-style categories.
NEWS_CATEGORY_MAP = {
    "alt.atheism": "religion", "soc.religion.christian": "religion",
    "talk.religion.misc": "religion",
    "comp.graphics": "technology", "comp.os.ms-windows.misc": "technology",
    "comp.sys.ibm.pc.hardware": "technology", "comp.sys.mac.hardware": "technology",
    "comp.windows.x": "technology",
    "rec.autos": "autos", "rec.motorcycles": "autos",
    "rec.sport.baseball": "sports", "rec.sport.hockey": "sports",
    "sci.crypt": "science", "sci.electronics": "science",
    "sci.med": "health", "sci.space": "science",
    "misc.forsale": "business",
    "talk.politics.guns": "politics", "talk.politics.mideast": "politics",
    "talk.politics.misc": "politics",
}


def load_20newsgroups(grouped=True):
    from sklearn.datasets import fetch_20newsgroups
    # Strip headers/footers/quotes so the model learns from content, not metadata.
    data = fetch_20newsgroups(subset="all",
                              remove=("headers", "footers", "quotes"))
    texts, labels = data.data, [data.target_names[i] for i in data.target]
    if grouped:
        labels = [NEWS_CATEGORY_MAP[l] for l in labels]
    keep = [i for i, t in enumerate(texts) if len(t.strip()) > 30]
    return [texts[i] for i in keep], [labels[i] for i in keep]


def load_csv(path):
    import pandas as pd
    df = pd.read_csv(path).dropna(subset=["text", "label"])
    return df["text"].astype(str).tolist(), df["label"].astype(str).tolist()


# ----------------------------------------------------------------------------
# 2. MODELS
# ----------------------------------------------------------------------------
def make_pipeline(clf, min_df=2):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),       # words + word pairs ("white house")
            min_df=min_df,            # ignore very rare terms (1 for tiny datasets)
            max_df=0.9,               # ignore terms in >90% of docs
            sublinear_tf=True,        # log-scaled term frequency
            max_features=200_000,
        )),
        ("clf", clf),
    ])


def candidate_models(min_df=2):
    mk = lambda clf: make_pipeline(clf, min_df)
    return {
        "MultinomialNB": mk(MultinomialNB(alpha=0.1)),
        "ComplementNB": mk(ComplementNB(alpha=0.3)),
        "LogisticRegression": mk(
            LogisticRegression(max_iter=1000, C=10, class_weight="balanced")),
        "LinearSVM": mk(
            LinearSVC(C=1.0, class_weight="balanced")),
        "SGD": mk(
            SGDClassifier(loss="modified_huber", alpha=1e-4,
                          class_weight="balanced", random_state=RANDOM_STATE)),
    }


# ----------------------------------------------------------------------------
# 3. TRAIN / EVALUATE
# ----------------------------------------------------------------------------
def train(args):
    if args.csv:
        X, y = load_csv(args.csv)
        print(f"Loaded {len(X)} articles from {args.csv}")
    else:
        print("Loading 20 Newsgroups (downloads on first run)...")
        X, y = load_20newsgroups(grouped=not args.fine)
        print(f"Loaded {len(X)} articles")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {len(X_train)}   Test: {len(X_test)}   "
          f"Classes: {sorted(set(y))}\n")

    # --- compare all algorithms on the test split ---
    results = {}
    min_df = 1 if len(X) < 1000 else 2
    for name, pipe in candidate_models(min_df).items():
        t0 = time.time()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results[name] = {
            "pipe": pipe,
            "acc": accuracy_score(y_test, pred),
            "f1": f1_score(y_test, pred, average="macro"),
            "time": time.time() - t0,
        }
        r = results[name]
        print(f"{name:20s} acc={r['acc']:.4f}  macro-F1={r['f1']:.4f}  "
              f"({r['time']:.1f}s)")

    best_name = max(results, key=lambda n: results[n]["f1"])
    print(f"\nBest baseline: {best_name}")

    # --- tune the best family of model ---
    best_pipe = results[best_name]["pipe"]
    if not args.no_tune and best_name in ("LinearSVM", "LogisticRegression"):
        print("Tuning hyperparameters with 3-fold grid search...")
        grid = {"clf__C": [0.1, 0.5, 1, 5, 10]}
        gs = GridSearchCV(make_pipeline(best_pipe.named_steps["clf"], min_df), grid,
                          cv=3, scoring="f1_macro", n_jobs=-1)
        gs.fit(X_train, y_train)
        print(f"Best params: {gs.best_params_}  (cv F1={gs.best_score_:.4f})")
        best_pipe = gs.best_estimator_

    # --- final report ---
    pred = best_pipe.predict(X_test)
    print("\n=== Final test report ===")
    print(classification_report(y_test, pred, digits=3))

    labels = sorted(set(y))
    cm = confusion_matrix(y_test, pred, labels=labels)
    print("Confusion matrix (rows=true, cols=predicted):")
    print("labels:", labels)
    print(cm)
    try:
        plot_confusion(cm, labels)
    except Exception as e:  # matplotlib is optional
        print(f"(skipped confusion matrix plot: {e})")

    show_top_features(best_pipe)

    # Refit on ALL data so the saved model uses every example.
    best_pipe.fit(X, y)
    joblib.dump(best_pipe, MODEL_PATH)
    print(f"\nSaved model -> {MODEL_PATH.resolve()}")


def plot_confusion(cm, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cmn, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Normalized confusion matrix")
    fig.colorbar(im)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=150)
    print("Saved confusion_matrix.png")


def show_top_features(pipe, n=8):
    """Print the most influential words per category (linear models only)."""
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return
    vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    print("\nTop words per category:")
    coefs = clf.coef_
    if coefs.shape[0] == 1:  # binary case
        coefs = np.vstack([-coefs[0], coefs[0]])
    for cls, row in zip(clf.classes_, coefs):
        print(f"  {cls:12s}: {', '.join(vocab[np.argsort(row)[-n:][::-1]])}")


# ----------------------------------------------------------------------------
# 4. PREDICT
# ----------------------------------------------------------------------------
def predict(args):
    if not MODEL_PATH.exists():
        sys.exit("No trained model found. Run:  python news_classifier.py train")
    pipe = joblib.load(MODEL_PATH)

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8", errors="ignore")
    elif args.text:
        text = " ".join(args.text)
    else:
        sys.exit("Provide text or --file")

    label = pipe.predict([text])[0]
    clf = pipe.named_steps["clf"]
    print(f"Category: {label}")

    # Confidence scores where the model supports it
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba([text])[0]
    elif hasattr(clf, "decision_function"):
        d = pipe.decision_function([text])[0]
        e = np.exp(d - d.max())
        probs = e / e.sum()
    else:
        return
    top = np.argsort(probs)[::-1][:3]
    for i in top:
        print(f"  {clf.classes_[i]:12s} {probs[i]:.1%}")


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="ML news classifier")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train and compare models")
    t.add_argument("--csv", help="CSV with 'text' and 'label' columns")
    t.add_argument("--fine", action="store_true",
                   help="use the original 20 fine-grained newsgroup labels")
    t.add_argument("--no-tune", action="store_true", help="skip grid search")
    t.set_defaults(func=train)

    q = sub.add_parser("predict", help="classify an article")
    q.add_argument("text", nargs="*", help="article text")
    q.add_argument("--file", help="path to a .txt article")
    q.set_defaults(func=predict)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
