# News Classification System (Machine Learning)

Classifies news articles into categories using **classical machine learning only**
(TF-IDF features + Naive Bayes / Logistic Regression / Linear SVM / SGD).

## Pipeline
raw text -> TF-IDF (1-2 word n-grams) -> classifier -> category

## Algorithms compared
| Algorithm | Notes |
|---|---|
| Multinomial Naive Bayes | fast baseline |
| Complement Naive Bayes | better for imbalanced classes |
| Logistic Regression | gives probabilities, interpretable |
| Linear SVM | usually best on TF-IDF text |
| SGD Classifier | scales to large datasets |

The best model (by macro-F1) is tuned with grid search, evaluated, and saved.

## Setup (VS Code)
1. Install Python 3.9+ and the VS Code **Python** extension.
2. Open this folder in VS Code (File > Open Folder).
3. Open the terminal (Ctrl+`) and run:

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

## Run
```bash
# Train on 20 Newsgroups (downloads automatically; needs internet once)
python news_classifier.py train

# Quick demo on the tiny included CSV (works offline)
python news_classifier.py train --csv data/sample_news.csv --no-tune

# Train on your own data (CSV with columns: text,label)
python news_classifier.py train --csv data/your_news.csv

# Classify an article
python news_classifier.py predict "Stocks rally as the central bank holds rates"
python news_classifier.py predict --file article.txt
```

You can also use the Run and Debug panel in VS Code: three ready-made
configurations are in `.vscode/launch.json`.

## Web UI (Streamlit)
```bash
pip install -r requirements.txt
streamlit run app.py
```
A browser tab opens at http://localhost:8501. Use the sidebar to train (sample CSV or
your own), then paste an article, click **Classify**, and see the category, confidence
chart and the words that drove the prediction. The **Batch** tab classifies a whole CSV
and lets you download the results.

## Output
- `news_model.joblib` - trained model
- `confusion_matrix.png` - normalized confusion matrix

## Note on the sample CSV
`data/sample_news.csv` has only 40 short headlines, just to check that everything
runs. For meaningful accuracy use a real dataset (for example the Kaggle
"News Category Dataset" or "BBC News") saved as `text,label`.

## Project structure
```
news-classifier/
  news_classifier.py
  app.py                 (Streamlit web UI)
  requirements.txt
  README.md
  data/sample_news.csv
  .vscode/launch.json
  .gitignore
```
