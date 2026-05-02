# 🧠 Emotion Detection from Text

> Classify human emotions from raw text using classical NLP and machine learning — trained on 416K+ real-world samples across 6 emotion categories.

---

## 📌 Overview

This project builds an end-to-end **text-based emotion detection pipeline** using Natural Language Processing (NLP) and supervised machine learning. Given a piece of text (e.g., a sentence or short paragraph), the model predicts the underlying emotion expressed by the writer.

The project covers the full ML workflow: data exploration, preprocessing, feature engineering via TF-IDF, model training across multiple classifiers, evaluation, and deployment-ready model serialization.

---

## 🎯 Emotion Classes

The dataset contains **6 labeled emotion categories**:

| Label | Emotion     |
|-------|-------------|
| 0     | Sadness     |
| 1     | Joy         |
| 2     | Love        |
| 3     | Anger       |
| 4     | Fear        |
| 5     | Surprise    |

---

## 📂 Dataset

- **Source:** CSV file with 416,809 text samples
- **Columns:** `text` (raw input), `label` (emotion class)
- **Size:** 416,809 rows × 3 columns
- **Missing Values:** None (verified via null checks)

---

## 🔧 Tech Stack

| Tool / Library       | Purpose                          |
|----------------------|----------------------------------|
| `pandas`             | Data loading & manipulation      |
| `matplotlib`         | Data visualization               |
| `scikit-learn`       | TF-IDF, ML models, evaluation    |
| `xgboost`            | Gradient boosting classifier     |
| `pickle`             | Model serialization              |
| `Jupyter Notebook`   | Development environment          |

---

## 🚀 Pipeline

```
Raw Text CSV
     │
     ▼
Data Loading & Exploration
     │
     ▼
Null Value Handling & Cleaning
     │
     ▼
Label Distribution Visualization
     │
     ▼
TF-IDF Vectorization
     │
     ▼
Train / Test Split
     │
     ├──▶ Logistic Regression  ──▶ classification_report
     ├──▶ XGBoost              ──▶ classification_report
     ├──▶ Random Forest        ──▶ classification_report
     └──▶ KNN                  ──▶ accuracy_score
     │
     ▼
Best Model Saved via Pickle
     │
     ▼
Real-time Emotion Prediction (input → emotion label)
```

---

## 🤖 Models Trained

### 1. Logistic Regression *(Best Model — Serialized)*
- Vectorizer: TF-IDF
- Saved as: `logistic_regression_model.pkl` + `tfidf_vectorizer.pkl`
- Used for real-time inference via `predict_emotion()`

### 2. XGBoost
- Config: `max_depth=6`, `eta=0.3`, `objective=multi:softmax`
- Trained for 100 rounds
- Evaluated with `merror` metric

### 3. Random Forest
- `n_estimators=1000`, `random_state=42`
- Evaluated with `classification_report`

### 4. K-Nearest Neighbors (KNN)
- Default hyperparameters
- Evaluated with `accuracy_score`

---

## 📊 Evaluation

Each model is evaluated using:
- `classification_report` — precision, recall, F1-score per class
- `accuracy_score` — overall prediction accuracy

---

## 🔮 Real-Time Inference

After training, the Logistic Regression model can be used to predict emotion from any new text:

```python
import pickle

# Load model and vectorizer
with open('logistic_regression_model.pkl', 'rb') as f:
    clf = pickle.load(f)

with open('tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

def predict_emotion(input_text):
    vectorized = vectorizer.transform([input_text])
    return clf.predict(vectorized)[0]

# Example
print(predict_emotion("I feel so lost and helpless today"))
# Output: 0 (Sadness)
```

---

## 📁 Repository Structure

```
emotion-detection/
│
├── Emotional_Detection.ipynb     # Main notebook (full pipeline)
├── logistic_regression_model.pkl # Trained LR model (after running notebook)
├── tfidf_vectorizer.pkl          # Fitted TF-IDF vectorizer
├── text.csv                      # Dataset (add manually)
└── README.md                     # Project documentation
```

---

## ⚙️ Setup & Usage

### 1. Clone the repository
```bash
git clone https://github.com/your-username/emotion-detection.git
cd emotion-detection
```

### 2. Install dependencies
```bash
pip install pandas matplotlib scikit-learn xgboost
```

### 3. Add the dataset
Place your `text.csv` file in the project root (or update the path in the notebook).

### 4. Run the notebook
```bash
jupyter notebook Emotional_Detection.ipynb
```

---

## 📌 Key Highlights

- ✅ Trained on **416,809** real-world text samples
- ✅ Covers **6 distinct emotion classes**
- ✅ Benchmarks **4 different ML classifiers**
- ✅ Production-ready model serialized with `pickle`
- ✅ Clean, zero-null dataset verified programmatically

---

## 🏷️ Topics

`nlp` `emotion-detection` `text-classification` `tfidf` `logistic-regression` `xgboost` `random-forest` `knn` `machine-learning` `python` `jupyter-notebook` `sentiment-analysis` `multiclass-classification`

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

> Built with 🐍 Python · scikit-learn · XGBoost · Jupyter
