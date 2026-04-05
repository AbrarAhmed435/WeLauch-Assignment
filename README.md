# 🏆 ML Prediction Service — WeLaunch Assignment

## 🚀 Overview

This project implements an end-to-end machine learning system that predicts the probability of a home team (**team_a**) winning against an away team (**team_b**).

The system includes:

* Synthetic data pipeline
* Real-world NBA dataset pipeline
* Feature engineering
* Model training and evaluation
* FastAPI-based prediction service
* News sentiment integration

The goal is to prioritize **clarity, correctness, and practical system design** over model complexity.

---

# 🧪 Approach 1: Synthetic Data

## 📊 Data

A synthetic dataset was generated based on the assignment schema.

It simulates realistic match behavior:

* Team strength derived from win/loss history
* Probabilistic outcomes
* Built-in home advantage

---

## 🔧 Feature Engineering

* `team_a_winrate`
* `team_b_winrate`
* `winrate_diff` (primary signal)

---

## 🤖 Models

### Baseline

* Logistic Regression

### Improved Model

* Gradient Boosting Classifier

> Gradient boosting captures non-linear relationships better than linear models.

---

## 📈 Evaluation

* Accuracy
* Log Loss


| Model               | Accuracy | Log Loss |
| ------------------- | -------- | -------- |
| Logistic Regression | ~0.736    | ~0.543    |
| Gradient Boosting   | ~0.726    | ~0.587   |

---

### Split Strategy

* Time-based split (past → train, future → test)

---

## 🧪 Observations

* Simple features were sufficient due to synthetic data design
* Additional features did not improve performance

---

# 🏀 Approach 2: Real NBA Dataset

## 📊 Dataset

A public NBA dataset (via nba_api / Kaggle) was used.

### Key columns:

* `GAME_DATE_EST`
* `HOME_TEAM_ID`
* `VISITOR_TEAM_ID`
* `HOME_TEAM_WINS`

---

## 🔄 Data Transformation

Since raw data does not include pre-match stats:

* Matches were sorted chronologically
* Team histories (wins/losses) were tracked
* Features were computed **before each match**

Generated:

* `team_a_wins_before`
* `team_a_losses_before`
* `team_b_wins_before`
* `team_b_losses_before`

---

## 🔧 Features

Same as synthetic:

* Win rates
* Win rate difference

---

## 📈 Evaluation

| Model               | Accuracy | Log Loss |
| ------------------- | -------- | -------- |
| Logistic Regression | ~0.55    | ~0.69    |
| Gradient Boosting   | ~0.55    | ~0.69    |

---

## 🧠 Key Observations

* Performance is lower than synthetic data
* Real-world data is noisy and complex
* Limited features restrict model performance

> Feature quality is the primary bottleneck rather than model complexity.

---

# 🌐 API Design

## Endpoint

```bash
POST /predict
```

---

## Input

* Team A (home)
* Team B (away)
* Optional news articles

---

## Output

Multiple prediction cases:

* Baseline heuristic
* Logistic regression
* Gradient boosting
* Optimistic scenario
* Conservative scenario
* Sentiment-adjusted prediction

---

## 📰 News Sentiment

* Uses TextBlob
* Extracts polarity (-1 to +1)
* Adjusts model prediction

---

# 🧪 Sample Input

```json
{
  "match_date": "2024-01-01",
  "team_a": {
    "name": "Lakers",
    "wins": 12,
    "losses": 5
  },
  "team_b": {
    "name": "Warriors",
    "wins": 10,
    "losses": 7
  },
  "newsContext": {
    "recentArticles": [
      {
        "text": "Lakers are in great form and their star player delivered an outstanding performance."
      },
      {
        "text": "Warriors are struggling with injuries and poor defense."
      }
    ]
  }
}
```

---

## 🧪 Example Response

```json
{
  "cases": [
    {"case": "baseline_home_advantage", "team_a_win_prob": 0.6},
    {"case": "logistic_regression", "team_a_win_prob": 0.72},
    {"case": "gradient_boosting", "team_a_win_prob": 0.76},
    {"case": "optimistic", "team_a_win_prob": 0.81},
    {"case": "conservative", "team_a_win_prob": 0.71},
    {"case": "with_sentiment", "team_a_win_prob": 0.83}
  ]
}
```

---

# 🛠️ How to Run

## 1. Clone repo

```bash
git clone git@github.com:AbrarAhmed435/WeLauch-Assignment.git
cd WeLauch-Assignment
```

---

## 2. Setup environment

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## 🔹 Run Synthetic Pipeline

```bash
cd Synthetic
python src/generate_data.py
python src/train.py
```

---

## 🔹 Run Real Dataset Pipeline

```bash
cd Real_NBA_Dataset
python src/build_real_dataset.py
python src/train.py
```

---

## 🔹 Run API

```bash
uvicorn app.main:app --reload
```

Open:

```
http://127.0.0.1:8000/docs
```

---

# ⚠️ Assumptions

* Team strength approximated via win/loss history
* Home team has advantage
* Sentiment is simplified

---

# 🚧 Limitations

* Limited feature set
* No player-level data
* Basic sentiment analysis

---

# 🚀 Future Improvements

* Add player-level statistics
* Include recent form (last N matches)
* Use advanced models (XGBoost, DL)
* Improve sentiment using transformers

---

# 💡 Final Note

This project demonstrates a **complete ML system pipeline**, balancing simplicity, correctness, and real-world applicability.
