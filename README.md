#  ML Prediction Service — WeLaunch Assignment

##  Overview

This project implements an end-to-end machine learning system that predicts the probability of a home team (team_a) winning against an away team (team_b).

The system includes:

* Synthetic data pipeline
* Feature engineering
* Model training and evaluation
* FastAPI-based prediction service
* News sentiment integration

The goal was to prioritize clarity, correctness, and practical system design over model complexity.

---

# 🧪 Synthetic Data Approach

##  Data

Since no dataset was provided directly, I generated a synthetic dataset following the schema described in the assignment.

The dataset simulates realistic match outcomes where:

* Team strength is based on win/loss history
* Match outcomes are probabilistic (not deterministic)
* Home team has a slight advantage

---

##  Feature Engineering

Key features used:

* `team_a_winrate`
* `team_b_winrate`
* `winrate_diff` (primary signal)

I focused on relative team strength rather than raw statistics, as match outcomes depend more on comparative performance.

---

## 🤖 Models

### Baseline Model

* Logistic Regression

### Improved Model

* Gradient Boosting Classifier

Justification:

> Gradient boosting captures non-linear relationships and interactions better than linear models.

---

## 📊 Evaluation

* Accuracy
* Log Loss

### Split Strategy

A **time-based split** was used:

* Train on past matches
* Test on future matches

> This simulates real-world prediction and prevents data leakage.

---

## 🧪 Feature Experimentation

I experimented with additional features such as:

* Total games played
* Win rate ratios

However, these did not improve performance because the synthetic data is primarily driven by win rate difference.

> This highlights that adding features without new information can introduce noise.

---

## ⚠️ Data Leakage Consideration

Potential leakage sources:

* Using post-match statistics
* Using season totals including future matches

To prevent leakage:

* Only pre-match features were used
* Time-based splitting ensured no future information was included

---

# 🌐 API Design

### Endpoint

```id="v1y7h3"
POST /predict
```

### Input

* Team A (home)
* Team B (away)
* Optional news articles

### Output

* Multiple prediction cases (probabilities + metadata)

---

## 🔍 Case-Based Predictions

The API returns multiple "cases" to represent different perspectives:

* Baseline heuristic (home advantage)
* Logistic regression prediction
* Gradient boosting prediction
* Optimistic scenario
* Conservative scenario
* Sentiment-adjusted prediction

This design reflects uncertainty and provides richer insights rather than a single prediction.

---

## 📰 News Sentiment Integration

News articles are analyzed using TextBlob to extract sentiment.

Process:

1. Extract article text
2. Assign articles to teams via keyword matching
3. Compute sentiment score (-1 to +1)
4. Use sentiment difference to adjust prediction

> This captures external factors such as team morale and media perception.

---

## 🛠️ How to Run

### 1. Create environment

```id="r0t3bd"
python -m venv synthetic
source synthetic/bin/activate
```

### 2. Install dependencies

```id="m6b4ke"
pip install -r requirements.txt
```

### 3. Generate dataset

```id="b3k6mn"
python src/generate_data.py
```

### 4. Train model

```id="r9z8ka"
python src/train.py
```

### 5. Run API

```id="n8f2vt"
uvicorn app.main:app --reload
```

### 6. Test

Open:

```id="t5k1cj"
http://127.0.0.1:8000/docs
```

---

## ⚠️ Assumptions

* Team strength is approximated using historical win/loss data
* Home team has a natural advantage
* News sentiment is simplified

---
## 🧪 Sample Input

You can test the API using the following JSON payload:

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
        "text": "Warriors are struggling with injuries and poor defense in recent games."
      },
      {
        "text": "Lakers coach praised the team's strong chemistry and confidence."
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
    {
      "case": "baseline_home_advantage",
      "team_a_win_prob": 0.6,
      "team_b_win_prob": 0.4
    },
    {
      "case": "logistic_regression",
      "team_a_win_prob": 0.72,
      "team_b_win_prob": 0.28
    },
    {
      "case": "gradient_boosting",
      "team_a_win_prob": 0.76,
      "team_b_win_prob": 0.24
    },
    {
      "case": "optimistic",
      "team_a_win_prob": 0.81,
      "team_b_win_prob": 0.19
    },
    {
      "case": "conservative",
      "team_a_win_prob": 0.71,
      "team_b_win_prob": 0.29
    },
    {
      "case": "with_sentiment",
      "team_a_win_prob": 0.83,
      "team_b_win_prob": 0.17
    }
  ]
}
```


## 💡 Final Note

This project focuses on building a **simple, reliable, and explainable ML system**, aligning with the assignment’s emphasis on clarity and sound judgment.
