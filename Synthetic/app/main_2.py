from fastapi import FastAPI
import joblib
import pandas as pd

from src.features import create_features
from src.sentiment import get_sentiment_score

app = FastAPI()

# Load models
gb_model = joblib.load("model/gradient_boosting.pkl")
lr_model = joblib.load("model/logistic_regression.pkl")


@app.post("/predict")
def predict(data: dict):
    team_a = data["team_a"]
    team_b = data["team_b"]

    # ----------------------------
    # 1. Create DataFrame
    # ----------------------------
    df = pd.DataFrame([{
        "team_a_wins_before": team_a["wins"],
        "team_a_losses_before": team_a["losses"],
        "team_b_wins_before": team_b["wins"],
        "team_b_losses_before": team_b["losses"],
    }])

    # ----------------------------
    # 2. Feature Engineering
    # ----------------------------
    df = create_features(df)

    features = ["team_a_winrate", "team_b_winrate", "winrate_diff"]
    X = df[features]

    # ----------------------------
    # 3. Model Predictions
    # ----------------------------
    lr_prob = lr_model.predict_proba(X)[0][1]
    gb_prob = gb_model.predict_proba(X)[0][1]

    # ----------------------------
    # 4. Baseline Heuristic
    # ----------------------------
    baseline_prob = 0.6  # home advantage assumption

    # ----------------------------
    # 5. Variations (uncertainty)
    # ----------------------------
    optimistic_prob = min(gb_prob + 0.05, 0.95)
    conservative_prob = max(gb_prob - 0.05, 0.05)

    # ----------------------------
    # 6. Sentiment Processing
    # ----------------------------
    articles = data.get("newsContext", {}).get("recentArticles", [])

    team_a_articles = []
    team_b_articles = []

    for article in articles:
        text = article.get("text", "")
        if team_a.get("name", "").lower() in text.lower():
            team_a_articles.append(text)
        elif team_b.get("name", "").lower() in text.lower():
            team_b_articles.append(text)

    team_a_sentiment = get_sentiment_score(team_a_articles)
    team_b_sentiment = get_sentiment_score(team_b_articles)

    sentiment_diff = team_a_sentiment - team_b_sentiment

    # Adjust prediction using sentiment
    sentiment_prob = gb_prob + 0.1 * sentiment_diff
    sentiment_prob = max(min(sentiment_prob, 0.95), 0.05)

    # ----------------------------
    # 7. Final Response (5+ cases)
    # ----------------------------
    return {
        "cases": [
            {
                "case": "baseline_home_advantage",
                "team_a_win_prob": float(baseline_prob),
                "team_b_win_prob": float(1 - baseline_prob),
            },
            {
                "case": "logistic_regression",
                "team_a_win_prob": float(lr_prob),
                "team_b_win_prob": float(1 - lr_prob),
            },
            {
                "case": "gradient_boosting",
                "team_a_win_prob": float(gb_prob),
                "team_b_win_prob": float(1 - gb_prob),
            },
            {
                "case": "optimistic",
                "team_a_win_prob": float(optimistic_prob),
                "team_b_win_prob": float(1 - optimistic_prob),
            },
            {
                "case": "conservative",
                "team_a_win_prob": float(conservative_prob),
                "team_b_win_prob": float(1 - conservative_prob),
            },
            {
                "case": "with_sentiment",
                "team_a_win_prob": float(sentiment_prob),
                "team_b_win_prob": float(1 - sentiment_prob),
            },
        ]
    }