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

    # Create dataframe
    df = pd.DataFrame([{
        "team_a_wins_before": team_a["wins"],
        "team_a_losses_before": team_a["losses"],
        "team_b_wins_before": team_b["wins"],
        "team_b_losses_before": team_b["losses"],
    }])

    # Feature engineering
    df = create_features(df)

    features = ["team_a_winrate", "team_b_winrate", "winrate_diff"]
    X = df[features]

    # CASE 1- Baseline heuristic
    baseline_prob = 0.6  # simple home advantage

    # CASE 2- Logistic Regression 
    lr_prob = lr_model.predict_proba(X)[0][1]

    # CASE 3- Gradient Boosting 
    gb_prob = gb_model.predict_proba(X)[0][1]

    # CASE 4- Optimistic 
    optimistic_prob = min(gb_prob + 0.05, 0.95)

    # CASE 5- Conservative
    conservative_prob = max(gb_prob - 0.05, 0.05)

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
        ]
    }