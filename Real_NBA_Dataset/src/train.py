import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss
import joblib


# sys.path.append('/home/abrar/Desktop/Abrar/WelauchAssignment/Synthetic/')
import sys
import os

sys.path.append(os.path.abspath("."))
from src.features import create_features


# Load data
df = pd.read_csv("data/nba_processed.csv")
df = create_features(df)

# Sort by date
df = df.sort_values("match_date")

# Split (time-based)
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx]
test_df = df.iloc[split_idx:]

print("Train size:", len(train_df))
print("Test size:", len(test_df))

# Features
features = ["team_a_winrate", "team_b_winrate", "winrate_diff"]

X_train = train_df[features]
y_train = train_df["home_win"]

X_test = test_df[features]
y_test = test_df["home_win"]

# Baseline model
baseline_model = LogisticRegression()
baseline_model.fit(X_train, y_train)

joblib.dump(baseline_model, "model/logistic_regression.pkl")

baseline_preds = baseline_model.predict(X_test)
baseline_probs = baseline_model.predict_proba(X_test)[:, 1]

# Gradient Boosting
model = GradientBoostingClassifier()
model.fit(X_train, y_train)

preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]

# Evaluation
print("=== Baseline Model ===")
print("Accuracy:", accuracy_score(y_test, baseline_preds))
print("Log Loss:", log_loss(y_test, baseline_probs))

print("\n=== Gradient Boosting ===")
print("Accuracy:", accuracy_score(y_test, preds))
print("Log Loss:", log_loss(y_test, probs))

# Save model
joblib.dump(model, "model/gradient_boosting.pkl")
print("Model saved successfully!")