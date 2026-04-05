import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss
import joblib

import sys
# sys.path.append('/home/abrar/Desktop/Abrar/WelauchAssignment/Synthetic/')
# from src.features import create_features


sys.path.append(os.path.abspath("."))
from src.features import create_features

#Load data
df = pd.read_csv("data/synthetic_games.csv")
df = create_features(df)


df = df.sort_values("match_date")

split_date = "2023-01-01"

#splitting
train_df = df[df["match_date"] < split_date]
test_df = df[df["match_date"] >= split_date]


#
features = ["team_a_winrate", "team_b_winrate", "winrate_diff"]

X_train = train_df[features]
y_train = train_df["home_win"]

X_test = test_df[features]
y_test = test_df["home_win"]



baseline_model = LogisticRegression()
baseline_model.fit(X_train, y_train)

joblib.dump(baseline_model, "model/logistic_regression.pkl")

baseline_preds = baseline_model.predict(X_test)
baseline_probs = baseline_model.predict_proba(X_test)[:, 1]



model = GradientBoostingClassifier()
model.fit(X_train, y_train)

preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]




print("=== Baseline Model ===")
print("Accuracy:", accuracy_score(y_test, baseline_preds))
print("Log Loss:", log_loss(y_test, baseline_probs))

print("\n=== Gradient Boosting ===")
print("Accuracy:", accuracy_score(y_test, preds))
print("Log Loss:", log_loss(y_test, probs))



# joblib.dump(model, "model/model.pkl")
joblib.dump(model, "model/gradient_boosting.pkl")
print("Model saved successfully!")