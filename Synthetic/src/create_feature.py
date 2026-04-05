import pandas as pd
from features import create_features

df = pd.read_csv("/home/abrar/Desktop/Abrar/WelauchAssignment/Synthetic/data/synthetic_games.csv")
df = create_features(df)

print(df.head())