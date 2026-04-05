import pandas as pd


def load_data(path: str):
    df = pd.read_csv(path)

    # Convert date
    df["GAME_DATE_EST"] = pd.to_datetime(df["GAME_DATE_EST"])

    # Sort by date (VERY IMPORTANT)
    df = df.sort_values("GAME_DATE_EST")

    return df


# if __name__ == "__main__":
#     df = load_data("/home/abrar/Downloads/archive(1)/games.csv")

    # print(df.head())
    # print(df.shape)
    
def build_dataset(df):
    team_stats = {}  # stores history

    rows = []

    for _, row in df.iterrows():
        home = row["HOME_TEAM_ID"]
        away = row["VISITOR_TEAM_ID"]

        # Initialize if not seen
        if home not in team_stats:
            team_stats[home] = {"wins": 0, "losses": 0}

        if away not in team_stats:
            team_stats[away] = {"wins": 0, "losses": 0}

        # ----------------------------
        # 1. GET stats BEFORE match
        # ----------------------------
        home_wins = team_stats[home]["wins"]
        home_losses = team_stats[home]["losses"]

        away_wins = team_stats[away]["wins"]
        away_losses = team_stats[away]["losses"]

        # ----------------------------
        # 2. STORE row
        # ----------------------------
        rows.append({
            "match_date": row["GAME_DATE_EST"],
            "team_a_wins_before": home_wins,
            "team_a_losses_before": home_losses,
            "team_b_wins_before": away_wins,
            "team_b_losses_before": away_losses,
            "home_win": row["HOME_TEAM_WINS"]
        })

        # ----------------------------
        # 3. UPDATE stats AFTER match
        # ----------------------------
        if row["HOME_TEAM_WINS"] == 1:
            team_stats[home]["wins"] += 1
            team_stats[away]["losses"] += 1
        else:
            team_stats[home]["losses"] += 1
            team_stats[away]["wins"] += 1

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = load_data("data/games.csv")

    processed_df = build_dataset(df)

    # Save dataset
    processed_df.to_csv("data/nba_processed.csv", index=False)

    print("Saved processed dataset!")