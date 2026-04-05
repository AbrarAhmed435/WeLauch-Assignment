import pandas as pd


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ----------------------------
    # 1. Win rates (core strength)
    # ----------------------------
    df["team_a_winrate"] = df["team_a_wins_before"] / (
        df["team_a_wins_before"] + df["team_a_losses_before"] + 1
    )

    df["team_b_winrate"] = df["team_b_wins_before"] / (
        df["team_b_wins_before"] + df["team_b_losses_before"] + 1
    )

    # ----------------------------
    # 2. Relative strength (MOST IMPORTANT)
    # ----------------------------
    df["winrate_diff"] = df["team_a_winrate"] - df["team_b_winrate"]

    # ----------------------------
    # 3. Experience (total matches)
    # ----------------------------
    df["team_a_total_games"] = (
        df["team_a_wins_before"] + df["team_a_losses_before"]
    )

    df["team_b_total_games"] = (
        df["team_b_wins_before"] + df["team_b_losses_before"]
    )

    # ----------------------------
    # 4. Experience difference
    # ----------------------------
    df["total_games_diff"] = (
        df["team_a_total_games"] - df["team_b_total_games"]
    )

    # ----------------------------
    # 5. Winrate ratio (non-linear signal)
    # ----------------------------
    df["winrate_ratio"] = df["team_a_winrate"] / (
        df["team_b_winrate"] + 1e-5
    )

    return df