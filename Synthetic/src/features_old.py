import pandas as pd


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Win rates
    df["team_a_winrate"] = df["team_a_wins_before"] / (
        df["team_a_wins_before"] + df["team_a_losses_before"] + 1
    )

    df["team_b_winrate"] = df["team_b_wins_before"] / (
        df["team_b_wins_before"] + df["team_b_losses_before"] + 1
    )

    # Difference feature (VERY IMPORTANT)
    df["winrate_diff"] = df["team_a_winrate"] - df["team_b_winrate"]

    return df