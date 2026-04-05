import pandas as pd
import numpy as np


def generate_synthetic_data(n_samples=1000):
    np.random.seed(42)

    data = []

    for i in range(n_samples):
        # Match date (important for time split later)
        match_date = pd.Timestamp("2020-01-01") + pd.Timedelta(days=i)

        # Generate team stats
        team_a_wins = np.random.randint(0, 50)
        team_a_losses = np.random.randint(0, 50)

        team_b_wins = np.random.randint(0, 50)
        team_b_losses = np.random.randint(0, 50)

        # Avoid division by zero
        a_total = team_a_wins + team_a_losses + 1
        b_total = team_b_wins + team_b_losses + 1

        # Compute strength (win rate)
        team_a_winrate = team_a_wins / a_total
        team_b_winrate = team_b_wins / b_total

        # Base probability (difference in strength)
        prob = 0.5 + (team_a_winrate - team_b_winrate)

        # Add home advantage (Team A is always home)
        prob += 0.05

        # Clamp probability
        prob = np.clip(prob, 0.1, 0.9)

        # Simulate outcome
        home_win = np.random.rand() < prob

        data.append([
            match_date,
            team_a_wins,
            team_a_losses,
            team_b_wins,
            team_b_losses,
            int(home_win)
        ])

    df = pd.DataFrame(data, columns=[
        "match_date",
        "team_a_wins_before",
        "team_a_losses_before",
        "team_b_wins_before",
        "team_b_losses_before",
        "home_win"
    ])

    return df


if __name__ == "__main__":
    df = generate_synthetic_data(2000)
    print("Shape:",df.shape)
    print(df.head())
    df.to_csv("data/synthetic_games.csv", index=False)
    print("Synthetic dataset generated successfully!")