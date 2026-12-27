import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import match_settings as ms

import pandas as pd
import numpy as np

# Load real-world coordinates
players = pd.read_csv(
    str(cfg.DATA_DIR / 'player_coordinates_meters.csv')
)

ball = pd.read_csv(
    str(cfg.DATA_DIR / 'ball_coordinates_meters.csv')
).sort_values("Frame")

MAX_DISTANCE = 2.5
CONTESTED_MARGIN = 0.5
MIN_FRAMES = 3
# Out-of-play intervals are optional per-video metadata.

results = []

print("Starting advanced possession analysis...")

for _, row in ball.iterrows():

    frame = int(row["Frame"])

    bx = row["Ball_X_m"]
    by = row["Ball_Y_m"]

    team = "Unknown"
    player_id = None
    distance = None

    # Exclude goal celebration
    if ms.is_out_of_play(frame):

        team = "Out of Play"

    elif (
        row["Status"] in ["Detected", "Recovered"]
        and pd.notna(bx)
        and pd.notna(by)
    ):

        current = players[
            players["Frame"] == frame
        ].dropna(
            subset=["X_m", "Y_m", "Team"]
        ).copy()

        if not current.empty:

            # Calculate distance in metres
            current["Distance"] = np.hypot(
                current["X_m"] - bx,
                current["Y_m"] - by
            )

            current = current.sort_values("Distance")

            nearest = current.iloc[0]

            distance = float(nearest["Distance"])

            # Find closest opponent
            opponents = current[
                current["Team"] != nearest["Team"]
            ]

            if distance <= MAX_DISTANCE:

                if not opponents.empty:

                    opponent_distance = float(
                        opponents.iloc[0]["Distance"]
                    )

                else:
                    opponent_distance = np.inf

                # Check contested possession
                if (
                    opponent_distance <= MAX_DISTANCE
                    and opponent_distance - distance
                    <= CONTESTED_MARGIN
                ):

                    team = "Contested"

                else:

                    team = nearest["Team"]
                    player_id = int(nearest["Player_ID"])

            else:

                team = "Loose Ball"

    results.append({
        "Frame": frame,
        "Time": row["Time"],
        "Player_ID": player_id,
        "Raw_Team": team,
        "Distance_m": distance,
        "Ball_Status": row["Status"]
    })

result = pd.DataFrame(results)

# Temporal consistency
result["Possession_Team"] = result["Raw_Team"]

segments = (
    result["Raw_Team"].ne(result["Raw_Team"].shift())
    | result["Frame"].diff().ne(1)
).cumsum()

for _, group in result.groupby(segments):

    team = group["Raw_Team"].iloc[0]

    if team in [ms.team_name('Blue'), ms.team_name('White')] and len(group) < MIN_FRAMES:

        result.loc[
            group.index, "Possession_Team"
        ] = "Unknown"

        result.loc[
            group.index, "Player_ID"
        ] = np.nan

# Save dataset
result.to_csv(
    str(cfg.DATA_DIR / 'advanced_possession.csv'),
    index=False
)

# Calculate statistics
counts = result["Possession_Team"].value_counts()

blue = counts.get(ms.team_name('Blue'), 0)
white = counts.get(ms.team_name('White'), 0)

assigned = blue + white

active = (
    result["Possession_Team"] != "Out of Play"
).sum()

print("\nAdvanced Possession Results:")
print(counts)

if assigned > 0:

    print("\nTeam Possession:")

    print(
        ms.team_name('Blue') + ':',
        round(blue / assigned * 100, 2), "%"
    )

    print(
        ms.team_name('White') + ':',
        round(white / assigned * 100, 2), "%"
    )

print("\nTotal frames:", len(result))
print("Active frames:", active)
print("Assigned frames:", assigned)

if active > 0:

    print(
        "Possession coverage:",
        round(assigned / active * 100, 2), "%"
    )

print("\nPrevious coverage: 36%")
print("Advanced possession dataset saved!")
