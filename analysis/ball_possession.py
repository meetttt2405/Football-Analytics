import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
from tracker_pipeline import VISUAL
import match_settings as ms

import pandas as pd
import numpy as np

# Load tracking datasets
players = pd.read_csv(
    str(cfg.DATA_DIR / 'stabilized_player_tracking.csv')
)

ball = pd.read_csv(
    str(cfg.DATA_DIR / 'ball_tracking_v3.csv')
)

# Initial experimental threshold in pixels
MAX_DISTANCE = 30

# Manually identified goal event
# Out-of-play intervals are optional per-video metadata.

possession_data = []

print("Calculating ball possession...")

for _, ball_row in ball.iterrows():

    frame = int(ball_row["Frame"])

    bx = ball_row["Ball_X"]
    by = ball_row["Ball_Y"]

    status = ball_row["Status"]

    possession_team = "Unknown"
    player_id = None
    distance = None

    # Exclude goal and celebration
    if ms.is_out_of_play(frame):

        possession_team = "Out of Play"

    # Use visual candidates, excluding predictions and interpolation
    elif (
        status in VISUAL
        and pd.notna(bx)
        and pd.notna(by)
    ):

        current_players = players[
            players["Frame"] == frame
        ].copy()

        current_players = current_players.dropna(
            subset=["X", "Y", "Team"]
        )

        if not current_players.empty:

            # Calculate Euclidean distance
            current_players["Distance"] = np.sqrt(
                (current_players["X"] - bx) ** 2
                + (current_players["Y"] - by) ** 2
            )

            # Find nearest player
            nearest = current_players.loc[
                current_players["Distance"].idxmin()
            ]

            distance = float(nearest["Distance"])

            # Assign possession
            if distance <= MAX_DISTANCE:

                possession_team = nearest["Team"]
                player_id = int(nearest["Player_ID"])

    possession_data.append({
        "Frame": frame,
        "Time": ball_row["Time"],
        "Player_ID": player_id,
        "Possession_Team": possession_team,
        "Distance_Pixels": distance,
        "Ball_Status": status
    })

# Create possession dataset
result = pd.DataFrame(possession_data)

result.to_csv(
    str(cfg.DATA_DIR / 'ball_possession.csv'),
    index=False
)

# Count possession frames
counts = result["Possession_Team"].value_counts()

blue = counts.get(ms.team_name('Blue'), 0)
white = counts.get(ms.team_name('White'), 0)

unknown = counts.get("Unknown", 0)
out_of_play = counts.get("Out of Play", 0)

total_valid = blue + white

print("\nPossession Results:")
print(counts)

if total_valid > 0:

    blue_percentage = blue / total_valid * 100
    white_percentage = white / total_valid * 100

    print("\nTeam Possession:")

    print(ms.team_name('Blue') + ':',
          round(blue_percentage, 2), "%")

    print(ms.team_name('White') + ':',
          round(white_percentage, 2), "%")

print("\nTotal frames:", len(result))
print("Assigned frames:", total_valid)
print("Unknown frames:", unknown)
print("Out-of-play frames:", out_of_play)

if total_valid + unknown > 0:

    coverage = total_valid / (total_valid + unknown) * 100

    print("Possession coverage:",
          round(coverage, 2), "%")

print("\nPossession dataset saved successfully!")