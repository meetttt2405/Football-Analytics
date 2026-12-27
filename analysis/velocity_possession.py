import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import match_settings as ms

import pandas as pd
import numpy as np

# Load datasets
players = pd.read_csv(str(cfg.DATA_DIR / 'player_coordinates_meters.csv'))
ball = pd.read_csv(str(cfg.DATA_DIR / 'ball_coordinates_meters.csv'))
result = pd.read_csv(str(cfg.DATA_DIR / 'advanced_possession.csv'))

result = result.sort_values("Frame").reset_index(drop=True)

# Experimental parameters
MAX_RELATIVE_SPEED = 6.0
MIN_FRAMES = 3
WINDOW = 2

print("Starting velocity-based possession analysis...")

# Preserve previous results
result["Previous_Team"] = result["Possession_Team"]
result["Relative_Speed_ms"] = np.nan

# Merge ball coordinates
result = result.merge(
    ball[["Frame", "Ball_X_m", "Ball_Y_m"]],
    on="Frame",
    how="left",
    validate="one_to_one"
)

# Merge player coordinates
result = result.merge(
    players[["Frame", "Player_ID", "X_m", "Y_m"]],
    on=["Frame", "Player_ID"],
    how="left",
    validate="many_to_one"
)

# Calculate relative position
result["Relative_X"] = (
    result["Ball_X_m"] - result["X_m"]
)

result["Relative_Y"] = (
    result["Ball_Y_m"] - result["Y_m"]
)

# Separate consecutive player possession sequences
segments = (
    result["Player_ID"].ne(result["Player_ID"].shift())
    | result["Previous_Team"].ne(result["Previous_Team"].shift())
    | result["Frame"].diff().ne(1)
).cumsum()

for _, group in result.groupby(segments):

    team = group["Previous_Team"].iloc[0]

    if team not in [ms.team_name('Blue'), ms.team_name('White')]:
        continue

    for i in range(len(group)):

        index = group.index[i]

        # Use nearby frames to reduce measurement noise
        window = group.iloc[
            max(0, i - WINDOW):i + WINDOW + 1
        ]

        window = window.dropna(
            subset=["Relative_X", "Relative_Y", "Time"]
        )

        if len(window) < MIN_FRAMES:

            result.loc[index, "Possession_Team"] = "Unknown"
            continue

        time = window["Time"].to_numpy(dtype=float)
        time = time - time.mean()

        denominator = np.sum(time ** 2)

        if denominator <= 0:
            result.loc[index, "Possession_Team"] = "Unknown"
            continue

        # Estimate relative velocity using linear regression
        vx = np.sum(
            time * window["Relative_X"].to_numpy()
        ) / denominator

        vy = np.sum(
            time * window["Relative_Y"].to_numpy()
        ) / denominator

        relative_speed = np.hypot(vx, vy)

        result.loc[index, "Relative_Speed_ms"] = relative_speed

        # Reject fast relative movement
        if relative_speed > MAX_RELATIVE_SPEED:

            result.loc[
                index, "Possession_Team"
            ] = "Possible Pass"

# Final temporal consistency check
segments = (
    result["Possession_Team"].ne(
        result["Possession_Team"].shift()
    )
    | result["Frame"].diff().ne(1)
).cumsum()

for _, group in result.groupby(segments):

    team = group["Possession_Team"].iloc[0]

    if team in [ms.team_name('Blue'), ms.team_name('White')] and len(group) < MIN_FRAMES:

        result.loc[
            group.index, "Possession_Team"
        ] = "Unknown"

# Preserve candidate IDs for validation
result["Candidate_ID"] = result["Player_ID"]

result.loc[
    ~result["Possession_Team"].isin([ms.team_name('Blue'), ms.team_name('White')]),
    "Player_ID"
] = np.nan

# Save results
result.to_csv(
    str(cfg.DATA_DIR / 'velocity_possession.csv'),
    index=False
)

counts = result["Possession_Team"].value_counts()

blue = counts.get(ms.team_name('Blue'), 0)
white = counts.get(ms.team_name('White'), 0)

assigned = blue + white

active = (
    result["Possession_Team"] != "Out of Play"
).sum()

print("\nVelocity-Based Possession Results:")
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

# Validate previously incorrect possession
print("\nValidation of frames 29-38:")

print(
    result.loc[
        result["Frame"].between(29, 38),
        [
            "Frame",
            "Previous_Team",
            "Relative_Speed_ms",
            "Possession_Team"
        ]
    ].round(2).to_string(index=False)
)

print("\nVelocity possession dataset saved!")
