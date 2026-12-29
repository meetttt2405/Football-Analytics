import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
from tracker_pipeline import VISUAL
import match_settings as ms

import pandas as pd
import numpy as np

# Load velocity-based possession
df = pd.read_csv(str(cfg.DATA_DIR / 'velocity_possession.csv'))

df = df.sort_values("Frame").reset_index(drop=True)

MIN_CONTROL_FRAMES = 3
MAX_PASS_DURATION = 2.5
MIN_PASS_DISTANCE = 3.0
MAX_PASS_SPEED = 140

print("Starting automatic pass detection...")

# Identify continuous possession sequences
segments = (
    df["Player_ID"].ne(df["Player_ID"].shift())
    | df["Possession_Team"].ne(
        df["Possession_Team"].shift()
    )
    | df["Frame"].diff().ne(1)
).cumsum()

controls = []

for _, group in df.groupby(segments):

    team = group["Possession_Team"].iloc[0]

    if team not in [ms.team_name('Blue'), ms.team_name('White')]:
        continue

    if len(group) < MIN_CONTROL_FRAMES:
        continue

    if pd.isna(group["Player_ID"].iloc[0]):
        continue

    controls.append({
        "Player_ID": int(group["Player_ID"].iloc[0]),
        "Team": team,
        "Start": group.iloc[0],
        "End": group.iloc[-1]
    })

events = []

# Compare consecutive controlled possessions
for i in range(len(controls) - 1):

    previous = controls[i]
    current = controls[i + 1]

    passer = previous["Player_ID"]
    receiver = current["Player_ID"]

    # Ignore same-player possession
    if passer == receiver:
        continue

    start = previous["End"]
    end = current["Start"]

    start_frame = int(start["Frame"])
    end_frame = int(end["Frame"])

    duration = end["Time"] - start["Time"]

    if not 0 < duration <= MAX_PASS_DURATION:
        continue

    # Calculate straight-line distance
    distance = np.hypot(
        end["Ball_X_m"] - start["Ball_X_m"],
        end["Ball_Y_m"] - start["Ball_Y_m"]
    )

    if not np.isfinite(distance):
        continue

    if distance < MIN_PASS_DISTANCE:
        continue

    speed = (distance / duration) * 3.6

    # Reject implausible transitions
    if speed > MAX_PASS_SPEED:
        continue

    # Check intermediate ball tracking
    between = df[
        (df["Frame"] > start_frame) &
        (df["Frame"] < end_frame)
    ]

    if between.empty:
        continue

    if (between["Possession_Team"] == "Out of Play").any():
        continue

    measured = between["Ball_Status"].isin(
        VISUAL
    ).mean()

    if measured < 0.30:
        continue

    if previous["Team"] == current["Team"]:
        event = "Possible Completed Pass"
    else:
        event = "Possible Turnover"

    events.append({
        "Start_Frame": start_frame,
        "End_Frame": end_frame,
        "Passer_ID": passer,
        "Receiver_ID": receiver,
        "From_Team": previous["Team"],
        "To_Team": current["Team"],
        "Distance_m": round(distance, 2),
        "Duration_s": round(duration, 2),
        "Speed_kmh": round(speed, 2),
        "Event": event
    })

# Save pass events
columns = [
    "Start_Frame", "End_Frame",
    "Passer_ID", "Receiver_ID",
    "From_Team", "To_Team",
    "Distance_m", "Duration_s",
    "Speed_kmh", "Event"
]

passes = pd.DataFrame(events, columns=columns)

passes.to_csv(
    str(cfg.DATA_DIR / 'pass_detection.csv'),
    index=False
)

print("\nPossession Sequences:")

for control in controls:

    print(
        "Player:", control["Player_ID"],
        "| Team:", control["Team"],
        "| Frames:",
        int(control["Start"]["Frame"]),
        "-",
        int(control["End"]["Frame"])
    )

print("\nPass Detection Results:")

print("Controlled sequences:", len(controls))
print("Candidate events:", len(passes))

if not passes.empty:

    print("\nDetected Events:")
    print(passes.to_string(index=False))

    completed = passes[
        passes["Event"] == "Possible Completed Pass"
    ]

    print("\nPossible completed passes:", len(completed))

    print(
        "Possible turnovers:",
        len(passes) - len(completed)
    )

    if not completed.empty:

        print(
            "Average pass distance:",
            round(completed["Distance_m"].mean(), 2),
            "metres"
        )

        print(
            "Average pass speed:",
            round(completed["Speed_kmh"].mean(), 2),
            "km/h"
        )

else:
    print("No qualifying pass events found.")

print("\nPass detection dataset saved!")
