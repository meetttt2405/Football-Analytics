import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv(str(cfg.DATA_DIR / 'cleaned_tracking_data.csv'))

# Select four most frequently tracked IDs
player_ids = df["Player_ID"].value_counts().head(4).index

plt.figure(figsize=(12, 7))

for player_id in player_ids:

    # Extract individual player data
    player = df[df["Player_ID"] == player_id].copy()

    # Sort observations by frame
    player = player.sort_values("Frame")

    # Find most frequently assigned team
    team = player["Team"].mode()[0]

    color = "#800020" if team == "Burgundy" else "#0095D9"

    # Separate interrupted tracking segments
    segments = player["Frame"].diff().ne(1).cumsum()

    for i, (_, segment) in enumerate(player.groupby(segments)):

        plt.plot(
            segment["X"],
            segment["Y"],
            marker=".",
            markersize=3,
            color=color,
            label=f"Player {player_id} - {team}" if i == 0 else None
        )

plt.xlim(0, 1280)
plt.ylim(720, 0)

plt.title("Player Movement Trajectories")
plt.xlabel("X Coordinate (pixels)")
plt.ylabel("Y Coordinate (pixels)")

plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()
