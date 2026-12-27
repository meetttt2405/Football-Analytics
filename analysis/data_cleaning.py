import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import pandas as pd

df = pd.read_csv(str(cfg.DATA_DIR / 'tracking_data.csv'))

# Count observations for each tracking ID
player_counts = df["Player_ID"].value_counts()

# Select IDs with at least 10 observations
valid_ids = player_counts[player_counts >= 10].index

# Filter short-lived tracks
cleaned_df = df[df["Player_ID"].isin(valid_ids)].copy()

# Compare results
print("Original records:", len(df))
print("Filtered records:", len(cleaned_df))

print("Original tracking IDs:", df["Player_ID"].nunique())
print("Filtered tracking IDs:", cleaned_df["Player_ID"].nunique())

# Save filtered dataset
cleaned_df.to_csv(str(cfg.DATA_DIR / 'cleaned_tracking_data.csv'), index=False)