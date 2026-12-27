import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import pandas as pd

df = pd.read_csv(str(cfg.DATA_DIR / 'ball_tracking_data.csv'))

# Group frames by second
df["Second"] = df["Time"].astype(int)

# Calculate detection coverage per second
coverage = df.groupby("Second")["Detected"].mean() * 100

print("Ball detection coverage per second:")
print(coverage.round(2))

# Identify consecutive missing frames
missing = df["Detected"] == False

groups = (missing != missing.shift()).cumsum()

gap_lengths = missing.groupby(groups).sum()

print("\nLongest missing gap:", gap_lengths.max(), "frames")

print("\nMissing gaps longer than 5 frames:")
print(gap_lengths[gap_lengths > 5])