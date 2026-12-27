import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import pandas as pd
import numpy as np

# Load original YOLO detections
df = pd.read_csv(str(cfg.DATA_DIR / 'ball_tracking_data.csv'))

df = df.sort_values("Frame").reset_index(drop=True)

# Keep valid detections for analysis
valid = df.dropna(
    subset=["Ball_X", "Ball_Y"]
).copy().reset_index(drop=True)

# Experimental thresholds
MAX_ERROR = 60
MAX_FRAME_GAP = 3

outliers = []

print("Starting automatic outlier detection...")

for i in range(1, len(valid) - 1):

    previous = valid.iloc[i - 1]
    current = valid.iloc[i]
    following = valid.iloc[i + 1]

    gap_before = current["Frame"] - previous["Frame"]
    gap_after = following["Frame"] - current["Frame"]

    # Avoid comparing widely separated detections
    if not (
        0 < gap_before <= MAX_FRAME_GAP
        and 0 < gap_after <= MAX_FRAME_GAP
    ):
        continue

    # Estimate expected ball position
    ratio = gap_before / (gap_before + gap_after)

    expected_x = previous["Ball_X"] + ratio * (
        following["Ball_X"] - previous["Ball_X"]
    )

    expected_y = previous["Ball_Y"] + ratio * (
        following["Ball_Y"] - previous["Ball_Y"]
    )

    # Calculate trajectory error
    error = np.hypot(
        current["Ball_X"] - expected_x,
        current["Ball_Y"] - expected_y
    )

    # Calculate incoming and outgoing displacement
    jump_before = np.hypot(
        current["Ball_X"] - previous["Ball_X"],
        current["Ball_Y"] - previous["Ball_Y"]
    )

    jump_after = np.hypot(
        following["Ball_X"] - current["Ball_X"],
        following["Ball_Y"] - current["Ball_Y"]
    )

    # Flag suspicious isolated jumps
    if (
        error > MAX_ERROR
        and jump_before > MAX_ERROR
        and jump_after > MAX_ERROR
    ):

        outliers.append({
            "Frame": int(current["Frame"]),
            "Detected_X": current["Ball_X"],
            "Detected_Y": current["Ball_Y"],
            "Expected_X": round(expected_x, 2),
            "Expected_Y": round(expected_y, 2),
            "Error_Pixels": round(error, 2)
        })

# Create outlier report
report = pd.DataFrame(
    outliers,
    columns=[
        "Frame",
        "Detected_X",
        "Detected_Y",
        "Expected_X",
        "Expected_Y",
        "Error_Pixels"
    ]
)

report.to_csv(
    str(cfg.DATA_DIR / 'ball_outliers.csv'),
    index=False
)

print("\nOutlier Detection Results:")

print("Total frames:", len(df))
print("Original detections:", len(valid))
print("Suspicious detections:", len(report))

if not report.empty:

    print("\nSuspicious frames:")
    print(report.to_string(index=False))

    print(
        "\nAverage trajectory error:",
        round(report["Error_Pixels"].mean(), 2),
        "pixels"
    )

else:
    print("No suspicious detections found.")

print("\nOutlier report saved successfully!")
