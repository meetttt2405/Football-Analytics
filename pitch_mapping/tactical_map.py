import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import cv2
import numpy as np
import pandas as pd
from pathlib import Path

# Load calibration
calibration = np.load(str(cfg.DATA_DIR / 'pitch_calibration.npz'))

H = calibration["homography"]
frame_number = int(calibration["frame"].item())

# Load tracking datasets
players = pd.read_csv(str(cfg.DATA_DIR / 'botsort_tracking_data.csv'))
ball = pd.read_csv(str(cfg.DATA_DIR / 'advanced_ball_tracking.csv'))

# Select calibrated frame
players = players[players["Frame"] == frame_number]
ball = ball[ball["Frame"] == frame_number]

# Pitch dimensions
SCALE = 10
PAD = 30

pitch = np.full((740, 1110, 3), (45, 110, 40), dtype=np.uint8)

WHITE = (255, 255, 255)

# Convert metres into drawing coordinates
def point(x, y):
    return (
        int(x * SCALE + PAD),
        int(y * SCALE + PAD)
    )

# Add grass stripes
for i in range(10):
    if i % 2 == 0:
        cv2.rectangle(
            pitch,
            point(i * 10.5, 0),
            point((i + 1) * 10.5, 68),
            (50, 125, 45),
            -1
        )

# Pitch boundary
cv2.rectangle(pitch, point(0, 0), point(105, 68), WHITE, 2)

# Halfway line
cv2.line(pitch, point(52.5, 0), point(52.5, 68), WHITE, 2)

# Centre circle
cv2.circle(pitch, point(52.5, 34), 92, WHITE, 2)
cv2.circle(pitch, point(52.5, 34), 4, WHITE, -1)

# Penalty areas and goal areas
for side, direction in [(0, 1), (105, -1)]:

    cv2.rectangle(
        pitch,
        point(side, 13.84),
        point(side + direction * 16.5, 54.16),
        WHITE, 2
    )

    cv2.rectangle(
        pitch,
        point(side, 24.84),
        point(side + direction * 5.5, 43.16),
        WHITE, 2
    )

    cv2.circle(
        pitch,
        point(side + direction * 11, 34),
        4, WHITE, -1
    )

# Apply homography transformation
def transform(x, y):

    coordinates = np.array(
        [[[x, y]]], dtype=np.float32
    )

    result = cv2.perspectiveTransform(coordinates, H)

    return result[0][0]


player_count = 0

# Draw players
for _, row in players.iterrows():

    x, y = transform(row["X"], row["Y"])

    if 0 <= x <= 105 and 0 <= y <= 68:

        position = point(x, y)

        if row["Team"] == "Blue":
            color = (255, 100, 0)
        else:
            color = WHITE

        # Player outline
        cv2.circle(pitch, position, 12, (0, 0, 0), -1)

        # Player marker
        cv2.circle(pitch, position, 10, color, -1)

        # Player ID
        cv2.putText(
            pitch,
            str(int(row["Player_ID"])),
            (position[0] - 8, position[1] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            WHITE,
            1
        )

        player_count += 1

# Draw football
ball_drawn = False

for _, row in ball.iterrows():

    if pd.notna(row["Ball_X"]) and pd.notna(row["Ball_Y"]):

        x, y = transform(row["Ball_X"], row["Ball_Y"])

        if 0 <= x <= 105 and 0 <= y <= 68:

            position = point(x, y)

            cv2.circle(pitch, position, 8, (0, 0, 0), -1)
            cv2.circle(pitch, position, 6, (0, 255, 255), -1)

            ball_drawn = True

# Save output
Path(str(cfg.OUTPUT_DIR / 'images')).mkdir(parents=True, exist_ok=True)

cv2.imwrite(str(cfg.OUTPUT_DIR / 'images/tactical_map.jpg'), pitch)

print("Frame:", frame_number)
print("Tracked players:", len(players))
print("Players mapped:", player_count)
print("Ball mapped:", ball_drawn)

# Display tactical map
cv2.imshow("2D Tactical Map", pitch)

cv2.waitKey(0)
cv2.destroyAllWindows()