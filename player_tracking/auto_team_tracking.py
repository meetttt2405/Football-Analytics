import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import match_settings as ms

from collections import defaultdict, Counter

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from sklearn.cluster import KMeans

VIDEO_PATH = cfg.VIDEO_PATH

model = YOLO(cfg.YOLO_MODEL)


# Function to extract jersey colour
def get_jersey_color(frame, box):

    x1, y1, x2, y2 = map(int, box.xyxy[0])

    height, width = frame.shape[:2]

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(width, x2)
    y2 = min(height, y2)

    player = frame[y1:y2, x1:x2]

    if player.size == 0:
        return None

    h, w = player.shape[:2]

    jersey = player[
        int(h * 0.2):int(h * 0.5),
        int(w * 0.25):int(w * 0.75)
    ]

    if jersey.size == 0:
        return None

    rgb = cv2.cvtColor(jersey, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(jersey, cv2.COLOR_BGR2HSV)

    grass_mask = cv2.inRange(
        hsv,
        np.array([35, 50, 0]),
        np.array([85, 255, 255])
    )

    pixels = rgb[grass_mask == 0]

    if len(pixels) == 0:
        return None

    return np.mean(pixels, axis=0)


# Phase 1: Automatically learn team colours
video = cv2.VideoCapture(VIDEO_PATH)

if not video.isOpened():
    print("Could not open video")
    exit()

jersey_colors = []

print("Learning team colours...")

for frame_number in range(50):

    success, frame = video.read()

    if not success:
        break

    if frame_number % 5 != 0:
        continue

    results = model(
        frame,
        classes=[0],
        conf=0.30,
        imgsz=960,
        verbose=False
    )

    for box in results[0].boxes:

        jersey_color = get_jersey_color(frame, box)

        if jersey_color is not None:
            jersey_colors.append(jersey_color)

video.release()

if len(jersey_colors) < 2:
    print("Not enough jersey samples")
    exit()

# Train K-means
kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

kmeans.fit(jersey_colors)

centers = kmeans.cluster_centers_

print("Detected team colours:")
print(centers)

# Brighter cluster represents white team in this video
white_team = np.argmax(np.mean(centers, axis=1))

# Phase 2: Track and classify players
video = cv2.VideoCapture(VIDEO_PATH)

team_history = defaultdict(Counter)

tracking_data = []
frame_number = -1
fps = video.get(cv2.CAP_PROP_FPS)

while True:

    success, frame = video.read()

    if not success:
        break

    frame_number += 1
    display_frame = frame.copy()

    results = model.track(
        frame,
        persist=True,
        tracker="botsort.yaml",
        classes=[0, 32],
        conf=0.20,
        imgsz=960,
        verbose=False
    )

    for box in results[0].boxes:

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        class_id = int(box.cls.item())

        # Ball detection
        if class_id == 32:

            cv2.rectangle(
                display_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 255),
                2
            )

            continue

        jersey_color = get_jersey_color(frame, box)

        if jersey_color is None:
            continue

        team = int(kmeans.predict([jersey_color])[0])

        player_id = None

        # Majority voting
        if box.id is not None:

            player_id = int(box.id.item())

            team_history[player_id][team] += 1

            team = team_history[player_id].most_common(1)[0][0]

        # Assign team
        if team == white_team:

            team_name = ms.team_name('White')
            color = (255, 255, 255)

        else:

            team_name = ms.team_name('Blue')
            color = (255, 100, 0)

        label = team_name

        # Calculate player foot position
        x = (x1 + x2) / 2
        y = y2

        if player_id is not None:

            label += f" ID:{player_id}"

            tracking_data.append({
                "Frame": frame_number,
                "Time": round(frame_number / fps, 3) if fps > 0 else None,
                "Player_ID": player_id,
                "Team": team_name,
                "X": x,
                "Y": y,
                "Height_px": y2-y1,
                "Confidence": float(box.conf.item())
            })

        # Draw bounding box
        cv2.rectangle(
            display_frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        # Draw player position
        cv2.circle(
            display_frame,
            (int(x), int(y)),
            3,
            (0, 255, 255),
            -1
        )

        # Draw team label
        cv2.putText(
            display_frame,
            label,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1
        )

    cv2.imshow("Automatic Team Tracking", display_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()

# Save new tracking dataset
df = pd.DataFrame(
    tracking_data,
    columns=[
        "Frame", "Time", "Player_ID",
        "Team", "X", "Y", "Height_px", "Confidence"
    ]
)
df.to_csv(str(cfg.DATA_DIR / 'botsort_tracking_data.csv'), index=False)
print("\nTotal records:", len(df))
print("Unique tracking IDs:", df["Player_ID"].nunique())
print("Tactical tracking data saved successfully!")