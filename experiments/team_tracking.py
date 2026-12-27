import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

from collections import defaultdict, Counter
import pandas as pd
import cv2
import numpy as np
from ultralytics import YOLO
from sklearn.cluster import KMeans

# Load YOLO model
model = YOLO(cfg.YOLO_MODEL)

# Open video
video = cv2.VideoCapture(
    cfg.VIDEO_PATH
)

if not video.isOpened():
    print("Error: Could not open video")
    exit()

# Jersey colour samples
colors = np.array([
    [76, 54, 41],
    [13, 82, 110],
    [76, 39, 31],
    [22, 78, 98]
])

# Train K-means model
kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

kmeans.fit(colors)

# Identify burgundy team
centers = kmeans.cluster_centers_
red_team = np.argmax(centers[:, 0] - centers[:, 2])

# Store team prediction history
team_history = defaultdict(Counter)

# Store player tracking data
tracking_data = []
frame_number = -1
fps = video.get(cv2.CAP_PROP_FPS)

while True:

    success, frame = video.read()

    if not success:
        break

    # Update frame number
    frame_number += 1

    # Separate frame for drawing annotations
    display_frame = frame.copy()

    # Detect and track objects
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0, 32],
        conf=0.20,
        imgsz=960
    )

    for box in results[0].boxes:

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        class_id = int(box.cls.item())

        # Keep bounding box inside frame
        height, width = frame.shape[:2]

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(width, x2)
        y2 = min(height, y2)

        # Handle football separately
        if class_id == 32:

            cv2.rectangle(
                display_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 255),
                2
            )

            cv2.putText(
                display_frame,
                "Ball",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2
            )

            continue

        # Crop player from original frame
        player = frame[y1:y2, x1:x2]

        if player.size == 0:
            continue

        h, w = player.shape[:2]

        # Extract jersey region
        jersey = player[
            int(h * 0.2):int(h * 0.5),
            int(w * 0.25):int(w * 0.75)
        ]

        if jersey.size == 0:
            continue

        # Convert BGR to RGB
        jersey_rgb = cv2.cvtColor(
            jersey, cv2.COLOR_BGR2RGB
        )

        # Calculate average jersey colour
        avg_color = np.mean(
            jersey_rgb, axis=(0, 1)
        )

        # Predict team
        team = int(kmeans.predict([avg_color])[0])

        player_id = None

        # Majority voting using tracking ID
        if box.id is not None:

            player_id = int(box.id.item())

            team_history[player_id][team] += 1

            team = team_history[player_id].most_common(1)[0][0]

        # Assign team colour and name
        if team == red_team:
            color = (0, 0, 255)
            team_name = "Burgundy"

        else:
            color = (255, 150, 0)
            team_name = "Blue"

        label = team_name

        # Calculate player foot position
        x = (x1 + x2) / 2
        y = y2

        # Store player data
        if player_id is not None:

            label += f" ID:{player_id}"

            tracking_data.append({
                "Frame": frame_number,
                "Time": round(frame_number / fps, 3) if fps > 0 else None,
                "Player_ID": player_id,
                "Team": team_name,
                "X": x,
                "Y": y,
                "Confidence": float(box.conf.item())
            })

        # Draw player bounding box
        cv2.rectangle(
            display_frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        # Draw player foot position
        cv2.circle(
            display_frame,
            (int(x), int(y)),
            4,
            (0, 255, 255),
            -1
        )

        # Display team and player ID
        cv2.putText(
            display_frame,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    # Display processed video
    cv2.imshow("Team Classification", display_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()

# Convert tracking data into DataFrame
df = pd.DataFrame(
    tracking_data,
    columns=[
        "Frame", "Time", "Player_ID",
        "Team", "X", "Y", "Confidence"
    ]
)

# Export data to CSV
df.to_csv(str(cfg.DATA_DIR / 'tracking_data.csv'), index=False)

# Display dataset information
print("\nFirst five records:")
print(df.head())

print("\nTotal records:", len(df))

print("\nUnique tracking IDs:", df["Player_ID"].nunique())

print("\nTracking data saved successfully!")