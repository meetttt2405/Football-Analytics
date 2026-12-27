import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import cv2
import numpy as np
from ultralytics import YOLO
from sklearn.cluster import KMeans

model = YOLO(cfg.YOLO_MODEL)

video = cv2.VideoCapture(cfg.VIDEO_PATH)

if not video.isOpened():
    print("Could not open video")
    exit()

# Store automatically extracted colours
jersey_colors = []

# Sample the first 50 frames
for frame_number in range(50):

    success, frame = video.read()

    if not success:
        break

    # Process every fifth frame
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

        x1, y1, x2, y2 = map(int, box.xyxy[0])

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

        # Convert to RGB
        jersey_rgb = cv2.cvtColor(jersey, cv2.COLOR_BGR2RGB)

        # Convert to HSV to identify green grass
        hsv = cv2.cvtColor(jersey, cv2.COLOR_BGR2HSV)

        grass_mask = cv2.inRange(
            hsv,
            np.array([35, 50, 0]),
            np.array([85, 255, 255])
        )

        # Remove green grass pixels
        valid_pixels = jersey_rgb[grass_mask == 0]

        if len(valid_pixels) == 0:
            continue

        avg_color = np.mean(valid_pixels, axis=0)

        jersey_colors.append(avg_color)

video.release()

if len(jersey_colors) < 2:
    print("Not enough jersey samples")
    exit()

# Train K-means automatically
kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

kmeans.fit(jersey_colors)

print("\nTotal jersey samples:", len(jersey_colors))

print("\nAutomatically detected team colours:")

for i, color in enumerate(kmeans.cluster_centers_):
    print(f"Team {i + 1}: RGB {color.astype(int)}")
