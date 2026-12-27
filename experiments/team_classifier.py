import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO(cfg.YOLO_MODEL)

video = cv2.VideoCapture(
    cfg.VIDEO_PATH
)

success, frame = video.read()

if not success:
    print("Could not read video")
    exit()

# Detect people in the first frame
results = model(frame, classes=[0])

for box in results[0].boxes:

    # Get bounding box coordinates
    x1, y1, x2, y2 = map(int, box.xyxy[0])

    # Crop the player
    player = frame[y1:y2, x1:x2]
    

    if player.size == 0:
        continue

    h, w = player.shape[:2]

    # Extract jersey region
    jersey = player[int(h * 0.2):int(h * 0.5),
                    int(w * 0.25):int(w * 0.75)]

    if jersey.size == 0:
        continue

    # Calculate average RGB colour
    jersey_rgb = cv2.cvtColor(jersey, cv2.COLOR_BGR2RGB)
    color = np.mean(jersey_rgb, axis=(0, 1))

    print("Jersey RGB:", color.astype(int))

    # Display cropped images
    cv2.imshow("Player", player)
    cv2.imshow("Jersey", jersey)

    cv2.waitKey(0)

video.release()
cv2.destroyAllWindows()