import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import cv2
from ultralytics import YOLO

# Load pretrained model
model = YOLO(cfg.YOLO_MODEL)

# Open video
video = cv2.VideoCapture(cfg.VIDEO_PATH)

while True:
    success, frame = video.read()

    if not success:
        break

    # Detect objects
    results = model(frame, classes=[0, 32])

    # Draw bounding boxes
    annotated_frame = results[0].plot()

    cv2.imshow("Football Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()