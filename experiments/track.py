import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import cv2
from ultralytics import YOLO

model = YOLO(cfg.YOLO_MODEL)

video = cv2.VideoCapture(cfg.VIDEO_PATH)

if not video.isOpened():
    print("Error: Could not open video")
    exit()

print("Video opened successfully!")

while True:
    success, frame = video.read()

    if not success:
        break

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0, 32],
        conf=0.20,
        imgsz=960
    )

    annotated_frame = results[0].plot()

    cv2.imshow("Football Tracking", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()