import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import cv2
from ultralytics import YOLO

model = YOLO(cfg.PITCH_MODEL)

video = cv2.VideoCapture(
    cfg.VIDEO_PATH
)

success, frame = video.read()

if not success:
    raise SystemExit("Could not open video")

height, width = frame.shape[:2]

# Force square resizing
resized_frame = cv2.resize(frame, (640, 640))

print("Resized frame:", resized_frame.shape)

results = model(resized_frame, imgsz=640, conf=0.25)

keypoints = results[0].keypoints

count = 0

if keypoints is not None and len(keypoints) > 0:

    points = keypoints.xy[0].cpu().numpy()
    scores = keypoints.conf

    for i, (x, y) in enumerate(points):

        if scores is not None and scores[0, i].item() < 0.30:
            continue

        if x == 0 and y == 0:
            continue

        # Restore original coordinates
        x = int(x * width / 640)
        y = int(y * height / 640)

        count += 1

        cv2.circle(frame, (x, y), 5, (0, 255, 255), -1)

        cv2.putText(
            frame, str(i), (x + 5, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 0, 255), 2
        )

print("Detected pitch keypoints:", count)

cv2.imwrite(str(cfg.OUTPUT_DIR / 'images/pitch_detection.jpg'), frame)

cv2.imshow("Pitch Detection", frame)
cv2.waitKey(0)

video.release()
cv2.destroyAllWindows()