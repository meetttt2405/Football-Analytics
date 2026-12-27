import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import cv2
import pandas as pd
from ultralytics import YOLO

model = YOLO(cfg.YOLO_MODEL)

video = cv2.VideoCapture(
    cfg.VIDEO_PATH
)

if not video.isOpened():
    print("Could not open video")
    exit()

ball_data = []
frame_number = -1
fps = video.get(cv2.CAP_PROP_FPS)

while True:

    success, frame = video.read()

    if not success:
        break

    frame_number += 1

    # Detect only the football
    results = model(
        frame,
        classes=[32],
        conf=0.10,
        imgsz=1280,
        verbose=False
    )

    boxes = results[0].boxes

    x = None
    y = None
    confidence = None
    detected = False

    if len(boxes) > 0:

        # Select the highest-confidence detection
        box = max(boxes, key=lambda b: float(b.conf.item()))

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Calculate ball centre
        x = (x1 + x2) / 2
        y = (y1 + y2) / 2

        confidence = float(box.conf.item())
        detected = True

        # Highlight the football
        cv2.circle(
            frame,
            (int(x), int(y)),
            8,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Ball {confidence:.2f}",
            (int(x), max(15, int(y) - 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

    # Save data even when the ball is missing
    ball_data.append({
        "Frame": frame_number,
        "Time": round(frame_number / fps, 3) if fps > 0 else None,
        "Ball_X": x,
        "Ball_Y": y,
        "Confidence": confidence,
        "Detected": detected
    })

    cv2.imshow("Ball Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()

# Save ball tracking dataset
df = pd.DataFrame(
    ball_data,
    columns=[
        "Frame", "Time", "Ball_X",
        "Ball_Y", "Confidence", "Detected"
    ]
)

df.to_csv(str(cfg.DATA_DIR / 'ball_tracking_data.csv'), index=False)

total_frames = len(df)
detected_frames = df["Detected"].sum()

print("\nTotal frames:", total_frames)
print("Ball detected:", detected_frames)
print("Ball missing:", total_frames - detected_frames)

if total_frames > 0:
    print("Detection coverage:",
          round(detected_frames / total_frames * 100, 2), "%")

print("Ball tracking data saved successfully!")