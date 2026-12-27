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

df = pd.read_csv(str(cfg.DATA_DIR / 'ball_tracking_data.csv'))
df = df.set_index("Frame")

tested = 0
recovered = 0
recovery_data = []

# Test the first 150 frames
for frame_number in range(250):

    success, frame = video.read()

    if not success:
        break

    # Skip frames where the ball was already detected
    if frame_number not in df.index:
        continue

    if df.loc[frame_number, "Detected"]:
        continue

    tested += 1

    h, w = frame.shape[:2]

    tile_w = int(w * 0.6)
    tile_h = int(h * 0.6)

    # Four overlapping tiles
    positions = [
        (0, 0),
        (w - tile_w, 0),
        (0, h - tile_h),
        (w - tile_w, h - tile_h)
    ]

    best = None
    best_conf = 0

    for offset_x, offset_y in positions:

        tile = frame[
            offset_y:offset_y + tile_h,
            offset_x:offset_x + tile_w
        ]

        results = model(
            tile,
            classes=[32],
            conf=0.15,
            imgsz=960,
            verbose=False
        )

        for box in results[0].boxes:

            confidence = float(box.conf.item())

            if confidence > best_conf:

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                x = (x1 + x2) / 2 + offset_x
                y = (y1 + y2) / 2 + offset_y

                best = (x, y)
                best_conf = confidence

    if best is not None:

        recovered += 1

        x, y = best

        recovery_data.append({
            "Frame": frame_number,
            "Ball_X": x,
            "Ball_Y": y,
            "Confidence": best_conf
        })

        cv2.circle(
            frame,
            (int(x), int(y)),
            8,
            (0, 255, 255),
            2
        )

    cv2.imshow("Ball Recovery Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()

pd.DataFrame(
    recovery_data,
    columns=["Frame", "Ball_X", "Ball_Y", "Confidence"]
).to_csv(str(cfg.DATA_DIR / 'ball_recovery_test.csv'), index=False)

print("Missing frames tested:", tested)
print("New ball detection candidates:", recovered)

if tested > 0:
    print("Recovery rate:", round(recovered / tested * 100, 2), "%")