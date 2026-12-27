import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import cv2
import numpy as np
import pandas as pd

# Load ball detection dataset
df = pd.read_csv(str(cfg.DATA_DIR / 'ball_tracking_data.csv'))

video = cv2.VideoCapture(
    cfg.VIDEO_PATH
)

if not video.isOpened():
    raise SystemExit("Could not open video")

# Initialize Kalman Filter
kalman = cv2.KalmanFilter(4, 2)

kalman.measurementMatrix = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0]
], dtype=np.float32)

kalman.transitionMatrix = np.array([
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
], dtype=np.float32)

kalman.processNoiseCov = np.eye(
    4, dtype=np.float32
) * 0.5

kalman.measurementNoiseCov = np.eye(
    2, dtype=np.float32
) * 5

initialized = False
missing_frames = 0
max_missing = 5

tracking_data = []

for _, row in df.iterrows():

    success, frame = video.read()

    if not success:
        break

    x, y = None, None
    status = "Missing"

    if initialized:
        prediction = kalman.predict()

    if pd.notna(row["Ball_X"]) and pd.notna(row["Ball_Y"]):

        measurement = np.array([
            [row["Ball_X"]],
            [row["Ball_Y"]]
        ], dtype=np.float32)

        if not initialized:

            kalman.statePost = np.array([
                [row["Ball_X"]],
                [row["Ball_Y"]],
                [0],
                [0]
            ], dtype=np.float32)

            kalman.errorCovPost = np.diag(
                [5, 5, 100, 100]
            ).astype(np.float32)

            initialized = True
            estimate = kalman.statePost

        else:
            estimate = kalman.correct(measurement)

        x = float(estimate[0, 0])
        y = float(estimate[1, 0])

        missing_frames = 0
        status = "Detected"
        color = (0, 255, 0)

    elif initialized:

        missing_frames += 1

        if missing_frames <= max_missing:

            x = float(prediction[0, 0])
            y = float(prediction[1, 0])

            status = "Predicted"
            color = (0, 255, 255)

        else:
            initialized = False

    if x is not None and y is not None:

        cv2.circle(
            frame,
            (int(x), int(y)),
            9,
            color,
            2
        )

        cv2.putText(
            frame,
            status,
            (int(x), max(20, int(y) - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    tracking_data.append({
        "Frame": row["Frame"],
        "Time": row["Time"],
        "Ball_X": x,
        "Ball_Y": y,
        "Status": status
    })

    cv2.imshow("Kalman Ball Tracking", frame)

    if cv2.waitKey(40) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()

result = pd.DataFrame(tracking_data)

result.to_csv(str(cfg.DATA_DIR / 'kalman_ball_data.csv'), index=False)

print("\nTracking results:")
print(result["Status"].value_counts())