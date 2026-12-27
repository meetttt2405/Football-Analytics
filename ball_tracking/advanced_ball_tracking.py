import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import cv2
import numpy as np
import pandas as pd

# Load original and recovered detections
df = pd.read_csv(str(cfg.DATA_DIR / 'cleaned_ball_tracking.csv'))
recovery = pd.read_csv(str(cfg.DATA_DIR / 'ball_recovery_test.csv'))

recovery = recovery.set_index("Frame")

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
max_missing = 12

tracking_data = []

for _, row in df.iterrows():

    success, frame = video.read()

    if not success:
        break

    frame_id = int(row["Frame"])

    x, y = None, None
    measurement = None
    status = "Missing"

    if initialized:
        prediction = kalman.predict()

    # Step 1: Original YOLO detection
    if pd.notna(row["Ball_X"]) and pd.notna(row["Ball_Y"]):

        measurement = np.array([
            [row["Ball_X"]],
            [row["Ball_Y"]]
        ], dtype=np.float32)

        status = "Detected"
        color = (0, 255, 0)

    # Step 2: Tiled ball recovery
    elif frame_id in recovery.index:

        recovered = recovery.loc[frame_id]

        rx = float(recovered["Ball_X"])
        ry = float(recovered["Ball_Y"])

        confidence = float(recovered["Confidence"])

        # Filter questionable recovered detections
        if initialized:

            distance = np.hypot(
                rx - prediction[0, 0],
                ry - prediction[1, 0]
            )

            if distance < 60 and confidence >= 0.15:

                measurement = np.array([
                    [rx],
                    [ry]
                ], dtype=np.float32)

                status = "Recovered"
                color = (255, 100, 0)

    # Step 3: Kalman correction
    if measurement is not None:

        if not initialized:

            kalman.statePost = np.array([
                [measurement[0, 0]],
                [measurement[1, 0]],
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

    # Step 4: Predict missing positions
    elif initialized:

        missing_frames += 1

        if missing_frames <= max_missing:

            x = float(prediction[0, 0])
            y = float(prediction[1, 0])

            status = "Predicted"
            color = (0, 255, 255)

        else:
            initialized = False

    # Draw football position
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

    # Store tracking results
    tracking_data.append({
        "Frame": frame_id,
        "Time": row["Time"],
        "Ball_X": x,
        "Ball_Y": y,
        "Status": status
    })

    cv2.imshow("Advanced Ball Tracking", frame)

    if cv2.waitKey(40) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()

# Export final dataset
result = pd.DataFrame(tracking_data)

if not result.empty:

    result.to_csv(
        str(cfg.DATA_DIR / 'advanced_ball_tracking.csv'),
        index=False
    )

    print("\nTracking Results:")
    print(result["Status"].value_counts())

    coverage = (
        result["Status"] != "Missing"
    ).mean() * 100

    print("\nPosition coverage:", round(coverage, 2), "%")
