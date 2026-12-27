import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import cv2
import numpy as np
import pandas as pd

VIDEO_PATH = cfg.VIDEO_PATH

video = cv2.VideoCapture(VIDEO_PATH)

success, old_frame = video.read()

if not success:
    raise SystemExit("Could not open video")

old_gray = cv2.cvtColor(
    old_frame, cv2.COLOR_BGR2GRAY
)

camera_data = []
frame_number = 0

# Store first frame
camera_data.append({
    "Frame": 0,
    "Camera_X": 0,
    "Camera_Y": 0,
    "Valid": True
})

# Feature detection parameters
feature_params = dict(
    maxCorners=300,
    qualityLevel=0.01,
    minDistance=10,
    blockSize=7
)

# Optical flow parameters
lk_params = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(
        cv2.TERM_CRITERIA_EPS |
        cv2.TERM_CRITERIA_COUNT,
        30,
        0.01
    )
)

while True:

    success, frame = video.read()

    if not success:
        break

    frame_number += 1

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    )

    # Detect important visual points
    old_points = cv2.goodFeaturesToTrack(
        old_gray,
        mask=None,
        **feature_params
    )

    dx, dy = np.nan, np.nan
    valid = False

    display = frame.copy()

    if old_points is not None:

        # Track points between frames
        new_points, status, error = cv2.calcOpticalFlowPyrLK(
            old_gray,
            gray,
            old_points,
            None,
            **lk_params
        )

        if new_points is not None:

            good_old = old_points[status == 1]
            good_new = new_points[status == 1]

            if len(good_old) >= 10:

                # Estimate dominant camera motion
                matrix, inliers = cv2.estimateAffinePartial2D(
                    good_old,
                    good_new,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=3
                )

                if matrix is not None:

                    inlier_mask = inliers.ravel() == 1

                    if inlier_mask.sum() >= 10:

                        dx = float(matrix[0, 2])
                        dy = float(matrix[1, 2])
                        valid = True

                        # Draw accepted tracking points
                        for old, new in zip(
                            good_old[inlier_mask],
                            good_new[inlier_mask]
                        ):

                            a, b = map(int, new)
                            c, d = map(int, old)

                            cv2.line(
                                display,
                                (c, d),
                                (a, b),
                                (0, 255, 0),
                                1
                            )

                            cv2.circle(
                                display,
                                (a, b),
                                3,
                                (0, 255, 255),
                                -1
                            )

    # Save movement information
    camera_data.append({
        "Frame": frame_number,
        "Camera_X": dx,
        "Camera_Y": dy,
        "Valid": valid
    })

    # Display movement values
    cv2.putText(
        display,
        f"Camera X: {dx:.2f}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"Camera Y: {dy:.2f}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow("Camera Movement", display)

    old_gray = gray.copy()

    if cv2.waitKey(40) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()

# Export camera movement data
df = pd.DataFrame(camera_data)

df.to_csv(str(cfg.DATA_DIR / 'camera_movement.csv'), index=False)

print("\nTotal frames:", len(df))

print("Valid motion estimates:", df["Valid"].iloc[1:].sum())

print("Average horizontal movement:",
      round(df["Camera_X"].abs().mean(), 2))

print("Average vertical movement:",
      round(df["Camera_Y"].abs().mean(), 2))

print("\nCamera movement data saved successfully!")