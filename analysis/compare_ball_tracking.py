import cv2
import pandas as pd
import numpy as np
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True)
args = parser.parse_args()

name = Path(args.video).stem

data = Path("data") / name
output_dir = Path("outputs") / name / "videos"
output_dir.mkdir(parents=True, exist_ok=True)

v1 = pd.read_csv(
    data / "final_ball_tracking.csv"
).set_index("Frame")

v2 = pd.read_csv(
    data / "ball_tracking_v2.csv"
).set_index("Frame")

video = cv2.VideoCapture(
    str(Path("input_videos") / args.video)
)

if not video.isOpened():
    raise SystemExit("Cannot open video")

fps = video.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 25

width = 640
height = 360

output_path = output_dir / "V1_vs_V2.mp4"

writer = cv2.VideoWriter(
    str(output_path),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (1280, 420)
)

if not writer.isOpened():
    raise SystemExit("Cannot create output video")

colors = {
    "Detected": (0, 255, 0),
    "Predicted": (0, 255, 255),
    "Recovered": (255, 150, 0),
    "Goal_Recovered": (255, 0, 255),
    "Flow": (255, 255, 0),
    "Flow_Extended": (255, 255, 0),
    "Missing": (0, 0, 255)
}

def annotate(frame, dataset, number, title):

    image = frame.copy()
    status = "Missing"

    if number in dataset.index:

        row = dataset.loc[number]
        status = str(row["Status"])

        if pd.notna(row["Ball_X"]) and pd.notna(row["Ball_Y"]):

            x = int(row["Ball_X"])
            y = int(row["Ball_Y"])

            color = colors.get(status, (255, 255, 255))

            cv2.circle(image, (x, y), 14, color, 2)

            cv2.drawMarker(
                image, (x, y), color,
                cv2.MARKER_CROSS, 10, 1
            )

    h, w = image.shape[:2]
    scale = min(width / w, height / h)

    resized = cv2.resize(
        image,
        (round(w * scale), round(h * scale))
    )

    panel = np.full(
        (420, 640, 3), 22, dtype=np.uint8
    )

    rh, rw = resized.shape[:2]

    left = (width - rw) // 2
    top = 60 + (height - rh) // 2

    panel[top:top+rh, left:left+rw] = resized

    cv2.putText(
        panel, title, (15, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (255, 255, 255), 2
    )

    cv2.putText(
        panel, f"Frame: {number} | {status}",
        (15, 49),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, colors.get(status, (255,255,255)), 1
    )

    return panel

frame_number = 0

print("Generating V1 vs V2 comparison...")

while True:

    success, frame = video.read()

    if not success:
        break

    original = annotate(
        frame, v1, frame_number,
        "V1 - Kalman Tracking"
    )

    improved = annotate(
        frame, v2, frame_number,
        "V2 - Optical Flow Tracking"
    )

    combined = np.hstack((original, improved))

    cv2.line(
        combined, (640, 0), (640, 419),
        (180, 180, 180), 2
    )

    writer.write(combined)

    frame_number += 1

video.release()
writer.release()

print("Processed frames:", frame_number)
print("Comparison saved:", output_path)
