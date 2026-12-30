# Football Analytics

Turn a football clip into a top-down replay, then inspect who may have controlled the ball, where players moved and which passes warrant a second look.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-164A41?logo=opencv&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-111827)
![Streamlit](https://img.shields.io/badge/Streamlit-CC3744?logo=streamlit&logoColor=white)

## Watch the attack

<p align="center">
  <img src="docs/replay.gif" width="620" alt="Top-down replay of Blue advancing toward the right penalty area against White">
</p>

Blue and white dots represent tracked players. Yellow marks the estimated ball position when available. This eight-second excerpt shows the tactical view. The local dashboard plays it alongside the original footage.

| Blue | White |
|:---:|:---:|
| ![Blue team observation density](docs/team_1_heatmap.webp) | ![White team observation density](docs/team_2_heatmap.webp) |

Blue's strongest hotspot sits just outside the lower edge of the right penalty area. White's sits inside the box. Warmer colours indicate more observations within each map. Areas outside the camera view have little or no data.

## What the system found

One 17.8-second clip at 25 fps produced 445 replay frames. A manual annotation marked the final 245 frames out of play. The remaining 200 frames illustrate how possession estimates change with the method.

| Possession method | Assigned frames | Coverage | Blue | White |
|---|---:|---:|---:|---:|
| Distance | 81 / 200 | 40.5% | 71 | 10 |
| Distance and relative velocity | 64 / 200 | 32.0% | 64 | 0 |

At frames 29–38, the ball passed close to a White player. The distance method assigned possession to White. The velocity method flagged a possible pass because the ball was moving quickly relative to that player. All 64 assigned frames went to Blue, while 136 active frames remained unassigned. The clip provides no basis for claiming Blue controlled the entire sequence.

### Two passes to review

| Frames | Tracking IDs | Estimated distance | Duration | Average speed |
|---|---|---:|---:|---:|
| 9–69 | 11 → 103 | 29.95 m | 2.4 s | 44.92 km/h |
| 107–152 | 103 → 40 | 30.01 m | 1.8 s | 60.02 km/h |

Both events are candidates inferred from changes in control. Tracking IDs can change when players overlap. These results describe one clip. Measuring accuracy requires independent annotations across more matches.

## How it works

```mermaid
flowchart TD
    V[Match video] --> P[YOLOv8 and BoT-SORT]
    P --> T[Jersey colour clustering and track smoothing]
    V --> B[Ball detection and recovery]
    B --> K[Outlier filtering and Kalman tracking]
    V --> H[Pitch calibration and camera motion]
    H --> M[Projection onto the pitch]
    K --> M
    T --> M
    M --> R[Tactical replay]
    M --> A[Possession and pass candidates]
    M --> S[Visible-track statistics and heatmaps]
    R --> D[Streamlit dashboard]
    A --> D
    S --> D
```

The camera mapping follows pitch features between frames. A saved calibration links image pixels to pitch coordinates. When camera motion becomes unreliable, add another calibration near the affected sequence. Player speed and distance estimates cover usable portions of each track.

## Run locally

The commands below use Windows PowerShell. Start with a short, continuous wide shot with visible field markings and contrasting kits.

```powershell
git clone https://github.com/meetttt2405/Football-Analytics.git
Set-Location Football-Analytics
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path input_videos, models | Out-Null
```

1. Put your video in `input_videos`. The example below uses `match.mp4`. Give each clip a unique filename stem so its results stay separate.
2. Place the YOLOv8 nano weights at `models/yolov8n.pt`. The separate pitch detection script uses `models/pitch_model.pt`. See [configuration](config.py) for model paths. Videos and weights are excluded from Git.
3. Start the pipeline from the project root.

```powershell
.\.venv\Scripts\python.exe .\run_match.py --video "match.mp4"
```

On first use, choose a frame with clear line intersections. Match the same landmarks in the footage and pitch diagram. Spread the points across the visible field. Press **U** to undo a point, **S** to save a calibration and **Q** to finish calibration. Let tracking run to the end.

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\dashboard\match_dashboard.py
```

Choose a processed match to compare possession methods, view team heatmaps, filter pass candidates and export player statistics.

| Option for `run_match.py` | Purpose |
|---|---|
| `--calibrate` | Add or revise pitch landmarks |
| `--remap` | Recalculate camera motion |
| `--retrack` | Rerun player and ball detection |
| `--no-replay` | Skip video rendering |



<!-- touchline-v42 -->
## V4.2 · Player and possession review

Use the experimental review to inspect which player was closest to the ball, why a frame was left unassigned and where two track IDs may belong to the same person. The original replay and statistics remain available.

### Run a review

Follow [Run locally](#run-locally) first. Once the base pipeline finishes, run these commands from the project root. Replace `match.mp4` with the same filename you processed.

```powershell
.\.venv\Scripts\python.exe .\touchline_v42\review.py --video "match.mp4"
.\.venv\Scripts\python.exe -m streamlit run .\dashboard\match_dashboard.py --server.address 127.0.0.1
```

Select the processed match and turn on **V4.2 player & possession review**. Move the frame slider to inspect the pitch. The yellow ring marks a provisional control assignment. Use **Track audit** to inspect suggested ID links or download the CSVs.

- **New clips** need their own calibration and a unique filename stem. Start with a short, continuous wide shot.
- **After changing tracking or calibration**, refresh the base analysis and append `--rebuild` to the review command to refresh cached candidates.
- **Limited memory** users can run the base pipeline with `--no-replay`. The review reads saved data and samples shirt colours without rendering another video. Close the dashboard during analysis if memory is tight.

### What the review checks

| Stage | Decision |
|---|---|
| People | Keep original IDs for comparison. Flag off-pitch observations, short tracks, overlaps and uncertain shirt colours. |
| Track links | Suggest a join when two same-kit tracks agree on time, motion and position with no close alternative. |
| Control | Require sustained proximity in the image and on the pitch, with limited relative motion. Leave opposing challenges contested. |
| Passes | Check for sustained control at both ends and ball observations along the path. A change of kit suggests a possible turnover. |

### Example from a second clip

On a 935-frame tactical-camera clip at 30 fps, the review found 531 in-bounds ball candidates and assigned control in 52 frames (5.6%). All 52 went to the same kit. With 883 frames unassigned, a team possession percentage would be misleading. No pass met every check. Passes may still have occurred.

These counts measure coverage. Accuracy needs independent labels. Kit colours are learned separately for each clip. A different shirt may belong to an official or a goalkeeper. Track IDs are temporary, and camera drift affects distances.

Results are stored in `data/<video-stem>/review_v42/`. Open `summary.json` for totals, `possession.csv` for frame decisions, `people.csv` for screening reasons, `links.csv` for proposed joins and `events.csv` for pass and turnover candidates.

## Where results go

- `data/<video-stem>/` holds calibration, tracking CSVs, possession, pass candidates and player metrics. Optional `match.json` settings include team names and manually marked events.
- `outputs/<video-stem>/videos/` contains the tactical replay.
- `outputs/<video-stem>/graphs/` contains the team heatmaps.

## Limitations and next tests

- Verify camera alignment against pitch markings, particularly after cuts or zooms.
- Compare ball tracks with manually marked positions during fast movement and occlusion. Predictions can drift when detections disappear.
- Test new jersey colours, camera angles and lighting. Two colour clusters can include referees or goalkeepers.
- Evaluate pass candidates against reviewed events and report both precision and recall. Goals and stoppages currently rely on optional annotations.

## Credits

Built by **Meetraj Vala**. [Pitch Replay by Sujar Henry](https://github.com/Sujar-Henry/pitch-replay) inspired the tactical replay workflow.
