# Touchline · Football Analytics

Touchline turns a single-camera football clip into a **2D tactical replay**, team heatmaps and a frame-by-frame record of estimated ball control. It runs locally with Python, OpenCV, YOLOv8 and Streamlit.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-164A41?logo=opencv&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-111827)
![Streamlit](https://img.shields.io/badge/Streamlit-CC3744?logo=streamlit&logoColor=white)

[Run locally](#run-locally) · [Find a dashboard view](#dashboard-views) · [See the V5 results](#v5-results)

**Start with the replay.** A short, uninterrupted wide shot and a few pitch landmarks are enough to try the main workflow. The optional V5 review learns from ball positions you accept or reject and ranks uncertain positions in other clips.

| Goal | What to run |
|---|---|
| See a match from above | Base pipeline and dashboard |
| Inspect player IDs and estimated control | Add the V4.2 review |
| Review missing ball positions and score new proposals | Add the V4.3 scan, then open V5 in the dashboard |

## Watch the attack

<p align="center">
  <img src="docs/replay.gif" width="620" alt="Top-down replay of Blue advancing toward the right penalty area against White">
</p>

Blue and white dots represent tracked players. Yellow marks the estimated ball position when available. This eight-second excerpt shows the tactical view. The local dashboard plays it alongside the original footage.

| Blue | White |
|:---:|:---:|
| ![Blue team observation density](docs/team_1_heatmap.webp) | ![White team observation density](docs/team_2_heatmap.webp) |

Blue's strongest hotspot sits just outside the lower edge of the right penalty area. White's sits inside the box. Warmer colours indicate more observations within each map. Areas outside the camera view have little or no data.

## Run locally

Use Windows PowerShell on a computer with Python, Git and a desktop display. Calibration opens a separate OpenCV window. Start with a 15–30 second MP4 that shows clear pitch markings and contrasting kits. No API key is required.

### 1. Set up the project

```powershell
git clone https://github.com/meetttt2405/Football-Analytics.git
Set-Location Football-Analytics
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path input_videos, models | Out-Null
```

Place your clip in `input_videos/` and the YOLOv8 nano weights in `models/yolov8n.pt`. Only the standalone [pitch detector](pitch_mapping/pitch_detection.py) needs `models/pitch_model.pt`. The main calibration workflow uses landmark pairs and camera motion. Videos and weights are excluded from Git. See [config.py](config.py) for paths.

### 2. Calibrate and track

Replace `match.mp4` with your filename. Give each clip a unique name so its calibration and tracking stay separate.

```powershell
$video = "match.mp4"
.\.venv\Scripts\python.exe .\run_match.py --video $video
```

1. In the video on the left, click a line intersection such as a penalty-area corner. Click the corresponding yellow landmark on the pitch diagram.
2. Confirm at least four pairs. Aim for five or six spread across the visible pitch. Press **U** to undo or right-click a video point to remove it.
3. Press **S** and wait for **SAVED**. Use **N** and **P** to inspect other frames. Check that the overlay follows the painted lines and save another calibration if it drifts.
4. Press **Q** in the calibration window to finish. Let the remaining stages run until the terminal reports the results folder.

The base run writes `outputs/<clip>/videos/full_tactical_replay.mp4`. For `match.mp4`, the folder name is `match`.

For replay and heatmaps alone, skip to step 4.

### 3. Prepare the optional V5 review

Run these in order after the base analysis finishes. Keep the same PowerShell session so `$video` stays defined.

```powershell
.\.venv\Scripts\python.exe .\touchline_v42\review.py --video $video
.\.venv\Scripts\python.exe .\touchline_v43\scan.py --video $video
```

V4.2 screens player observations and proposes track links. V4.3 searches short gaps between ball observations. V5 uses those results when you open the dashboard. The optional stages also need to run for clips uploaded through Streamlit.

To export a separate tracking video with yellow ball markers and cyan proposals, repeat the scan with `--export`. This video shows the proposals before manual review.

```powershell
.\.venv\Scripts\python.exe .\touchline_v43\scan.py --video $video --export
```

### 4. Open the dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\dashboard\match_dashboard.py --server.address 127.0.0.1
```

Choose your clip under **Processed match**. For previously processed clips, this is the only command needed to reopen the dashboard.

You can also upload an MP4 up to 200 MB through **Upload or analyse a video**. Choose **Use cached tracking** for a normal run, **Adjust calibration** for alignment problems or **Rebuild tracking** to replace detections. The upload workflow runs the base pipeline. Follow step 3 to enable the later reviews.

## Dashboard views

The first enabled review switch determines which screen opens. Turn it off to reveal the next available view. Switching views preserves your decisions.

| To see | Choose |
|---|---|
| Label counts, model checks and a downloadable review CSV | **V5 verification** |
| Before, current and after frames for each proposed ball position | Turn off V5 and enable **V4.3 ball review** |
| Interactive 2D pitch, control decisions and suggested ID links | Turn off V5 and V4.3, then enable **V4.2 player & possession review** |
| Original tactical replay, possession methods, team heatmaps, pass review and player stats | Turn off all three switches |

In **Ball review**, accept a position only when the ball is visible inside the cyan marker. Reject a clear miss or leave an uncertain frame pending. Select **Include reviewed frames** to revisit a decision. Changes are saved locally for that analysis run.

## How it works

```mermaid
flowchart TD
    A[Football clip] --> B[YOLOv8 and BoT-SORT]
    A --> C[Pitch calibration and camera motion]
    B --> D[Player and ball tracks]
    C --> E[Pitch coordinates]
    D --> E
    E --> F[Tactical replay and heatmaps]
    E --> G[Player and control review]
    G --> H[Short-gap ball proposals]
    H --> I[Manual decisions]
    I --> J[Reviewed control and pass estimates]
    I --> K[V5 scoring on other clips]
```

- **Pitch mapping** uses a homography to project image positions onto a 105 × 68 metre pitch. Camera motion updates the mapping across frames.
- **Player review** checks shirt colour, position and movement. A review ID can span multiple original tracks. It can still change after an overlap.
- **Ball verification** uses logistic regression with features such as trajectory changes, gap duration and distance to nearby players. V5 needs at least 24 labelled examples from other clips, including five accepts and five rejects, to score a new clip. Scores help prioritise review. They never overwrite manual labels.
- **Possession and passes** require sustained proximity and limited relative motion. A possible pass also needs evidence of ball travel between two controlled touches. The original dashboard keeps its own estimates.

## V5 results

The following results come from a different clip than the replay above. A 935-frame tactical-camera clip at 30 fps provided **133 proposed ball positions**. The reviewer accepted 81 and rejected 52. V5 held out groups of complete gaps in five rounds so frames from the same gap stayed together.

| Check | Result |
|---|---:|
| Always predict the most common label | 81 / 133 (60.9%) |
| V5 agreement with the reviewer | 95 / 133 (71.4%) |
| Accepted proposals among scores of 0.85 or higher | 5 / 9 |
| Frames assigned control before → after review | 52 → 64 |
| Possible passes meeting all checks | 0 |

V5 matched 14 more decisions than the baseline. This test covered proposed positions in one clip. It did not measure full-video tracking accuracy or performance on unseen matches. Only 64 of 935 frames received a control assignment, so this clip cannot support a reliable team possession split. Zero qualifying passes leaves open the possibility of missed passes.

### Check the ball tracker separately

To compare raw YOLO, V1 and V3 estimates against hand-marked ball centres, run this after the base pipeline. The audit samples frames across the clip. It measures a different task from V5 proposal verification.

```powershell
.\.venv\Scripts\python.exe .\analysis\benchmark_ball.py --video "match.mp4" --samples 30 --seed 42
```

Click the ball centre when visible. Press **O** for out of view, **S** for hidden or uncertain, **B** to go back and **Q** to save and quit. The exploratory tolerance is 1% of frame width. Keep hidden frames separate from visible misses.

## Project guide

| Entry point | Responsibility |
|---|---|
| [run_match.py](run_match.py) | Run tracking, mapping, replay and base analysis |
| [config.py](config.py) and [match_settings.py](match_settings.py) | Resolve paths and clip-specific settings |
| [calibrate_match.py](calibrate_match.py) and [match_geometry.py](match_geometry.py) | Save landmark pairs, estimate camera motion and project positions |
| [player_tracking/](player_tracking/) and [ball_tracking/](ball_tracking/) | Detect and track people and the ball |
| [analysis/](analysis/) | Estimate possession, passes, movement and heatmaps |
| [touchline_v42/](touchline_v42/) | Screen player observations and review track links |
| [touchline_v43/](touchline_v43/) | Propose ball positions in short gaps and collect decisions |
| [touchline_v5/](touchline_v5/) | Score proposals from manual labels and review control continuity |
| [dashboard/match_dashboard.py](dashboard/match_dashboard.py) | Launch the local Streamlit interface |

## Files and recovery

| Path | Contents |
|---|---|
| `data/<clip>/` | Calibration, tracking, base possession and pass data |
| `data/<clip>/review_v42/` | Screened players, ID links, frame decisions and events |
| `data/<clip>/review_v43/<run>/` | Checkpoints, positions and manual labels in `decisions.json` |
| `outputs/<clip>/videos/` | Base replay and optional `touchline_v43.mp4` |
| `outputs/<clip>/graphs/` | Team heatmaps |

**Back up the clip and its data folder together.** A fresh clone does not include your local reviews. The selected V4.3 run is recorded in `review_v43/selected.json`. To keep a portable table of the manual labels, use **Download V5 review**.

- **Interrupted base ball detection** — Repeat the base command without `--retrack`. The detector saves progress every 25 frames. Other stages may restart.
- **Low memory** — Close Streamlit during processing. Add `--no-replay` to the base command to skip rendering. Run one job per clip.
- **Interrupted scan or export** — Repeat the same V4.3 command. Completed 120-frame blocks are reused when inputs match.
- **Pitch drift** — Use `--calibrate` and `--remap` with the base command. Use `--retrack` only when you need fresh detections. After changing calibration or tracking, rerun V4.2 with `--rebuild`, then repeat V4.3. A new run may have different candidates.

## Limitations

Camera cuts, distant players, similar kits, airborne balls and occlusion can all introduce errors. Heatmaps cover observed locations only. Verify important events against the original footage.

### Next tests

- Evaluate V5 on a match excluded from training, with a different stadium and kit colours.
- Measure ID switches during overlaps and missed detections near the touchline.
- Compare pass candidates with annotated events and report precision and recall.

## Credits

Built by **Meetraj Vala**. [Pitch Replay by Sujar Henry](https://github.com/Sujar-Henry/pitch-replay) inspired the tactical replay workflow.
