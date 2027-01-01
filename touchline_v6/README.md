# Touchline V6 · Team shape

Start the usual dashboard and enable **V6 team shape** above V5. Turn it off to return. Pick the correct attacking direction for the period you are inspecting. A single direction applies to the export, so analyse halves separately. No new calibration or detection run is needed.

V4.2 player rows take priority when available. Original team coordinates exclude interpolated rows. The two label systems may differ. Pitch dimensions are 105 × 68 m. Width and depth measure the visible lateral and longitudinal spans. Mean radius averages distances to the visible group centre. Compare periods with similar player counts.

The automatic keeper rule only removes a deep, isolated central player among eleven tracks. Select an ID to override. Verify the keeper is absent when working with ten tracks. The map groups players by longitudinal gaps of at least 6 m or band spans over 10 m. Three to five separated bands with ten presumed outfield tracks must repeat for five consecutive frames. Five frames can be a fraction of a second. The result describes temporary spacing, not a starting lineup or verified tactical roles. A missing estimate is normal in cropped footage. CSV includes frames with usable tracks for the selected team only. Check the replay for duplicate tracks, camera drift and change of ends.

## Optional detector experiment

Run from the project root. Replace match.mp4 with a clip in input_videos. Use the same labelled audit for both tests. Skip the first command if ball_audit_30_42.json already exists for that clip. Run each detector separately. The second environment keeps RF-DETR dependencies isolated and may require a large download and a compatible Python installation. Close the dashboard before benchmarking on limited RAM.

```powershell
.\.venv\Scripts\python.exe .\analysis\benchmark_ball.py --video "match.mp4"
.\.venv\Scripts\python.exe .\touchline_v6\compare.py --video "match.mp4" --model yolo
py -m venv .venv-rf
.\.venv-rf\Scripts\python.exe -m pip install rfdetr opencv-python
.\.venv-rf\Scripts\python.exe .\touchline_v6\compare.py --video "match.mp4" --model rf
```

Compare the v6 CSVs under the clip's data directory. Each detector uses a 0.2 threshold and its highest scoring sports ball. Tolerance is 1% of frame width. CPU timings exclude loading, decoding and a warmup. YOLO uses 960 input size and RF-DETR Nano uses its default resolution. Person counts alone cannot measure detection accuracy. The experiment never replaces tracking data. Keep .venv-rf out of Git.

Run tests with `python touchline_v6/test_shape.py`. To undo the dashboard update restore dashboard/match_dashboard.py from the printed backup folder.
