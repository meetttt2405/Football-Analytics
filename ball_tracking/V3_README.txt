Football Analytics | V3 experimental offline ball tracker

Extract ball_v3.py into ball_tracking. Run in PowerShell at the project root
after V2.1 has produced data/<video stem>/ball_tracking_v21.csv.

.\.venv\Scripts\python.exe .\ball_tracking\ball_v3.py --video "0bfacc_0.mp4"

Use the actual MP4 filename inside input_videos. Keep distinct names for
different videos. Use only matching V2.1 and stabilized_player_tracking.csv
files. The player file is optional. No extra packages beyond OpenCV and NumPy.

V3 filters brief implausible jumps and searches for a light ball between
two existing positions using local contrast, player feet when available,
and movement continuity. Designed for continuous wide shots. Camera cuts,
long occlusions, bright clothing and other balls may cause errors.
Local_Visual means an image candidate. Interpolated means a short estimate.
Do not count either as confirmed possession.

Only ball_tracking_v3.csv and *_v3_comparison.csv in the selected data
folder are written. Reruns replace those V3 outputs. The comparison uses
existing matching ball_audit_*.json labels after all predictions are saved.
Tolerance is 1 percent of frame width. The dashboard remains unchanged.
To assess generalization, label a fresh sample before comparing versions.
