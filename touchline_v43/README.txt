Run from the project root after V4.2 processing.
.\.venv\Scripts\python.exe .\touchline_v43\scan.py --video "match.mp4"
.\.venv\Scripts\python.exe -m streamlit run dashboard/match_dashboard.py --server.address 127.0.0.1
Choose the clip and enable V4.3 ball review. Confirm a cyan proposal only when the footage shows the ball. Leave uncertain frames pending. Include reviewed frames to undo. Decisions are stored per input hash in data/<clip>/review_v43 and are excluded from Git. Export reviewed results from the panel. Original V4 and V4.2 estimates remain unvalidated. Rebuild the base analysis and rerun scan.py after changing clips or mappings. Only run one job per clip at a time.
