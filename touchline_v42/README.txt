Touchline V4.2 | Local review
Run the downloaded zip from the Football-Analytics root with the project interpreter.
Use --video followed by an MP4 filename from input_videos. Add --no-ui to avoid starting Streamlit.
For subsequent matches, process and calibrate the clip in your usual workflow first.
Then run the same ZIP with its filename. Use --rebuild after changing calibration or tracking.
This refreshes the experimental V4 and V4.1 candidates. Do not replace the video with
a different file of the same name. Give each new clip its own name.

The package adds touchline_v42/ and, on compatible dashboards, a per-match toggle.
Existing source changes are backed up under backup_touchline42_<number>. To undo, restore
dashboard/match_dashboard.py from the first backup. The original analysis CSVs stay intact.
An unrecognised dashboard is left alone. The launcher then uses touchline_v42/view.py.
Streamlit runs locally. Ctrl+C stops it. No API key, model download or video export is needed.
Cached V4/V4.1 data is preferred. If unavailable, the included earlier stages run with
--no-preview and require a completed V3 match and the original tracking and camera files.
The shirt recheck uses local FFmpeg. If unavailable, the original kit evidence is used.
The memory-saving settings limit worker threads. Use short continuous wide shots.

Results in data/<clip>/review_v42
people.csv         Original and proposed IDs, role screening and reasons per observation
possession.csv     Per-frame estimates, including reasons for withheld assignments
links.csv          Suggested track joins, using original ID @ first frame
events.csv         Possible passes or turnovers with estimated metres and duration
summary.json       Coverage counts

Kit labels are learned per clip, unrelated to the old team IDs. Marker colours are symbolic.
Roles are heuristic. Outside includes mapping errors. Other shirt can mean an official,
goalkeeper or colour error. Staff or referees with similar shirts may pass these filters.
A close same-kit overlap is flagged and suppressed. Tracks link across short gaps with
mutual nearest endpoint and motion checks. Review IDs are provisional and may fragment.
The pitch map assumes a 105 x 68 metre pitch. Errors in calibration, camera cuts or
airborne balls affect the distances. V4 uses bright visual ball candidates only.
Control requires proximity in pixels and metres with limited relative motion over time.
Possible passes require two different sustained tracks of the same kit with intermediate
ball evidence. Different kits give possible turnovers. Unseen events remain uncounted.
Counts measure evidence coverage. The review does not replace the tactical replay, player
statistics or heatmaps on the original dashboard. Switch off the toggle to see those.
