# Football Analytics

An AI-powered football video analytics system that transforms match footage into tactical visualizations and player performance statistics.

## Features

- Player detection using YOLOv8
- Multi-object tracking using BoT-SORT
- Team classification using K-Means clustering
- Ball tracking using Kalman filtering
- Ball recovery and outlier detection
- Camera movement compensation
- Dynamic homography
- 2D tactical replay
- Ball possession estimation
- Pass detection
- Player speed and distance estimation
- Team heatmaps
- Interactive Streamlit dashboard
- Multiple video support

## Technology Stack

- Python
- OpenCV
- Ultralytics YOLOv8
- NumPy
- Pandas
- Scikit-learn
- Streamlit

## Project Structure

    Football-Analytics/
    ├── analysis/
    ├── ball_tracking/
    ├── dashboard/
    ├── experiments/
    ├── pitch_mapping/
    ├── player_tracking/
    ├── config.py
    ├── calibrate_match.py
    ├── match_geometry.py
    ├── match_settings.py
    ├── run_match.py
    └── requirements.txt

## Installation

Create a virtual environment and install dependencies.

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt

## Usage

Create the input_videos and models directories.

Place your football footage inside input_videos and supply the required model weights inside models.

Run the analysis pipeline.

    python run_match.py --video "match.mp4"

Launch the dashboard.

    python -m streamlit run dashboard/match_dashboard.py

## Limitations

- Tracking accuracy depends on video quality.
- Pitch calibration requires manual assistance.
- Possession and pass detection are estimates.
- Camera cuts and occlusions may affect accuracy.
- Model weights and sample footage are excluded from this repository.
- Testing across additional matches is ongoing.

## Reference

Inspired by the Pitch Replay project by Sujar Henry.

https://github.com/Sujar-Henry/pitch-replay

## Author

Meetraj Vala
