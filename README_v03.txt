CourtSight v0.3 — offline filtering test

Place filter_v03.py and pitch_roi.json in your existing CourtSight project.
Keep videos/match.mp4 and output_v02/match_detections.csv from v0.2.
The included pitch_roi.json is manually calibrated for the supplied 157-frame clip only.

PowerShell:
.\.venv\Scripts\python.exe filter_v03.py --radius 18 --stationary-seconds 0.6 --show

If your filenames differ, use --video and --detections to specify them.
Outputs: output_v03/match_filtered.mp4, match_detections.csv, match_audit.csv.
The audit CSV contains all original detections and the reason each was kept or removed.
No YOLO inference is performed; no new dependencies beyond OpenCV and NumPy.
For another video, use --roi new_pitch.json and select the ground-level pitch boundary
on the first and last frame, with the same number/order of vertices. Intermediate
polygons are interpolated; add manual keyframes for larger camera movements.
The motion estimation uses the upper portion of the selected pitch to avoid foreground
fence texture in this clip. This is a heuristic and may need changing for other footage.

The 18px radius (at 960px working width) and 0.6s persistence are tuned to this short
clip. They can reject a genuinely stationary ball. The remaining candidates are not
verified ball positions. This is an offline two-pass test, not live tracking.
