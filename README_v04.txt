COURTSIGHT v0.4 - Batch test (offline)

1. Extract the four files into the existing CourtSight project folder,
   alongside detect.py, filter_v03.py and the videos/ directory.
2. Keep the existing .venv (PyTorch, Ultralytics, OpenCV, NumPy).
3. In the VS Code PowerShell terminal run:
   .\.venv\Scripts\python.exe batch_v04.py

All supported videos in videos/ are processed in alphabetical order, one at
 a time. Each new video starts a new YOLO/ByteTrack process (no tracking IDs
 carried across videos). The same model and thresholds are used for every clip.
 No pitch_roi.json is read. No manual clicks are needed. No files are uploaded.
 Ultralytics may download the model weights on first use.

Results: output_v04/run_<timestamp>/
  settings.json         Exact shared parameters for the run
  summary.csv           Per-video counts, timing, uncertainty, errors
  manual_review.csv     Five sample frames per clip for manual accuracy review
  01_<video name>/
    raw/                v0.2-style raw detections and tracked video
    filtered/           filtered video, CSV, full audit CSV, JSON metrics
    detection.log       Detector logs
    filter.log          Filter logs

The summary is updated after each video. An error on one video does not stop
 the rest. New runs use new directories, so previous results are preserved.
 Status OK means processing succeeded, NOT that detection was accurate.

Optional: only one video (replace filename as needed):
   .\.venv\Scripts\python.exe batch_v04.py --only match.mp4
If GPU memory runs out, rerun ALL videos with smaller settings for comparison:
   .\.venv\Scripts\python.exe batch_v04.py --weights yolo11n.pt --imgsz 960 --ball-imgsz 960
To show rejected detections in red, add --show-rejected.
To retain suspected stationary balls (e.g. free kicks), add --keep-stationary.
All original frames are processed, including 120 fps clips, so this may be slow.

How v0.4 works:
 - Same general YOLO11 detector and tiled ball detection as v0.2.
 - Largest plausible grass-colored region per frame (HSV and morphology).
 - Person foot point outside the grass region is filtered; if no plausible
   region is found, person detections are kept and the frame marked uncertain.
 - Optical flow and homography estimate camera movement on the grass region.
 - Persistent static ball candidates are flagged/hidden by default. Camera
   motion failure resets the temporal segment. Audit CSV retains all detections.
 - Ball candidates are NOT verified ball tracks. Airborne balls are not
   rejected merely for being outside the grass region.

Limitations:
 - Grass color is not the true field boundary; grass outside the field, trees,
   unusual lighting, fences, indoor pitches, close-ups and camera cuts may fail.
 - Real stationary balls may be flagged. The system can still miss the ball
   or players, and spectators standing on grass may be kept.
 - The automatic filter was checked on the original match.mp4 with existing
   v0.2 detections; it was developed using that clip, not an independent test.
 - No new football-specific weights are included; new video inference and
   GPU performance have not been verified here.
 - Offline, multi-pass pipeline; not real-time. Output video has no audio.

Evaluation:
 Keep some clips entirely separate from tuning. Review the same five sample
 frames in each clip using the original and filtered video. Fill in the manual
 review CSV (ball visible/detected: 0 or 1; counts for players and false boxes).
 Candidate coverage is NOT accuracy. For robust results, label more frames,
 compare precision and recall, and test again on untouched clips.
