# Basketball Ball Tracking & Auto-Scoring Showreel (YOLOv26)

Fine-tuned YOLOv26 (`basketball`, `hoop`, `player`, `referee`) pipeline for ball tracking, parabolic arc overlays, and rule-based auto-scoring on short showreel clips.

## Final 10s Showreel Configuration
- **Script:** `scripts/opt_10s_manual_rim.py`
- **Key settings:** `conf=0.25`, `imgsz=960`, `MAX_JUMP=260.0`, `CATCH_TIMEOUT_S=1.4`, `SMOOTH_ARC=True` (`fit_parabola_points`), and `MANUAL_RIM_NORM=[0.43, 0.19, 0.53, 0.31]` to prevent multi-hoop drift.
- **HUD & overlays:** Solid top-left score box (`PTS`, `SHOTS`, FG%), `+2 PTS!` flash, rim/crossing gate lines, and ball bounding box.
- **Verified 10s run (`outputs/summary.json`):** `302` frames, `raw_ball=181` -> `accepted_ball=164`, `near_rim=124`, `score=2` (`1/1` make at `t=5.3s`, `0` timeout/exit/lost misses).

## Engineering Notes & Limitations
- **Auto-lock vs. manual rim anchor:** Auto-lock + scene-cut reset still drifted to the far/right hoop on wide-angle multi-hoop cuts; manual normalized rim locking is used for verified single-clip showreels.
- **Arc smoothing trade-off:** Full-trail `polyfit` produces smooth arcs on short shot clips, but can sag across the court if a clip contains long dribble/pass segments.
- **Artifacts:** Telemetry lives in `outputs/summary.json` and `outputs/trajectory.csv`; `.pt` weights and H.264 exports (`opt_10s_h264.mp4`) are excluded from Git (attach via GitHub Releases if needed).
