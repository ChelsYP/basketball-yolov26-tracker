# Basketball Ball Tracking & Auto-Scoring Showreel (YOLOv26)

Fine-tuned YOLOv26 (`basketball`, `hoop`, `player`, `referee`) pipeline for ball tracking, segmented EMA trajectory trails, and rule-based auto-scoring on short showreel clips.

## Current Pipeline Configuration
- **Script:** `scripts/opt_10s_auto_rim.py`
- **Key settings:** `conf=0.25`, `imgsz=960`, `MAX_JUMP=150.0`, `CATCH_TIMEOUT_S=1.4`, `CUT_THRESHOLD=42.0`, `TRAIL_MAXLEN=26`, `TRAIL_EMA_ALPHA=0.45`, and auto-lock ring with scene-cut reset (`MANUAL_RIM_NORM=None`).
- **HUD & overlays:** Solid top-left score box (`PTS`, `SHOTS`, FG%), `+2 PTS!` flash, rim ROI + gate overlay (`DRAW_RIM_ROI=True`), ball bounding boxes disabled (`DRAW_BALL_BOX=False`).
- **Reference 10s telemetry (`outputs/summary.json`):** `302` frames, `raw_ball=181` -> `accepted_ball=164`, `near_rim=124`, `score=2` (`1/1` make at `t=5.3s`, `0` timeout/exit/lost misses).

## Engineering Notes & Limitations
- **Multi-hoop auto-lock:** Area/center scoring and scene-cut resets help prevent stale locks, though wide-angle multi-hoop cuts can still drift toward a secondary hoop.
- **Segmented EMA trail:** Cuts ribbons on large frame gaps (`MAX_GAP + 2`) or jumps (`> 95 px`) to avoid court-wide sagging curves.
- **Artifacts:** Telemetry lives in `outputs/summary.json` and `outputs/trajectory.csv`; `.pt` weights and H.264 exports (`opt_10s_h264.mp4`) are excluded from Git (attach via GitHub Releases if needed).
