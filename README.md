# Basketball Ball Tracking & Auto-Scoring (YOLOv26)

Fine-tuned YOLOv26 pipeline (`basketball`, `hoop`, `player`, `referee`) with ball-only trajectory overlay, anti-clutter/ROI gating, and experimental rule-based scoring.

## Run
```powershell
D:\PROJEK\traffic-dashboard\backend\.venv\Scripts\python.exe basketball_portfolio_video.py <video.mp4> --model D:\PROJEK\best.pt --smooth-arc

