"""YOLO26 Basketball Trajectory - Upgraded Portfolio Video Overlay (No Dashboard)."""
import argparse
import csv
import json
import math
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO


def is_scene_cut(prev_gray: np.ndarray | None, curr_gray: np.ndarray, threshold: float) -> bool:
    if prev_gray is None:
        return False
    return float(np.mean(cv2.absdiff(prev_gray, curr_gray))) > threshold


def estimate_shift(prev_small: np.ndarray | None, curr_small: np.ndarray) -> tuple[float, float]:
    """Estimate background translation (dx, dy) via phase correlation."""
    if prev_small is None:
        return 0.0, 0.0
    shift, response = cv2.phaseCorrelate(prev_small.astype(np.float32), curr_small.astype(np.float32))
    if response < 0.08:
        return 0.0, 0.0
    dx, dy = float(shift[0]), float(shift[1])
    if math.hypot(dx, dy) > 45.0:
        return 0.0, 0.0
    return dx, dy


def fit_parabola_points(pts: list[tuple[int, int]], steps: int = 12) -> list[tuple[int, int]]:
    """Fit y = ax^2 + bx + c when x spans enough width; fallback to polyline."""
    if len(pts) < 4:
        return pts
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    if xs.max() - xs.min() < 25.0:
        return pts
    try:
        a, b, c = np.polyfit(xs, ys, 2)
    except np.linalg.LinAlgError:
        return pts
    # Reject inverted/exploded curves
    if abs(a) > 0.02:
        return pts
    x_grid = np.linspace(xs[0], xs[-1], steps)
    y_grid = a * (x_grid ** 2) + b * x_grid + c
    return [(int(round(x)), int(round(y))) for x, y in zip(x_grid, y_grid)]


def draw_hud(frame, w, h, score, attempts, makes, status, fps_est, arc_info, shot_markers, flash_timer):
    overlay = frame.copy()
    cv2.rectangle(overlay, (18, 18), (340, 122), (18, 22, 30), -1)
    cv2.rectangle(overlay, (w - 315, 18), (w - 18, 114), (18, 22, 30), -1)
    pip_x1, pip_y1, pip_x2, pip_y2 = w - 220, h - 165, w - 18, h - 18
    cv2.rectangle(overlay, (pip_x1, pip_y1), (pip_x2, pip_y2), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    fg = (makes / attempts * 100.0) if attempts else 0.0
    cv2.putText(frame, f"PTS: {score}", (32, 56), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 230, 255), 2)
    cv2.putText(frame, f"SHOTS: {makes}/{attempts} ({fg:.0f}%)", (32, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 240, 245), 2)
    status_color = (
        (80, 230, 120) if status == "DETECTED"
        else (0, 190, 255) if status == "PREDICTED"
        else (90, 120, 255)
    )
    cv2.putText(frame, f"{status} | {fps_est:.1f} FPS", (32, 113), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)

    angle_txt = f"{arc_info['angle']:.1f} deg" if arc_info.get("angle") is not None else "--"
    speed_txt = f"{arc_info['peak_speed']:.0f} px/s" if arc_info.get("peak_speed") else "--"
    cv2.putText(frame, "ARC TELEMETRY", (w - 298, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 180, 210), 2)
    cv2.putText(frame, f"Angle: {angle_txt}", (w - 298, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(frame, f"Peak : {speed_txt}", (w - 298, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.rectangle(frame, (pip_x1, pip_y1), (pip_x2, pip_y2), (90, 105, 125), 1)
    cv2.putText(frame, "SHOT CHART", (pip_x1 + 10, pip_y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 210, 225), 1)
    for nx, ny, made in shot_markers:
        mx = int(pip_x1 + 12 + nx * (pip_x2 - pip_x1 - 24))
        my = int(pip_y1 + 28 + ny * (pip_y2 - pip_y1 - 38))
        if made:
            cv2.circle(frame, (mx, my), 5, (70, 230, 110), -1)
        else:
            cv2.line(frame, (mx - 4, my - 4), (mx + 4, my + 4), (60, 80, 255), 2)
            cv2.line(frame, (mx + 4, my - 4), (mx - 4, my + 4), (60, 80, 255), 2)

    if flash_timer > 0:
        cv2.putText(frame, "+2 PTS!", (w // 2 - 95, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 240, 120), 4)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--ball-class-id", type=int, default=32)
    p.add_argument("--hoop-class-id", type=int, default=-1, help="Set >=0 if custom model has hoop class")
    p.add_argument("--conf", type=float, default=0.15)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device", default="0")
    p.add_argument("--rim", nargs=4, type=float, default=[0.42, 0.25, 0.51, 0.34])
    p.add_argument("--max-jump", type=float, default=180.0)
    p.add_argument("--max-pred-gap", type=int, default=5)
    p.add_argument("--max-lost", type=int, default=14)
    p.add_argument("--cut-threshold", type=float, default=42.0)
    p.add_argument("--smooth-arc", action="store_true", help="Enable quadratic parabolic arc smoothing")
    p.add_argument("--output", default="D:\\PROJEK\\portfolio_basket.mp4")
    p.add_argument("--csv", default="D:\\PROJEK\\trajectory.csv")
    p.add_argument("--summary", default="D:\\PROJEK\\summary.json")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    use_cuda = args.device != "cpu"
    model = YOLO(args.model)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Gagal buka video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    rim_box = [
        float(args.rim[0] * w), float(args.rim[1] * h),
        float(args.rim[2] * w), float(args.rim[3] * h),
    ]
    rx1, ry1, rx2, ry2 = map(int, rim_box)

    # (frame_no, x, y, is_pred)
    trail: deque[tuple[int, int, int, bool]] = deque(maxlen=48)
    prev_cut_gray = None
    prev_shift_gray = None
    last_det = None
    vel = (0.0, 0.0)
    lost = 0
    frame_no = 0
    scene_cuts = 0

    shot_state = "IDLE"
    cooldown = 0
    flash_timer = 0
    score = 0
    attempts = 0
    makes = 0
    shot_markers = []
    arc_pts: list[tuple[int, int]] = []
    arc_info = {"angle": None, "peak_speed": 0.0}
    rows = []

    classes_filter = [args.ball_class_id] + ([args.hoop_class_id] if args.hoop_class_id >= 0 else [])

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = cv2.getTickCount()

        cut_gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
        shift_gray = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)

        if is_scene_cut(prev_cut_gray, cut_gray, args.cut_threshold):
            scene_cuts += 1
            trail.clear()
            last_det = None
            vel = (0.0, 0.0)
            lost = 0
            shot_state = "IDLE"
            arc_pts.clear()
            status = "SCENE RESET"
        else:
            status = "IDLE"
            dx_s, dy_s = estimate_shift(prev_shift_gray, shift_gray)
            dx, dy = dx_s * (w / 320.0), dy_s * (h / 180.0)
            if abs(dx) > 0.5 or abs(dy) > 0.5:
                shifted = deque(maxlen=trail.maxlen)
                for f_no, x, y, is_p in trail:
                    shifted.append((f_no, int(round(x + dx)), int(round(y + dy)), is_p))
                trail = shifted
                arc_pts = [(int(round(x + dx)), int(round(y + dy))) for x, y in arc_pts]
                if last_det is not None:
                    last_det = (int(round(last_det[0] + dx)), int(round(last_det[1] + dy)))
                if args.hoop_class_id < 0 and shot_state == "IDLE":
                    rim_box = [
                        rim_box[0] + dx, rim_box[1] + dy,
                        rim_box[2] + dx, rim_box[3] + dy,
                    ]
                    rx1, ry1, rx2, ry2 = map(int, rim_box)

        prev_cut_gray = cut_gray
        prev_shift_gray = shift_gray

        res = model.predict(
            frame, classes=classes_filter, conf=args.conf,
            imgsz=args.imgsz, device=args.device, half=use_cuda, verbose=False
        )[0]

        best_ball = None
        best_hoop = None
        if res.boxes is not None and len(res.boxes) > 0:
            for box, conf, cls_id in zip(
                res.boxes.xyxy.tolist(),
                res.boxes.conf.tolist(),
                res.boxes.cls.int().tolist(),
            ):
                if cls_id == args.hoop_class_id:
                    if best_hoop is None or conf > best_hoop[1]:
                        best_hoop = (box, float(conf))
                    continue
                if cls_id != args.ball_class_id:
                    continue
                x1, y1, x2, y2 = box
                c = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                if last_det is not None and math.dist(c, last_det) > args.max_jump * (lost + 1):
                    continue
                if best_ball is None or conf > best_ball[1]:
                    best_ball = (c, float(conf), box)

        if best_hoop is not None and shot_state == "IDLE":
            hbox, _ = best_hoop
            alpha = 0.18
            rim_box = [(1 - alpha) * rim_box[i] + alpha * hbox[i] for i in range(4)]
            rx1, ry1, rx2, ry2 = map(int, rim_box)

        current_pt = None
        if best_ball is not None:
            c, conf, box = best_ball
            if last_det is not None:
                dt = max((lost + 1) / fps, 1e-6)
                vx = (c[0] - last_det[0]) / dt
                vy = (c[1] - last_det[1]) / dt
                vel = (0.7 * vel[0] + 0.3 * vx, 0.7 * vel[1] + 0.3 * vy)
                speed = math.hypot(vx, vy)
                arc_info["peak_speed"] = max(arc_info["peak_speed"], speed)
            last_det = c
            current_pt = c
            lost = 0
            status = "DETECTED"
            trail.append((frame_no, c[0], c[1], False))
            arc_pts.append(c)
            if len(arc_pts) > 24:
                arc_pts.pop(0)
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 120), 2)
            rows.append([frame_no, round(frame_no / fps, 3), c[0], c[1], round(conf, 4), 0])
        else:
            lost += 1
            if last_det is not None and lost <= args.max_pred_gap:
                t_gap = lost / fps
                px = int(round(last_det[0] + vel[0] * (1.0 / fps)))
                py = int(round(last_det[1] + vel[1] * (1.0 / fps) + 0.5 * 450.0 * (t_gap ** 2)))
                current_pt = (px, py)
                status = "PREDICTED"
                trail.append((frame_no, px, py, True))
                rows.append([frame_no, round(frame_no / fps, 3), px, py, 0.0, 1])
            elif lost > args.max_lost:
                if shot_state == "ABOVE_RIM":
                    attempts += 1
                    shot_markers.append((min(max(rx1 / w, 0.0), 1.0), min(max(ry1 / h, 0.0), 1.0), False))
                trail.clear()
                last_det = None
                vel = (0.0, 0.0)
                shot_state = "IDLE"
                arc_pts.clear()

        if cooldown > 0:
            cooldown -= 1
            if cooldown == 0 and shot_state == "COOLDOWN":
                shot_state = "IDLE"

        if current_pt is not None:
            bx, by = current_pt
            if shot_state == "IDLE" and rx1 <= bx <= rx2 and by < ry1:
                shot_state = "ABOVE_RIM"
            elif shot_state == "ABOVE_RIM" and rx1 <= bx <= rx2 and ry1 <= by <= ry2 and cooldown == 0:
                score += 2
                makes += 1
                attempts += 1
                cooldown = int(fps * 1.5)
                flash_timer = int(fps * 1.0)
                shot_state = "COOLDOWN"
                shot_markers.append((min(max(bx / w, 0.0), 1.0), min(max(by / h, 0.0), 1.0), True))
                if len(arc_pts) >= 2:
                    p0, p1 = arc_pts[0], arc_pts[-1]
                    dx_a, dy_a = p1[0] - p0[0], p0[1] - p1[1]
                    arc_info["angle"] = math.degrees(math.atan2(abs(dy_a), max(abs(dx_a), 1)))
                arc_pts.clear()

        if flash_timer > 0:
            flash_timer -= 1

        # Draw gap-guarded trajectory (with optional parabolic arc smoothing)
        pts = list(trail)
        if args.smooth_arc and len(pts) >= 5:
            # Group into contiguous segments
            segments: list[list[tuple[int, int, bool]]] = []
            curr_seg: list[tuple[int, int, bool]] = []
            prev_f = None
            for f_no, x, y, is_p in pts:
                if prev_f is not None and (f_no - prev_f) > args.max_pred_gap + 2:
                    if curr_seg:
                        segments.append(curr_seg)
                    curr_seg = []
                curr_seg.append((f_no, x, y, is_p))
                prev_f = f_no
            if curr_seg:
                segments.append(curr_seg)

            for seg in segments:
                raw_xy = [(x, y) for _, x, y, _ in seg]
                curve = fit_parabola_points(raw_xy, steps=max(len(raw_xy) * 2, 8))
                for i in range(1, len(curve)):
                    thickness = 1 + int(5 * i / len(curve))
                    cv2.line(frame, curve[i - 1], curve[i], (0, 145, 255), thickness)
        else:
            for i in range(1, len(pts)):
                f0, x0, y0, _ = pts[i - 1]
                f1, x1, y1, pred1 = pts[i]
                if f1 - f0 > args.max_pred_gap + 2:
                    continue
                color = (0, 180, 255) if pred1 else (0, 140, 255)
                thickness = 1 + int(5 * i / len(pts))
                cv2.line(frame, (x0, y0), (x1, y1), color, thickness)

        rim_color = (0, 240, 120) if flash_timer > 0 else (255, 200, 0)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), rim_color, 2)

        elapsed = (cv2.getTickCount() - t0) / cv2.getTickFrequency()
        fps_est = 1.0 / max(elapsed, 1e-6)
        draw_hud(frame, w, h, score, attempts, makes, status, fps_est, arc_info, shot_markers, flash_timer)

        out.write(frame)
        if args.show:
            prev = cv2.resize(frame, (1280, 720)) if w > 1280 else frame
            cv2.imshow("Portfolio Basketball", prev)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        frame_no += 1

    cap.release()
    out.release()
    if args.show:
        cv2.destroyAllWindows()

    with open(args.csv, "w", newline="") as f:
        w_csv = csv.writer(f)
        w_csv.writerow(["frame", "detik", "x", "y", "conf", "is_pred"])
        w_csv.writerows(rows)

    with open(args.summary, "w") as f:
        json.dump({
            "frames": frame_no,
            "score": score,
            "makes": makes,
            "attempts": attempts,
            "scene_cuts_reset": scene_cuts,
            "peak_speed_px_s": round(arc_info["peak_speed"], 1),
            "smooth_arc": args.smooth_arc,
        }, f, indent=2)

    print(f"Done -> {args.output} | PTS: {score} ({makes}/{attempts}) | Cuts: {scene_cuts}")


if __name__ == "__main__":
    main()
