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


def fit_parabola_points(pts: list[tuple[int, int]], steps: int = 12) -> list[tuple[int, int]]:
    if len(pts) < 4:
        return pts
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    if xs.max() - xs.min() < 30.0:
        return pts
    try:
        a, b, c = np.polyfit(xs, ys, 2)
    except np.linalg.LinAlgError:
        return pts
    if abs(a) > 0.015:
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
    cv2.putText(frame, f"PTS: {score}", (32, 56), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 230, 120), 2)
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
    p.add_argument("--model", default="D:\\PROJEK\\best.pt")
    p.add_argument("--ball-class-id", type=int, default=0)
    p.add_argument("--hoop-class-id", type=int, default=1)
    p.add_argument("--lock-hoop", action="store_true", help="Lock hoop anchor after initial detections")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device", default="0")
    p.add_argument("--rim", nargs=4, type=float, default=[0.42, 0.25, 0.51, 0.34])
    p.add_argument("--court-roi", nargs=4, type=float, default=[0.04, 0.12, 0.96, 0.95])
    p.add_argument("--max-jump", type=float, default=220.0)
    p.add_argument("--max-pred-gap", type=int, default=6)
    p.add_argument("--max-lost", type=int, default=18)
    p.add_argument("--catch-timeout", type=float, default=1.4, help="Seconds before armed shot resolves as miss on player catch/exit")
    p.add_argument("--cut-threshold", type=float, default=42.0)
    p.add_argument("--smooth-arc", action="store_true")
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

    cx1, cy1, cx2, cy2 = (
        args.court_roi[0] * w, args.court_roi[1] * h,
        args.court_roi[2] * w, args.court_roi[3] * h,
    )
    rim_box = [
        float(args.rim[0] * w), float(args.rim[1] * h),
        float(args.rim[2] * w), float(args.rim[3] * h),
    ]
    hoop_samples = 0
    hoop_locked = False
    static_bank: dict[tuple[int, int], int] = {}

    trail: deque[tuple[int, int, int, bool]] = deque(maxlen=42)
    prev_cut_gray = None
    last_det = None
    prev_pt = None
    vel = (0.0, 0.0)
    lost = 0
    frame_no = 0
    scene_cuts = 0

    armed_above = False
    armed_frames = 0
    armed_start_frame = -1
    armed_last_seen_frame = -1
    catch_timeout_misses = 0
    catch_timeout_frames = max(1, int(round(args.catch_timeout * fps)))

    cooldown = 0
    flash_timer = 0
    score = 0
    attempts = 0
    makes = 0
    shot_markers = []
    arc_pts: list[tuple[int, int]] = []
    arc_info = {"angle": None, "peak_speed": 0.0}
    rows = []

    def resolve_armed_miss(marker_x: float, marker_y: float, reason: str) -> None:
        nonlocal attempts, armed_above, armed_frames, armed_start_frame, armed_last_seen_frame, catch_timeout_misses
        attempts += 1
        if reason == "catch_timeout":
            catch_timeout_misses += 1
        shot_markers.append((min(max(marker_x / w, 0.0), 1.0), min(max(marker_y / h, 0.0), 1.0), False))
        armed_above = False
        armed_frames = 0
        armed_start_frame = -1
        armed_last_seen_frame = -1

    classes_filter = [args.ball_class_id] + ([args.hoop_class_id] if args.hoop_class_id >= 0 else [])

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = cv2.getTickCount()

        cut_gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
        if is_scene_cut(prev_cut_gray, cut_gray, args.cut_threshold):
            if armed_above and armed_frames >= 2:
                resolve_armed_miss(rim_box[0], rim_box[1], "scene_cut")
            scene_cuts += 1
            trail.clear()
            last_det = None
            prev_pt = None
            vel = (0.0, 0.0)
            lost = 0
            arc_pts.clear()
            status = "SCENE RESET"
        else:
            status = "IDLE"
        prev_cut_gray = cut_gray

        res = model.predict(
            frame, classes=classes_filter, conf=args.conf,
            imgsz=args.imgsz, device=args.device, half=use_cuda, verbose=False
        )[0]

        ball_cands = []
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
                bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
                aspect = bw / bh
                if aspect < 0.45 or aspect > 2.2:
                    continue
                c = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                if not (cx1 <= c[0] <= cx2 and cy1 <= c[1] <= cy2):
                    continue
                gk = (c[0] // 24, c[1] // 24)
                if static_bank.get(gk, 0) >= int(fps * 2.0):
                    continue
                ball_cands.append((c, float(conf), box, gk))

        if best_hoop is not None and not hoop_locked:
            hbox, hconf = best_hoop
            if hconf >= 0.45:
                alpha = 0.25 if hoop_samples < 5 else 0.08
                rim_box = [(1 - alpha) * rim_box[i] + alpha * hbox[i] for i in range(4)]
                hoop_samples += 1
                if args.lock_hoop and hoop_samples >= 12:
                    hoop_locked = True

        rx1, ry1, rx2, ry2 = map(int, rim_box)
        rim_cx = 0.5 * (rx1 + rx2)
        rim_half_w = max(28.0, 0.48 * (rx2 - rx1))
        rim_top_y = ry1 + 0.15 * (ry2 - ry1)

        best_ball = None
        if ball_cands:
            if last_det is None:
                best_ball = max(ball_cands, key=lambda item: item[1])
            else:
                gate = args.max_jump * (1.0 + 0.65 * lost)
                valid = [b for b in ball_cands if math.dist(b[0], last_det) <= gate]
                if valid:
                    best_ball = max(valid, key=lambda item: item[1] - 0.002 * math.dist(item[0], last_det))

        current_pt = None
        is_pred_frame = False
        if best_ball is not None:
            c, conf, box, gk = best_ball
            if prev_pt is not None and math.dist(c, prev_pt) < 4.0:
                static_bank[gk] = static_bank.get(gk, 0) + 1
            else:
                static_bank[gk] = max(0, static_bank.get(gk, 0) - 2)

            if last_det is not None:
                dt = max((lost + 1) / fps, 1e-6)
                vx = (c[0] - last_det[0]) / dt
                vy = (c[1] - last_det[1]) / dt
                vel = (0.65 * vel[0] + 0.35 * vx, 0.65 * vel[1] + 0.35 * vy)
                arc_info["peak_speed"] = max(arc_info["peak_speed"], math.hypot(vx, vy))
            last_det = c
            current_pt = c
            lost = 0
            status = "DETECTED"
            trail.append((frame_no, c[0], c[1], False))
            arc_pts.append(c)
            if len(arc_pts) > 28:
                arc_pts.pop(0)
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 120), 2)
            cv2.putText(frame, f"ball {conf:.2f}", (x1, max(20, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 2)
            rows.append([frame_no, round(frame_no / fps, 3), c[0], c[1], round(conf, 4), 0])
        else:
            lost += 1
            if last_det is not None and lost <= args.max_pred_gap:
                t_gap = lost / fps
                px = int(round(last_det[0] + vel[0] * (1.0 / fps)))
                py = int(round(last_det[1] + vel[1] * (1.0 / fps) + 0.5 * 420.0 * (t_gap ** 2)))
                last_det = (px, py)
                current_pt = (px, py)
                is_pred_frame = True
                status = "PREDICTED"
                trail.append((frame_no, px, py, True))
                rows.append([frame_no, round(frame_no / fps, 3), px, py, 0.0, 1])
            elif lost > args.max_lost:
                if armed_above and armed_frames >= 2:
                    mx = prev_pt[0] if prev_pt else rim_cx
                    my = prev_pt[1] if prev_pt else rim_top_y
                    resolve_armed_miss(mx, my, "lost_after_arm")
                trail.clear()
                last_det = None
                prev_pt = None
                vel = (0.0, 0.0)
                arc_pts.clear()

        if cooldown > 0:
            cooldown -= 1

        if current_pt is not None:
            bx, by = current_pt
            in_x_gate = abs(bx - rim_cx) <= rim_half_w
            if in_x_gate and by < rim_top_y - 8:
                if not armed_above:
                    armed_above = True
                    armed_start_frame = frame_no
                armed_last_seen_frame = frame_no
                armed_frames += 1
            elif armed_above and prev_pt is not None:
                px_prev, py_prev = prev_pt
                crossed_down = (py_prev < rim_top_y + 12) and (by >= rim_top_y) and ((by - py_prev) > 1)
                if crossed_down and in_x_gate and cooldown == 0:
                    score += 2
                    makes += 1
                    attempts += 1
                    cooldown = int(fps * 1.5)
                    flash_timer = int(fps * 1.0)
                    armed_above = False
                    armed_frames = 0
                    armed_start_frame = -1
                    armed_last_seen_frame = -1
                    shot_markers.append((min(max(bx / w, 0.0), 1.0), min(max(by / h, 0.0), 1.0), True))
                    if len(arc_pts) >= 2:
                        p0, p1 = arc_pts[0], arc_pts[-1]
                        dx_a, dy_a = p1[0] - p0[0], p0[1] - p1[1]
                        arc_info["angle"] = math.degrees(math.atan2(abs(dy_a), max(abs(dx_a), 1)))
                    arc_pts.clear()
                elif abs(bx - rim_cx) > rim_half_w * 2.6 and not is_pred_frame:
                    resolve_armed_miss(bx, by, "exit_zone")
            prev_pt = current_pt

        # Catch-timeout: bola ditangkap pemain / tertahan tanpa sempat cross ke bawah
        if armed_above and armed_start_frame >= 0:
            elapsed_armed = frame_no - armed_start_frame
            stale_near_rim = (armed_last_seen_frame >= 0) and ((frame_no - armed_last_seen_frame) >= max(4, int(0.45 * fps)))
            if elapsed_armed >= catch_timeout_frames or (stale_near_rim and elapsed_armed >= int(0.75 * fps)):
                mx = prev_pt[0] if prev_pt else rim_cx
                my = prev_pt[1] if prev_pt else rim_top_y
                resolve_armed_miss(mx, my, "catch_timeout")

        if flash_timer > 0:
            flash_timer -= 1

        pts = list(trail)
        if args.smooth_arc and len(pts) >= 5:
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
        cv2.line(frame, (int(rim_cx - rim_half_w), int(rim_top_y)),
                 (int(rim_cx + rim_half_w), int(rim_top_y)), (0, 255, 200), 2)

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

    if armed_above and armed_frames >= 2:
        mx = prev_pt[0] if prev_pt else rim_cx
        my = prev_pt[1] if prev_pt else rim_top_y
        resolve_armed_miss(mx, my, "end_of_video")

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
            "catch_timeout_misses": catch_timeout_misses,
            "catch_timeout_s": args.catch_timeout,
            "scene_cuts_reset": scene_cuts,
            "peak_speed_px_s": round(arc_info["peak_speed"], 1),
            "smooth_arc": args.smooth_arc,
            "hoop_locked": hoop_locked,
        }, f, indent=2)

    print(f"Done -> {args.output} | PTS: {score} ({makes}/{attempts}) | TimeoutMiss: {catch_timeout_misses}")


if __name__ == "__main__":
    main()
