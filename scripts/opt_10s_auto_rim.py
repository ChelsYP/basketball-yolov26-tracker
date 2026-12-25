import csv
import json
import math
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

SRC = "/kaggle/working/basket_10s.mp4"
WEIGHTS = "/kaggle/input/models/chelsayogapermadany/d/pytorch/default/1/best.pt"
OUT_RAW = "/kaggle/working/opt_10s_raw.mp4"
OUT_H264 = "/kaggle/working/opt_10s_h264.mp4"
OUT_CSV = "/kaggle/working/opt_10s_trajectory.csv"
OUT_SUMMARY = "/kaggle/working/opt_10s_summary.json"

BALL_ID, HOOP_ID = 0, 1
CONF, IMGSZ = 0.25, 960
MAX_GAP, MAX_LOST, MAX_JUMP = 6, 18, 150.0
CATCH_TIMEOUT_S = 1.4
CUT_THRESHOLD = 42.0

# Visual fokus: ROI ring aktif, kotak bola mati, trail EMA bersegmen pendek
DRAW_BALL_BOX = False
DRAW_RIM_ROI = True
TRAIL_MAXLEN = 26
TRAIL_EMA_ALPHA = 0.45

# Set None untuk auto-lock + reset per scene cut; isi [x1, y1, x2, y2] (0..1) kalau mau paksa anchor awal
MANUAL_RIM_NORM = None


def is_scene_cut(prev_gray, curr_gray, threshold):
    if prev_gray is None:
        return False
    return float(np.mean(cv2.absdiff(prev_gray, curr_gray))) > threshold


def hoop_score(box, hconf, w, h, rim_box=None):
    x1, y1, x2, y2 = box
    area = max(0.0, (x2 - x1) * (y2 - y1)) / max(1.0, w * h)
    cx = 0.5 * (x1 + x2) / max(1.0, w)
    center_bonus = 0.15 if 0.30 <= cx <= 0.72 else -0.25
    dist_penalty = 0.0
    if rim_box is not None:
        rcx_p = 0.5 * (rim_box[0] + rim_box[2])
        rcy_p = 0.5 * (rim_box[1] + rim_box[3])
        dist_penalty = 0.0015 * math.hypot(0.5 * (x1 + x2) - rcx_p, 0.5 * (y1 + y2) - rcy_p)
    return hconf + 2.5 * area + center_bonus - dist_penalty


def is_valid_hoop_box(box, w, h, strict=True):
    x1, y1, x2, y2 = box
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    area_ratio = (bw * bh) / max(1.0, w * h)
    if strict:
        return (0.20 * w <= cx <= 0.80 * w) and (area_ratio >= 0.0025)
    return (0.06 * w <= cx <= 0.94 * w) and (area_ratio >= 0.0008)


def draw_clean_hud(frame, score, makes, attempts, flash):
    cv2.rectangle(frame, (16, 14), (370, 72), (16, 20, 28), -1)
    cv2.rectangle(frame, (16, 14), (370, 72), (80, 100, 125), 1)
    fg = (makes / attempts * 100.0) if attempts else 0.0
    cv2.putText(
        frame, f"PTS: {score}  SHOTS: {makes}/{attempts} ({fg:.0f}%)",
        (28, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 240, 120), 2
    )
    if flash > 0:
        w = frame.shape[1]
        cv2.rectangle(frame, (w // 2 - 135, 24), (w // 2 + 135, 96), (16, 28, 22), -1)
        cv2.putText(
            frame, "+2 PTS!", (w // 2 - 95, 76),
            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 240, 120), 4
        )


def draw_smooth_trail(frame, trail, max_gap, alpha_t):
    raw_trail = list(trail)
    if len(raw_trail) < 2:
        return
    smooth_pts = []
    for idx, (f_no, x, y, is_p) in enumerate(raw_trail):
        if idx > 0:
            pf, px, py, _ = raw_trail[idx - 1]
            if (f_no - pf) > (max_gap + 2) or math.hypot(x - px, y - py) > 95.0:
                smooth_pts = []
        if not smooth_pts:
            smooth_pts.append((float(x), float(y), is_p))
        else:
            sx, sy, _ = smooth_pts[-1]
            w_eff = alpha_t * (0.45 if is_p else 1.0)
            smooth_pts.append((sx + w_eff * (x - sx), sy + w_eff * (y - sy), is_p))

        if len(smooth_pts) >= 2:
            x0, y0, _ = smooth_pts[-2]
            x1, y1, p1 = smooth_pts[-1]
            color = (0, 195, 255) if p1 else (0, 150, 255)
            thickness = max(2, 1 + int(5 * (idx + 1) / len(raw_trail)))
            cv2.line(
                frame,
                (int(round(x0)), int(round(y0))),
                (int(round(x1)), int(round(y1))),
                color,
                thickness,
            )


def main():
    model = YOLO(WEIGHTS)
    cap = cv2.VideoCapture(SRC)
    if not cap.isOpened():
        raise SystemExit(f"Gagal buka video: {SRC}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(OUT_RAW, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    cx1, cy1, cx2, cy2 = 0.04 * w, 0.12 * h, 0.96 * w, 0.95 * h
    manual_rim = (
        [MANUAL_RIM_NORM[0] * w, MANUAL_RIM_NORM[1] * h, MANUAL_RIM_NORM[2] * w, MANUAL_RIM_NORM[3] * h]
        if MANUAL_RIM_NORM is not None else None
    )
    rim_box = list(manual_rim) if manual_rim is not None else None
    hoop_locked = False
    hoop_samples = 0

    trail = deque(maxlen=TRAIL_MAXLEN)
    static_bank = {}
    prev_cut_gray = None
    last_pt = prev_pt = None
    vel = (0.0, 0.0)
    lost = 0

    armed_above = False
    armed_frames = 0
    armed_start_f = armed_last_f = -1
    catch_timeout_frames = max(1, int(round(CATCH_TIMEOUT_S * fps)))

    cooldown = flash = score = makes = attempts = 0
    timeout_misses = exit_misses = lost_misses = armed_events = near_rim = scene_cuts = 0
    raw_ball = accepted_ball = 0
    frame_no = 0
    events = []
    rows = []

    def close_miss(reason):
        nonlocal attempts, armed_above, armed_frames, armed_start_f, armed_last_f
        nonlocal timeout_misses, exit_misses, lost_misses
        attempts += 1
        if reason == "catch_timeout":
            timeout_misses += 1
        elif reason == "exit_zone":
            exit_misses += 1
        elif reason == "lost_after_arm":
            lost_misses += 1
        events.append({"frame": frame_no, "t": round(frame_no / fps, 2), "type": f"miss:{reason}"})
        armed_above = False
        armed_frames = armed_start_f = armed_last_f = -1

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        cut_gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
        if is_scene_cut(prev_cut_gray, cut_gray, CUT_THRESHOLD):
            if armed_above and armed_frames >= 2:
                close_miss("scene_cut")
            scene_cuts += 1
            trail.clear()
            last_pt = prev_pt = None
            vel = (0.0, 0.0)
            lost = 0
            rim_box = list(manual_rim) if manual_rim is not None else None
            hoop_locked = False
            hoop_samples = 0
        prev_cut_gray = cut_gray

        res = model.predict(
            frame, classes=[BALL_ID, HOOP_ID], conf=CONF,
            imgsz=IMGSZ, device=0, half=True, verbose=False
        )[0]

        ball_cands, hoop_cands = [], []
        if res.boxes is not None and len(res.boxes) > 0:
            for box, conf, cls_id in zip(
                res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.int().tolist()
            ):
                if cls_id == HOOP_ID:
                    hoop_cands.append((box, float(conf)))
                elif cls_id == BALL_ID:
                    raw_ball += 1
                    x1, y1, x2, y2 = box
                    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
                    ar = bw / bh
                    c = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                    if not (cx1 <= c[0] <= cx2 and cy1 <= c[1] <= cy2) or not (0.40 <= ar <= 2.4):
                        continue
                    gk = (c[0] // 24, c[1] // 24)
                    if static_bank.get(gk, 0) >= int(fps * 2.0):
                        continue
                    ball_cands.append((c, float(conf), box, gk))

        if hoop_cands and not hoop_locked:
            strict_hoops = [h_item for h_item in hoop_cands if is_valid_hoop_box(h_item[0], w, h, strict=True)]
            pool = strict_hoops if strict_hoops else [
                h_item for h_item in hoop_cands if is_valid_hoop_box(h_item[0], w, h, strict=False)
            ]
            if pool:
                hbox, hconf = max(
                    pool,
                    key=lambda it: hoop_score(it[0], it[1], w, h, rim_box=rim_box)
                )
                if hconf >= 0.40:
                    alpha = 0.25 if hoop_samples < 5 else 0.08
                    rim_box = hbox if rim_box is None else [
                        (1 - alpha) * rim_box[i] + alpha * hbox[i] for i in range(4)
                    ]
                    hoop_samples += 1
                    if hoop_samples >= 10:
                        hoop_locked = True

        best_ball = None
        if ball_cands:
            if last_pt is None:
                best_ball = max(ball_cands, key=lambda it: it[1])
            else:
                gate = MAX_JUMP * (1.0 + 0.65 * lost)
                valid = [b for b in ball_cands if math.dist(b[0], last_pt) <= gate]
                if valid:
                    best_ball = max(valid, key=lambda it: it[1] - 0.002 * math.dist(it[0], last_pt))

        cur_pt = None
        is_pred = False
        if best_ball is not None:
            c, conf, box, gk = best_ball
            if prev_pt is not None and math.dist(c, prev_pt) < 4.0:
                static_bank[gk] = static_bank.get(gk, 0) + 1
            else:
                static_bank[gk] = max(0, static_bank.get(gk, 0) - 2)
            if last_pt is not None:
                dt = max((lost + 1) / fps, 1e-6)
                vel = (
                    0.65 * vel[0] + 0.35 * (c[0] - last_pt[0]) / dt,
                    0.65 * vel[1] + 0.35 * (c[1] - last_pt[1]) / dt,
                )
            last_pt = cur_pt = c
            lost = 0
            accepted_ball += 1
            trail.append((frame_no, c[0], c[1], False))
            rows.append([frame_no, round(frame_no / fps, 3), c[0], c[1], round(conf, 4), 0])
            if DRAW_BALL_BOX:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 120), 2)
        else:
            lost += 1
            if last_pt is not None and lost <= MAX_GAP:
                t_gap = lost / fps
                px = int(round(last_pt[0] + vel[0] / fps))
                py = int(round(last_pt[1] + vel[1] / fps + 0.5 * 420.0 * (t_gap ** 2)))
                last_pt = cur_pt = (px, py)
                is_pred = True
                trail.append((frame_no, px, py, True))
                rows.append([frame_no, round(frame_no / fps, 3), px, py, 0.0, 1])
            elif lost > MAX_LOST:
                if armed_above and armed_frames >= 2:
                    close_miss("lost_after_arm")
                trail.clear()
                last_pt = prev_pt = None
                vel = (0.0, 0.0)

        if cooldown > 0:
            cooldown -= 1
        if flash > 0:
            flash -= 1

        if rim_box is not None:
            rx1, ry1, rx2, ry2 = map(int, rim_box)
            rcx = 0.5 * (rx1 + rx2)
            rhw = max(55.0, 1.15 * (rx2 - rx1))
            rtop = ry1 + 0.22 * (ry2 - ry1)

            if cur_pt is not None:
                bx, by = cur_pt
                if abs(bx - rcx) < rhw * 2.5 and (ry1 - 200) < by < (ry2 + 200):
                    near_rim += 1

                in_x = abs(bx - rcx) <= rhw
                if in_x and by < rtop - 4:
                    if not armed_above:
                        armed_above = True
                        armed_start_f = frame_no
                        armed_events += 1
                    armed_last_f = frame_no
                    armed_frames += 1
                elif armed_above and prev_pt is not None:
                    crossed_down = (prev_pt[1] < rtop + 28) and (by >= rtop + 4) and ((by - prev_pt[1]) > 0.5)
                    if crossed_down and in_x and cooldown == 0:
                        score += 2
                        makes += 1
                        attempts += 1
                        cooldown = int(fps * 1.2)
                        flash = int(fps * 1.0)
                        events.append({"frame": frame_no, "t": round(frame_no / fps, 2), "type": "make:+2"})
                        armed_above = False
                        armed_frames = armed_start_f = armed_last_f = -1
                    elif abs(bx - rcx) > rhw * 2.8 and not is_pred:
                        close_miss("exit_zone")
                prev_pt = cur_pt

            if DRAW_RIM_ROI:
                rim_color = (0, 240, 120) if flash > 0 else (255, 200, 0)
                gate_x1, gate_x2 = int(rcx - rhw), int(rcx + rhw)
                gate_y1 = int(max(0, rtop - 48))
                gate_y2 = int(min(h - 1, ry2 + 24))
                cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), rim_color, 2)
                cv2.rectangle(frame, (gate_x1, gate_y1), (gate_x2, gate_y2), (0, 255, 200), 1)
                cv2.line(frame, (gate_x1, int(rtop)), (gate_x2, int(rtop)), (0, 255, 200), 2)

        if armed_above and armed_start_f >= 0:
            elapsed_arm = frame_no - armed_start_f
            stale_arm = (armed_last_f >= 0) and ((frame_no - armed_last_f) >= max(4, int(0.45 * fps)))
            if elapsed_arm >= catch_timeout_frames or (stale_arm and elapsed_arm >= int(0.75 * fps)):
                close_miss("catch_timeout")

        draw_smooth_trail(frame, trail, MAX_GAP, TRAIL_EMA_ALPHA)
        draw_clean_hud(frame, score, makes, attempts, flash)
        writer.write(frame)
        frame_no += 1

    if armed_above and armed_frames >= 2:
        close_miss("end_of_video")

    cap.release()
    writer.release()

    summary = {
        "frames": frame_no,
        "scene_cuts_reset": scene_cuts,
        "raw_ball": raw_ball,
        "accepted_ball": accepted_ball,
        "near_rim": near_rim,
        "armed_events": armed_events,
        "score": score,
        "makes": makes,
        "attempts": attempts,
        "timeout_misses": timeout_misses,
        "exit_misses": exit_misses,
        "lost_misses": lost_misses,
        "rim_box": rim_box,
        "events": events,
    }
    with open(OUT_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)
    with open(OUT_CSV, "w", newline="") as f:
        wc = csv.writer(f)
        wc.writerow(["frame", "detik", "x", "y", "conf", "is_pred"])
        wc.writerows(rows)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
