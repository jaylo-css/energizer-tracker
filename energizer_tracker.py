#!/usr/bin/env python3
"""
Energizer Participation Tracker
-------------------------------
Watches a room through a webcam (or a video file), finds every person with
YOLO pose estimation, follows each person over time and scores how actively
they are doing the energizer (running in place, jumping, squatting).
When you stop (press Q / ESC, or the video / --duration ends) it shows a
leaderboard of the top participants with a snapshot of each one.

Quick start
    pip install ultralytics opencv-python
    python energizer_tracker.py                    # default webcam
    python energizer_tracker.py --source 1         # second camera
    python energizer_tracker.py --source room.mp4  # a recorded video

Keys while running
    Q or ESC   finish and show the leaderboard
    SPACE      pause / resume scoring (the video keeps playing)
    R          reset all scores (e.g. right when the energizer starts)
    H          hide / show the live top list
"""

import argparse
import csv
import math
import os
import sys
import tempfile
import time
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

# COCO keypoint indices
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16
UPPER = [NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR]
HEAD_SHOULDERS = [NOSE, L_EYE, R_EYE, L_SH, R_SH]

# ----- scoring knobs (units: body heights, seconds) -------------------------
KP_CONF = 0.35           # keypoint confidence needed to use a keypoint
ACTIVE_THRESH = 0.20     # movement (body heights / s) that counts as "active"
MOVE_CAP = 1.5           # cap per-person movement so glitches can't explode a score
MOVE_POINTS = 10.0       # points per second at movement level 1.0
NOISE_FLOOR = 0.08       # movement below this is just keypoint jitter, worth 0 points
BIG_MOVE = 0.12          # head/shoulders must go down AND back up by this much = 1 jump or squat
BIG_MOVE_POINTS = 3.0

GOLD, SILVER, BRONZE = (0, 200, 255), (200, 200, 200), (60, 120, 205)


class Person:
    """Everything we remember about one person in the room."""

    def __init__(self, pid, box, t):
        self.pid = pid
        self.box = box
        self.first_seen = t
        self.last_seen = t
        self.prev_kp = None
        self.prev_t = None
        self.heights = deque(maxlen=150)        # recent box heights -> body scale
        self.going_down = True                  # state for counting jumps / squats
        self.extreme_y = None
        self.activity = 0.0                     # smoothed movement level
        self.score = 0.0
        self.active_time = 0.0
        self.tracked_time = 0.0
        self.big_moves = 0
        self.snapshot = None
        self.snap_quality = -1.0

    @property
    def scale(self):
        return float(np.median(self.heights)) if self.heights else 1.0

    def update(self, box, kp, kc, t, frame, scoring, det_conf):
        self.box = box
        h = box[3] - box[1]
        self.heights.append(h)
        scale = max(self.scale, 1.0)
        dt = 0.0 if self.prev_t is None else min(t - self.prev_t, 0.5)
        good = kc > KP_CONF

        # 1) overall movement: how far the visible keypoints moved, in body heights / s
        move = 0.0
        if self.prev_kp is not None and dt > 0:
            pk, pc = self.prev_kp
            both = good & (pc > KP_CONF)
            if both.sum() >= 3:
                d = np.linalg.norm(kp[both] - pk[both], axis=1) / scale
                # median-ish: drop the single biggest jump (often a keypoint flip)
                d = np.sort(d)[:-1] if len(d) > 4 else d
                move = min(float(d.mean()) / dt, MOVE_CAP)
        self.activity = 0.7 * self.activity + 0.3 * move

        # 2) jumps / squats: the head + shoulders make a big down-and-up cycle.
        #    (Image y grows downwards.) Each full cycle counts once, whether it
        #    was a jump (up then down) or a squat (down then up).
        idx = [i for i in HEAD_SHOULDERS if good[i]]
        if idx:
            y = float(kp[idx, 1].mean())
            if self.extreme_y is None:
                self.extreme_y = y
            if self.going_down:
                self.extreme_y = min(self.extreme_y, y)          # highest point so far
                if (y - self.extreme_y) / scale > BIG_MOVE:
                    self.going_down, self.extreme_y = False, y
            else:
                self.extreme_y = max(self.extreme_y, y)          # lowest point so far
                if (self.extreme_y - y) / scale > BIG_MOVE:
                    self.going_down, self.extreme_y = True, y
                    if scoring:
                        self.big_moves += 1
                        self.score += BIG_MOVE_POINTS

        if scoring and dt > 0:
            self.tracked_time += dt
            self.score += max(0.0, min(self.activity, MOVE_CAP) - NOISE_FLOOR) * MOVE_POINTS * dt
            if self.activity > ACTIVE_THRESH:
                self.active_time += dt

        # 3) keep a clear snapshot (confident detection, face visible, not cut off)
        q = det_conf + 0.5 * float(good[[NOSE, L_EYE, R_EYE]].mean()) + 0.001 * h
        if q > self.snap_quality or self.snapshot is None:
            self.snap_quality = q
            self.snapshot = crop(frame, box, pad=0.15)

        self.prev_kp = (kp.copy(), kc.copy())
        self.prev_t = t
        self.last_seen = t

    def reset(self):
        self.score = 0.0
        self.active_time = 0.0
        self.tracked_time = 0.0
        self.big_moves = 0

    @property
    def active_pct(self):
        return 100.0 * self.active_time / self.tracked_time if self.tracked_time > 0 else 0.0


def crop(frame, box, pad=0.1):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    H, W = frame.shape[:2]
    x1 = int(max(0, x1 - pad * w)); x2 = int(min(W, x2 + pad * w))
    y1 = int(max(0, y1 - pad * h)); y2 = int(min(H, y2 + pad * h))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2].copy()


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


class Room:
    """Maps tracker IDs to people. In a classroom people stay near their spot,
    so when the tracker loses someone and gives them a new ID, we hand the old
    person back if the new box appears where they were."""

    def __init__(self, reid_seconds=15.0):
        self.people = {}
        self.track_to_person = {}
        self.next_id = 1
        self.reid_seconds = reid_seconds

    def person_for(self, track_id, box, t, taken):
        pid = self.track_to_person.get(track_id)
        if pid is not None and pid not in taken:
            return self.people[pid]
        cx, cy = center(box)
        bw = box[2] - box[0]
        best, best_d = None, 1e9
        for p in self.people.values():
            if p.pid in taken or t - p.last_seen > self.reid_seconds or p.last_seen >= t:
                continue
            px, py = center(p.box)
            pw = p.box[2] - p.box[0]
            d = math.hypot(cx - px, cy - py)
            if d < 0.6 * max(bw, pw) and 0.5 < bw / max(pw, 1) < 2.0 and d < best_d:
                best, best_d = p, d
        if best is None:
            best = Person(self.next_id, box, t)
            self.people[best.pid] = best
            self.next_id += 1
        self.track_to_person[track_id] = best.pid
        return best

    def ranking(self, min_seconds=3.0):
        ps = [p for p in self.people.values() if p.tracked_time >= min_seconds]
        return sorted(ps, key=lambda p: p.score, reverse=True)


# ----------------------------------------------------------------- drawing --
def put(img, text, org, scale=0.6, color=(255, 255, 255), thick=2, bg=None):
    font = cv2.FONT_HERSHEY_SIMPLEX
    if bg is not None:
        (w, h), b = cv2.getTextSize(text, font, scale, thick)
        x, y = org
        cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + b + 1), bg, -1)
    cv2.putText(img, text, org, font, scale, color, thick, cv2.LINE_AA)


def draw_live(frame, room, visible, elapsed, scoring, top_n, show_panel=True):
    out = frame.copy()
    ranked = room.ranking(min_seconds=0)
    rank_of = {p.pid: i for i, p in enumerate(ranked)}
    for p in visible:
        x1, y1, x2, y2 = map(int, p.box)
        r = rank_of.get(p.pid, 99)
        if r < 3 and p.score > 0:
            col = (GOLD, SILVER, BRONZE)[r]
        elif p.activity > ACTIVE_THRESH:
            col = (80, 220, 80)
        else:
            col = (130, 130, 130)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        put(out, f"#{p.pid} {int(p.score)}", (x1 + 2, max(14, y1 - 6)), 0.5, (0, 0, 0), 1, bg=col)
        # activity bar on the left side of the box
        bh = int((y2 - y1) * min(p.activity / MOVE_CAP, 1.0))
        cv2.rectangle(out, (x1 - 6, y2 - bh), (x1 - 2, y2), col, -1)

    H, W = out.shape[:2]
    status = "SCORING" if scoring else "PAUSED (space)"
    put(out, f"{status}  {int(elapsed // 60):02d}:{int(elapsed % 60):02d}   people: {len(visible)}",
        (10, H - 12), 0.6, (255, 255, 255), 2, bg=(20, 20, 20))
    if not show_panel:
        return out
    # live top list
    lines = [p for p in ranked[:top_n] if p.score > 0]
    panel_h = 34 + 24 * max(len(lines), 1)
    ov = out.copy()
    cv2.rectangle(ov, (W - 210, 8), (W - 8, 8 + panel_h), (20, 20, 20), -1)
    out = cv2.addWeighted(ov, 0.65, out, 0.35, 0)
    put(out, "LIVE TOP", (W - 200, 32), 0.6, (255, 255, 255), 2)
    for i, p in enumerate(lines):
        col = (GOLD, SILVER, BRONZE)[i] if i < 3 else (230, 230, 230)
        put(out, f"{i + 1}. #{p.pid}  {int(p.score)} pts", (W - 200, 58 + 24 * i), 0.55, col, 1)
    return out


def fit(img, w, h):
    """Resize img to fit inside w x h, centred on a dark canvas."""
    canvas = np.full((h, w, 3), 35, np.uint8)
    if img is None or img.size == 0:
        return canvas
    s = min(w / img.shape[1], h / img.shape[0])
    nw, nh = max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    x, y = (w - nw) // 2, (h - nh) // 2
    canvas[y:y + nh, x:x + nw] = r
    return canvas


def leaderboard_image(ranked, top_n, size=(1280, 720)):
    W, H = size
    img = np.zeros((H, W, 3), np.uint8)
    for y in range(H):  # simple vertical gradient
        img[y, :] = (40 + 30 * y // H, 20 + 10 * y // H, 25)
    (tw, _), _ = cv2.getTextSize("TOP PARTICIPANTS", cv2.FONT_HERSHEY_SIMPLEX, 1.6, 4)
    put(img, "TOP PARTICIPANTS", ((W - tw) // 2, 80), 1.6, (255, 255, 255), 4)
    top = ranked[:top_n]
    if not top:
        put(img, "Nobody was tracked long enough to rank.", (W // 2 - 300, H // 2), 0.9)
        return img
    n = len(top)
    gap = 20
    card_w = min(300, (W - gap * (n + 1)) // n)
    card_h = int(card_w * 1.25) + 110
    x0 = (W - (n * card_w + (n - 1) * gap)) // 2
    y0 = max(110, (H - card_h) // 2 + 40)
    for i, p in enumerate(top):
        x = x0 + i * (card_w + gap)
        col = (GOLD, SILVER, BRONZE)[i] if i < 3 else (180, 180, 180)
        cv2.rectangle(img, (x, y0), (x + card_w, y0 + card_h), (30, 30, 30), -1)
        cv2.rectangle(img, (x, y0), (x + card_w, y0 + card_h), col, 4)
        ph = int(card_w * 1.25)
        img[y0 + 4:y0 + 4 + ph - 8, x + 4:x + card_w - 4] = fit(p.snapshot, card_w - 8, ph - 8)
        cv2.circle(img, (x + 32, y0 + 32), 26, col, -1)
        put(img, str(i + 1), (x + 22 if i < 9 else x + 14, y0 + 44), 1.1, (0, 0, 0), 3)
        ty = y0 + ph + 30
        put(img, f"Person #{p.pid}", (x + 12, ty), 0.75, col, 2)
        put(img, f"{int(p.score)} pts   active {p.active_pct:.0f}%", (x + 12, ty + 30), 0.55, (240, 240, 240), 1)
        put(img, f"jumps/squats {p.big_moves}", (x + 12, ty + 56), 0.55, (240, 240, 240), 1)
    return img


def room_image(frame, room, ranked, top_n):
    out = frame.copy()
    top_ids = {p.pid: i for i, p in enumerate(ranked[:top_n])}
    for p in room.people.values():
        if p.pid not in top_ids:
            continue
        i = top_ids[p.pid]
        col = (GOLD, SILVER, BRONZE)[i] if i < 3 else (230, 230, 230)
        x1, y1, x2, y2 = map(int, p.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 4)
        put(out, f"{i + 1}", (x1 + 4, y1 + 30), 1.0, (0, 0, 0), 3, bg=col)
    put(out, "Where the winners are (last seen position)", (10, 28), 0.7, (255, 255, 255), 2, bg=(20, 20, 20))
    return out


# -------------------------------------------------------------------- main --
FROZEN = getattr(sys, "frozen", False)          # True when running as the packaged .exe
APP_DIR = os.path.dirname(sys.executable if FROZEN else os.path.abspath(__file__))


def pause_before_exit(msg):
    """Keep the console window open so the user can read an error (no-op without a keyboard)."""
    try:
        input(msg)
    except (EOFError, OSError):
        pass


def ask_source():
    """When started by double-click (no arguments), ask which camera / video to use."""
    print("=" * 60)
    print("  ENERGIZER PARTICIPATION TRACKER")
    print("=" * 60)
    print("Which camera should I use?")
    print("  Press ENTER for the default camera (0),")
    print("  type 1 or 2 for another camera (e.g. a USB webcam),")
    print("  or drag a video file into this window and press ENTER.")
    ans = input("> ").strip().strip('"').strip("'")
    top = input("How many winners to announce? (ENTER = 5) > ").strip()
    print("\nStarting... the camera window opens in a few seconds.")
    print("Keys: R = reset scores when the game starts, Q = finish and show winners,")
    print("      SPACE = pause, H = hide live list, W (on leaderboard) = show winners in the room.\n")
    extra = ["--source", ans or "0"]
    if top.isdigit():
        extra += ["--top", top]
    return extra


def make_tracker_cfg(buffer_frames):
    path = os.path.join(tempfile.gettempdir(), "energizer_bytetrack.yaml")
    with open(path, "w") as f:
        f.write(
            "tracker_type: bytetrack\n"
            "track_high_thresh: 0.25\ntrack_low_thresh: 0.1\nnew_track_thresh: 0.3\n"
            f"track_buffer: {buffer_frames}\nmatch_thresh: 0.8\nfuse_score: True\n"
        )
    return path


def main():
    ap = argparse.ArgumentParser(description="Score who is really doing the energizer.")
    ap.add_argument("--source", default="0", help="webcam index (0, 1, ...) or a video file path")
    ap.add_argument("--model", default="yolo11n-pose.pt",
                    help="pose model; yolo11s-pose.pt is more accurate but slower")
    ap.add_argument("--imgsz", type=int, default=640,
                    help="detector input size; use 960 or 1280 for a big room with small, far-away people")
    ap.add_argument("--conf", type=float, default=0.3, help="person detection confidence")
    ap.add_argument("--top", type=int, default=5, help="how many winners to announce")
    ap.add_argument("--duration", type=float, default=0, help="stop automatically after N seconds (0 = no limit)")
    ap.add_argument("--start-delay", type=float, default=0, help="wait N seconds before scoring starts")
    ap.add_argument("--save", default="", help="save the annotated video to this .mp4 file")
    ap.add_argument("--out", default="results", help="folder for leaderboard.png, winners_in_room.png, results.csv")
    ap.add_argument("--no-show", action="store_true", help="don't open a window (for testing on a file)")
    ap.add_argument("--device", default=None, help="e.g. cpu, 0 (NVIDIA GPU), mps (Apple Silicon)")
    argv = sys.argv[1:]
    if FROZEN and not argv:
        argv = ask_source()
    args = ap.parse_args(argv)
    if not os.path.isabs(args.out):
        args.out = os.path.join(APP_DIR, args.out)
    local_model = os.path.join(APP_DIR, args.model)
    if os.path.exists(local_model):
        args.model = local_model

    src = int(args.source) if args.source.isdigit() else args.source
    is_file = not isinstance(src, int)
    if not is_file and os.name == "nt":
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)   # opens webcams faster on Windows
        if not cap.isOpened():
            cap = cv2.VideoCapture(src)
    else:
        cap = cv2.VideoCapture(src)
    if not is_file:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source {args.source!r}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1 or fps > 240:
        fps = 30.0

    model = YOLO(args.model)
    tracker_cfg = make_tracker_cfg(int(fps * 4))
    room = Room()
    os.makedirs(args.out, exist_ok=True)

    writer = None
    win = "Energizer tracker  (Q = finish, SPACE = pause, R = reset, H = hide list)"
    frame_i, t0 = 0, time.time()
    paused = False
    show_panel = True
    last_frame = None
    proc_times = deque(maxlen=30)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_i / fps if is_file else time.time() - t0
        frame_i += 1
        if args.duration and t > args.duration:
            break
        scoring = (not paused) and t >= args.start_delay

        tic = time.time()
        res = model.track(frame, persist=True, tracker=tracker_cfg, imgsz=args.imgsz,
                          conf=args.conf, classes=[0], verbose=False, device=args.device)[0]
        proc_times.append(time.time() - tic)

        visible, taken = [], set()
        if res.boxes is not None and res.boxes.id is not None and res.keypoints is not None:
            boxes = res.boxes.xyxy.cpu().numpy()
            ids = res.boxes.id.int().cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            kxy = res.keypoints.xy.cpu().numpy()
            kc = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones(kxy.shape[:2])
            for b, tid, c, kp, kcf in zip(boxes, ids, confs, kxy, kc):
                p = room.person_for(int(tid), b, t, taken)
                taken.add(p.pid)
                p.update(b, kp, kcf, t, frame, scoring, float(c))
                visible.append(p)

        view = draw_live(frame, room, visible, max(0.0, t - args.start_delay), scoring, args.top,
                         show_panel)
        if proc_times:
            put(view, f"{1.0 / (sum(proc_times) / len(proc_times)):.1f} fps", (10, 24), 0.55, (200, 255, 200), 1,
                bg=(20, 20, 20))
        last_frame = frame

        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (view.shape[1], view.shape[0]))
            writer.write(view)

        if not args.no_show:
            cv2.imshow(win, view)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord(" "):
                paused = not paused
            if k == ord("h"):
                show_panel = not show_panel
            if k == ord("r"):
                for p in room.people.values():
                    p.reset()

    cap.release()

    # ---------------------------------------------------------- the reveal --
    ranked = room.ranking(min_seconds=3.0)
    board = leaderboard_image(ranked, args.top)
    cv2.imwrite(os.path.join(args.out, "leaderboard.png"), board)
    if last_frame is not None:
        cv2.imwrite(os.path.join(args.out, "winners_in_room.png"), room_image(last_frame, room, ranked, args.top))
    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "person", "score", "active_percent", "jumps_and_squats", "seconds_tracked"])
        for i, p in enumerate(ranked):
            w.writerow([i + 1, p.pid, round(p.score, 1), round(p.active_pct, 1), p.big_moves,
                        round(p.tracked_time, 1)])

    print("\n=== TOP PARTICIPANTS ===")
    for i, p in enumerate(ranked[:args.top]):
        print(f"{i + 1}. Person #{p.pid:<3} {int(p.score):>5} pts  active {p.active_pct:4.0f}%  "
              f"jumps/squats {p.big_moves}")
    print(f"\nSaved leaderboard, room view and results.csv to: {os.path.abspath(args.out)}")

    if writer is not None:
        # append the leaderboard + room view to the end of the saved video
        h, w = last_frame.shape[:2] if last_frame is not None else board.shape[:2]
        b = cv2.resize(board, (w, h))
        for _ in range(int(fps * 5)):
            writer.write(b)
        if last_frame is not None:
            r = room_image(last_frame, room, ranked, args.top)
            for _ in range(int(fps * 3)):
                writer.write(r)
        writer.release()

    if not args.no_show:
        cv2.imshow(win, board)
        print("Leaderboard is on screen. Press any key to close (W toggles the room view).")
        showing_board = True
        while True:
            k = cv2.waitKey(0) & 0xFF
            if k == ord("w") and last_frame is not None:
                showing_board = not showing_board
                cv2.imshow(win, board if showing_board else room_image(last_frame, room, ranked, args.top))
                continue
            break
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if FROZEN and e.code not in (0, None):
            print(e)
            pause_before_exit("\nPress ENTER to close.")
        raise
    except Exception:
        import traceback
        traceback.print_exc()
        if FROZEN:
            pause_before_exit("\nSomething went wrong (details above). Press ENTER to close.")
        raise
    else:
        if FROZEN and len(sys.argv) == 1:
            try:
                os.startfile(os.path.join(APP_DIR, "results"))  # open the results folder
            except Exception:
                pass

