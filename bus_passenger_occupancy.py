#!/usr/bin/env python3
"""
Bus passenger occupancy -- live visible-passenger count,
occupancy percentage against a configurable capacity, and a
sustained OVERCROWDING alert from one interior camera.

What it does:
    * Detection -- YOLOv8n person detection (OpenCV DNN, no
      torch/ultralytics at run time) every 3rd frame, with
      centroid tracking and persistent passenger IDs.
    * Live count -- passengers currently tracked (a track is
      held briefly, ~0.9 s, through a missed detection so the
      count does not flicker), plus peak and mean occupancy
      over the run.
    * Occupancy board -- count / capacity as a percentage
      with a bar. Capacity is configurable (--capacity,
      default 40, a typical city bus; use e.g. 12 for a
      minibus). The percentage is only as meaningful as the
      capacity you set for the vehicle in view.
    * OVERCROWDING alert -- when occupancy stays at or above
      --alert-pct (default 90% of capacity) continuously for
      --sustain seconds (default 3 s, time-based, not frame
      count), an OVERCROWDING event fires and the board shows
      a red alert until occupancy drops back below the
      threshold. One event per continuous episode.
    * Timestamped event log + summary, written next to the
      output video as <output>_events.log / <output>_summary.txt.

Honest limits:
    * VISIBLE passengers only. Riders occluded behind seat
      backs, standing passengers or each other can be missed,
      and a reflection in a window can occasionally be counted.
      This is an occupancy estimate for operations awareness,
      not a fare-audit or safety-certification count.
    * One camera sees one part of the vehicle. Passengers
      outside the frame are not counted, so calibrate capacity
      to the area the camera actually covers if it does not
      see the whole saloon.
    * Track totals are track segments, not distinct people: a
      passenger hidden for over ~1.5 s gets a new ID.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (a rendered bus interior whose
                seats fill up past the alert threshold is fed
                through the SAME tracker, occupancy and alert
                logic; the sim detector finds the figures from
                rendered pixels with colour masks -- it never
                reads the simulation's ground truth. Simulation
                is an internal logic check only, never a demo
                of real performance.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python bus_passenger_occupancy.py --source pick
    python bus_passenger_occupancy.py
    python bus_passenger_occupancy.py --source 0
    python bus_passenger_occupancy.py --source bus.mp4 --loop --out demo.mp4
    python bus_passenger_occupancy.py --source bus.mp4 --capacity 12
    python bus_passenger_occupancy.py --simulate --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.
    - yolov8n.onnx is included; if it is missing the script
      tries a one-time Ultralytics export.

Author: Abdul Hanan
"""

import argparse
import math
import os
import sys
import time
import urllib.request

import cv2
import numpy as np

WORK_W = 1280
WORK_H = 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
PANEL_W = WORK_W - VIDEO_W          # 320
CANVAS_H = VIDEO_H + STRIP_H        # 720

YOLO_URL = ("https://github.com/ultralytics/assets/releases/"
            "download/v8.3.0/yolov8n.pt")
CONF = 0.35
NMS_THRESH = 0.45
DETECT_EVERY = 3                    # YOLO every 3rd frame (10 fps)
DEDUP_DIST_PX = 50
MIN_BOX_H = 24

DEFAULT_CAPACITY = 40               # typical city bus
ALERT_PCT = 90.0                    # overcrowding threshold
SUSTAIN_S = 3.0                     # must stay above this long
COUNT_HOLD_S = 0.9                  # count held through misses
TRACK_EXPIRE_S = 1.5                # then the track is dropped
MATCH_GATE_FRAC = 0.9

PERSON_COLOUR = (60, 230, 120)      # green (BGR)
ALERT_COLOUR = (50, 50, 255)        # red (BGR)

# Simulation figure colour (BGR): one saturated hue so the
# colour-mask sim detector can find torsos from pixels alone.
SIM_TORSO = (255, 0, 255)           # magenta


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def pick_file():
    """Open a file-picker dialog so the user can choose a video."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            path = filedialog.askopenfilename(
                title="Choose a video file",
                filetypes=[("Video files",
                            "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"),
                           ("All files", "*.*")],
            )
        finally:
            root.destroy()
    except Exception:
        return None
    return path or None


def open_source(source):
    """Return a cv2.VideoCapture for a path, webcam index or picker."""
    if source == "pick":
        path = pick_file()
        if not path:
            print("No file chosen. Pass --source <video file> or a "
                  "webcam index (e.g. --source 0).")
            sys.exit(1)
        source = path
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open video source: {source!r}")
        sys.exit(1)
    return cap


# ---------------------------------------------------------------------------
# Detection sources -- real mode (YOLOv8 via OpenCV DNN) and
# simulation (colour masks). Both return a list of
# [x, y, w, h, conf] person boxes in working-frame coordinates.
# ---------------------------------------------------------------------------
def ensure_weights(path):
    """Return a usable yolov8n.onnx path, exporting it if needed."""
    if os.path.exists(path):
        return path
    print(f"Weights not found at {path}; trying Ultralytics export ...")
    try:
        from ultralytics import YOLO
        pt = os.path.join(os.path.dirname(path) or ".", "yolov8n.pt")
        if not os.path.exists(pt):
            print("Downloading yolov8n.pt ...")
            urllib.request.urlretrieve(YOLO_URL, pt)
        print("Exporting yolov8n.pt -> yolov8n.onnx (one-time) ...")
        YOLO(pt).export(format="onnx", imgsz=640)
        exported = os.path.join(os.path.dirname(path) or ".",
                                "yolov8n.onnx")
        if os.path.exists(exported) and exported != path:
            os.replace(exported, path)
        return path
    except Exception as exc:  # noqa: BLE001 - report and stop cleanly
        print(f"Could not obtain weights: {exc}")
        print("Download yolov8n.onnx and place it next to this script, or")
        print("install ultralytics (`pip install ultralytics`) and re-run.")
        sys.exit(1)


class YoloPersonDetector:
    """YOLOv8n person detection through OpenCV DNN."""

    def __init__(self, weights_path, conf=CONF):
        self.net = cv2.dnn.readNetFromONNX(ensure_weights(weights_path))
        self.conf = conf

    def detect(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        # YOLOv8 ONNX output is [1, 84, N]: 4 box coords + 80
        # class scores, NO objectness channel. Class 0 = person.
        out = self.net.forward()[0].T  # [8400, 84]
        h, w = frame.shape[:2]
        boxes = []
        for row in out:
            score = float(row[4])
            if int(row[4:].argmax()) != 0 or score < self.conf:
                continue
            cx, cy, bw, bh = row[:4]
            box = [float((cx - bw / 2) * w / 640),
                   float((cy - bh / 2) * h / 640),
                   float(bw * w / 640), float(bh * h / 640),
                   score]
            if box[3] < MIN_BOX_H or box[3] > 0.98 * h:
                continue
            boxes.append(box)
        idx = cv2.dnn.NMSBoxes([b[:4] for b in boxes],
                               [b[4] for b in boxes],
                               self.conf, NMS_THRESH)
        kept = [boxes[int(i)] for i in idx.flatten()] \
            if len(idx) else []
        # Centre-distance dedup: one passenger, one box.
        kept.sort(key=lambda b: -b[4])
        deduped = []
        for b in kept:
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            if any(math.hypot(cx - (d[0] + d[2] / 2),
                              cy - (d[1] + d[3] / 2))
                   < DEDUP_DIST_PX for d in deduped):
                continue
            deduped.append(b)
        return deduped


def sim_detect(frame):
    """Colour-blob source for the rendered bus interior.

    Magenta = passenger torso. Reads rendered pixels only --
    no ground truth.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    px = np.uint8([[SIM_TORSO]])
    hue = int(cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0, 0, 0])
    lo = np.array([max(0, hue - 9), 90, 60])
    hi = np.array([min(179, hue + 9), 255, 255])
    mask = cv2.inRange(hsv, lo, hi)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        if cv2.contourArea(c) < 800:
            continue
        x, y, w, h = cv2.boundingRect(c)
        boxes.append([float(x - 0.08 * w), float(y - 0.35 * h),
                      float(w * 1.16), float(h * 1.7), 1.0])
    return boxes


# ---------------------------------------------------------------------------
# Tracker + occupancy logic -- shared by real and simulation.
# ---------------------------------------------------------------------------
class OccupancyTracker:
    def __init__(self, capacity=DEFAULT_CAPACITY,
                 alert_pct=ALERT_PCT, sustain_s=SUSTAIN_S):
        self.capacity = max(1, int(capacity))
        self.alert_pct = float(alert_pct)
        self.sustain_s = float(sustain_s)
        self.tracks = {}            # id -> dict (live)
        self.all_tracks = []        # every track ever created
        self.now = 0.0
        self.next_id = 1
        self.events = []            # (t, text)
        self.detection_rounds = 0
        self.detections = 0
        self.count = 0
        self.peak = 0
        self._count_samples = []    # count at each round
        self.overcrowding_episodes = 0
        self.alert_active = False
        self._above_since = None
        self._last_logged_count = None

    def _log(self, t, text):
        self.events.append((t, text))

    @property
    def alert_threshold(self):
        """Passenger count at/above which overcrowding timing runs."""
        return math.ceil(self.capacity * self.alert_pct / 100.0)

    @property
    def occupancy_pct(self):
        return 100.0 * self.count / self.capacity

    def on_loop(self, t):
        """Video wrapped: identities cannot carry across the
        restart, so tracks reset. Cumulative counters continue."""
        self.tracks.clear()
        self._above_since = None
        if self.alert_active:
            self.alert_active = False
            self._log(t, "OVERCROWDING END -- video looped")
        self._last_logged_count = None
        self._log(t, "LOOP -- video wrapped, tracks reset")

    def update(self, dets, t):
        """One detection round."""
        self.detection_rounds += 1
        self.now = t
        self.detections += len(dets)

        # Match detections to tracks, nearest first.
        pairs = []
        for tr in self.tracks.values():
            for i, b in enumerate(dets):
                cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
                d = math.hypot(cx - tr["cx"], cy - tr["cy"])
                gate = MATCH_GATE_FRAC * max(tr["box"][2], tr["box"][3],
                                             b[2], b[3]) + 30
                if d < gate:
                    pairs.append((d, tr["id"], i))
        pairs.sort(key=lambda p: p[0])
        used_tracks, used = set(), set()
        for _d, tid, i in pairs:
            if tid in used_tracks or i in used:
                continue
            used_tracks.add(tid)
            used.add(i)
            tr = self.tracks[tid]
            b = dets[i]
            old = tr["box"]
            new_box = [0.5 * old[j] + 0.5 * b[j] for j in range(4)]
            tr["box"] = new_box
            tr["cx"] = new_box[0] + new_box[2] / 2
            tr["cy"] = new_box[1] + new_box[3] / 2
            tr["last_seen"] = t
        for i, b in enumerate(dets):
            if i in used:
                continue
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            tr = {"id": self.next_id, "box": b[:4],
                  "cx": cx, "cy": cy,
                  "born": t, "last_seen": t}
            self.tracks[self.next_id] = tr
            self.all_tracks.append(tr)
            self.next_id += 1
        for tid in [k for k, tr in self.tracks.items()
                    if t - tr["last_seen"] > TRACK_EXPIRE_S]:
            self.tracks.pop(tid)

        # Live count: tracks seen recently (held through brief
        # detection misses so the board does not flicker).
        self.count = sum(1 for tr in self.tracks.values()
                         if t - tr["last_seen"] <= COUNT_HOLD_S)
        self._count_samples.append(self.count)
        if self.count > self.peak:
            self.peak = self.count
            self._log(t, f"PEAK -- {self.peak} passengers "
                         f"({self.occupancy_pct:.0f}% of "
                         f"{self.capacity})")
        elif self.count != self._last_logged_count:
            self._log(t, f"COUNT {self.count} "
                         f"({self.occupancy_pct:.0f}% of capacity)")
        self._last_logged_count = self.count

        self._check_overcrowding(t)

    def _check_overcrowding(self, t):
        if self.count >= self.alert_threshold:
            if self._above_since is None:
                self._above_since = t
            elif (not self.alert_active
                  and t - self._above_since >= self.sustain_s):
                self.alert_active = True
                self.overcrowding_episodes += 1
                self._log(t, f"OVERCROWDING -- {self.count} "
                             f"passengers "
                             f"({self.occupancy_pct:.0f}% of "
                             f"{self.capacity}) for "
                             f">= {self.sustain_s:.0f} s")
        else:
            if self.alert_active:
                self._log(t, f"OVERCROWDING END -- back to "
                             f"{self.count} passengers "
                             f"({self.occupancy_pct:.0f}%)")
            self._above_since = None
            self.alert_active = False

    # -- reporting helpers -------------------------------------------
    @property
    def mean_count(self):
        if not self._count_samples:
            return 0.0
        return sum(self._count_samples) / len(self._count_samples)

    def status(self):
        if self.alert_active:
            return "!! OVERCROWDING !!"
        pct = self.occupancy_pct
        if self.count == 0:
            return "EMPTY"
        if pct < 40:
            return "LOW OCCUPANCY"
        if pct < 70:
            return "MODERATE OCCUPANCY"
        if pct < self.alert_pct:
            return "HIGH OCCUPANCY"
        return "AT THRESHOLD -- TIMING"

    def summary(self, duration_s, frames, loop_passes):
        return {
            "frames": frames,
            "duration_s": round(duration_s, 1),
            "detection_rounds": self.detection_rounds,
            "detections": self.detections,
            "passenger_tracks": len(self.all_tracks),
            "peak": self.peak,
            "mean": round(self.mean_count, 2),
            "final_count": self.count,
            "capacity": self.capacity,
            "alert_pct": self.alert_pct,
            "alert_threshold": self.alert_threshold,
            "overcrowding_episodes": self.overcrowding_episodes,
            "loop_passes": loop_passes,
            "events": self.events,
        }


# ---------------------------------------------------------------------------
# Simulation -- rendered bus interior, same pixel pipeline.
# A 30 s cycle: seats (2 + aisle + 2, nine rows) fill one
# passenger every 0.4 s, then two standing passengers join the
# aisle, taking the visible total to 38 -- above the default
# 90%-of-40 alert threshold, so OVERCROWDING fires after the
# sustain time. Near the end several passengers alight and the
# alert clears. Background colours are desaturated so only the
# magenta torsos pass the colour mask.
# ---------------------------------------------------------------------------
class BusSim:
    CYCLE_S = 30.0
    COLS_X = (200, 420, 860, 1080)      # 2 + aisle + 2
    ROWS_Y = tuple(215 + 55 * r for r in range(9))
    BOARD_EVERY_S = 0.4
    ALIGHT_AT_S = 25.0
    ALIGHT_COUNT = 9                    # 38 -> 29, alert clears

    def __init__(self, w=WORK_W, h=WORK_H, fps=FPS):
        self.w, self.h, self.fps = w, h, fps
        self.t = 0.0
        self.seats = [(x, y) for y in self.ROWS_Y
                      for x in self.COLS_X]          # 36 seats
        self.standing = [(640, 360), (640, 545)]     # aisle

    def _visible(self, ct):
        """How many figures are rendered at cycle time ct.

        This only decides what is DRAWN; the detector must
        still find every figure from the pixels.
        """
        total = len(self.seats) + len(self.standing)
        boarded = min(total, int(ct / self.BOARD_EVERY_S) + 1)
        if ct >= self.ALIGHT_AT_S:
            boarded = max(0, total - self.ALIGHT_COUNT)
        return boarded

    def frame(self):
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        img[:] = (105, 100, 92)                     # interior walls
        # Windows along both sides.
        for x in (30, 1130):
            cv2.rectangle(img, (x, 60), (x + 120, 660),
                          (150, 160, 165), -1)
        # Ceiling strip + handrail poles.
        cv2.rectangle(img, (0, 0), (self.w, 46), (80, 80, 80), -1)
        for x in (640,):
            cv2.line(img, (x, 46), (x, 120), (190, 190, 190), 8)
        # Aisle floor.
        cv2.rectangle(img, (545, 150), (735, self.h),
                      (70, 70, 70), -1)
        # Seat backs.
        for (x, y) in self.seats:
            cv2.rectangle(img, (x - 72, y - 26), (x + 72, y + 30),
                          (95, 85, 75), -1)
            cv2.rectangle(img, (x - 72, y - 26), (x + 72, y + 30),
                          (60, 55, 50), 2)

        ct = self.t % self.CYCLE_S
        visible = self._visible(ct)
        figures = self.seats + self.standing
        for i, (x, y) in enumerate(figures):
            if i >= visible:
                break
            if i < len(self.seats):
                self._draw_passenger(img, x, y, torso_w=118,
                                     torso_h=38)
            else:
                self._draw_passenger(img, x, y, torso_w=128,
                                     torso_h=95)
        self.t += 1.0 / self.fps
        return img

    @staticmethod
    def _draw_passenger(img, cx, cy, torso_w, torso_h):
        x0, x1 = int(cx - torso_w / 2), int(cx + torso_w / 2)
        y0, y1 = int(cy - torso_h / 2), int(cy + torso_h / 2)
        cv2.rectangle(img, (x0, y0), (x1, y1), SIM_TORSO, -1)
        cv2.circle(img, (int(cx), y0 - 13), 13,
                   (150, 190, 230), -1)             # head


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def overlay(frame, tracker):
    out = frame.copy()
    colour = ALERT_COLOUR if tracker.alert_active else PERSON_COLOUR
    for tr in tracker.tracks.values():
        if tracker.now - tr["last_seen"] > COUNT_HOLD_S:
            continue
        x, y, bw, bh = [int(v) for v in tr["box"]]
        cv2.rectangle(out, (x, y), (x + bw, y + bh), colour, 2)
        tag = f"passenger #{tr['id']}"
        lx = max(5, min(x + 4, out.shape[1] - 250))
        ly = max(24, y - 8)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.6, 2)
        cv2.rectangle(out, (lx - 4, ly - th - 6),
                      (lx + tw + 4, ly + 6), (15, 15, 15), -1)
        cv2.putText(out, tag, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, colour, 2)
    return out


def draw_strip(tracker, w=VIDEO_W, h=STRIP_H):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (24, 24, 24)
    alert = tracker.alert_active
    cv2.putText(img, tracker.status(), (24, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 1.05,
                ALERT_COLOUR if alert else PERSON_COLOUR, 3)
    cv2.putText(img, f"{tracker.count} visible passengers of "
                     f"{tracker.capacity} capacity "
                     f"({tracker.occupancy_pct:.0f}%)",
                (24, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (220, 220, 220), 2)
    cv2.putText(img, "Visible passengers only -- riders hidden "
                     "behind seats can be missed.",
                (24, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (165, 165, 165), 1)
    if tracker.events:
        et, text = tracker.events[-1]
        cv2.putText(img, f"last: {et:.1f}s {text}"[:78],
                    (24, 164), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (190, 190, 190), 1)
    return img


def draw_panel(tracker, t, mode_label, w=PANEL_W, h=CANVAS_H):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (18, 18, 18)
    alert = tracker.alert_active
    lines = [
        ("BUS OCCUPANCY", 0.72, PERSON_COLOUR, 2),
        (mode_label, 0.55, (200, 200, 200), 1),
        (f"t = {t:5.1f} s", 0.55, (200, 200, 200), 1),
        ("", 0.5, (0, 0, 0), 1),
        (f"PASSENGERS: {tracker.count}", 0.68,
         ALERT_COLOUR if alert else (235, 235, 235), 2),
        (f"capacity: {tracker.capacity}", 0.55,
         (200, 200, 200), 1),
        (f"occupancy: {tracker.occupancy_pct:.0f}%", 0.62,
         ALERT_COLOUR if alert else (235, 235, 235), 2),
    ]
    y = 36
    for text, scale, colour, thick in lines:
        if text:
            cv2.putText(img, text, (14, y),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, colour,
                        thick)
        y += 30
    # Occupancy bar with the alert threshold marked.
    bar_x, bar_w, bar_h = 14, w - 28, 22
    cv2.rectangle(img, (bar_x, y), (bar_x + bar_w, y + bar_h),
                  (70, 70, 70), -1)
    fill = int(bar_w * min(tracker.occupancy_pct, 100.0) / 100.0)
    cv2.rectangle(img, (bar_x, y), (bar_x + fill, y + bar_h),
                  ALERT_COLOUR if alert else PERSON_COLOUR, -1)
    tx = bar_x + int(bar_w * tracker.alert_pct / 100.0)
    cv2.line(img, (tx, y - 4), (tx, y + bar_h + 4),
             (240, 240, 240), 2)
    y += bar_h + 26
    cv2.putText(img, f"alert at {tracker.alert_pct:.0f}% "
                     f"({tracker.alert_threshold} pax) "
                     f"for {tracker.sustain_s:.0f} s",
                (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (170, 170, 170), 1)
    y += 36
    more = [
        (f"peak: {tracker.peak}", 0.55, (200, 200, 200), 1),
        (f"mean: {tracker.mean_count:.1f}", 0.55,
         (200, 200, 200), 1),
        (f"passenger tracks: {len(tracker.all_tracks)}", 0.52,
         (200, 200, 200), 1),
        (f"detections: {tracker.detections}", 0.52,
         (200, 200, 200), 1),
        ("", 0.5, (0, 0, 0), 1),
        (f"OVERCROWDING: {tracker.overcrowding_episodes}", 0.6,
         ALERT_COLOUR if alert else (235, 235, 235), 2),
        ("episodes", 0.5, (170, 170, 170), 1),
    ]
    for text, scale, colour, thick in more:
        if text:
            cv2.putText(img, text, (14, y),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, colour,
                        thick)
        y += 30
    if tracker.events:
        y = max(y + 6, h - 98)
        for et, text in tracker.events[-3:]:
            cv2.putText(img, f"{et:5.1f}s {text}"[:34], (14, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (175, 175, 175), 1)
            y += 24
    return img


def draw_canvas(frame, tracker, t, mode_label):
    shown = overlay(frame, tracker)
    video = cv2.resize(shown, (VIDEO_W, VIDEO_H))
    canvas = np.zeros((CANVAS_H, WORK_W, 3), dtype=np.uint8)
    canvas[0:VIDEO_H, 0:VIDEO_W] = video
    canvas[VIDEO_H:CANVAS_H, 0:VIDEO_W] = draw_strip(tracker)
    canvas[0:CANVAS_H, VIDEO_W:WORK_W] = draw_panel(
        tracker, t, mode_label)
    return canvas


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Bus passenger occupancy -- live count, "
                    "occupancy %, overcrowding alert.")
    ap.add_argument("--source", default="pick",
                    help="video file, webcam index, or 'pick' "
                         "(default: pick = file-picker dialog)")
    ap.add_argument("--simulate", action="store_true",
                    help="run on the rendered bus interior "
                         "instead of a video file (internal "
                         "logic check)")
    ap.add_argument("--duration", "--max-seconds", type=float,
                    default=30.0, dest="duration",
                    help="stop after this many seconds of video "
                         "(default 30)")
    ap.add_argument("--loop", action="store_true",
                    help="loop the input video until --duration; "
                         "tracks reset at each wrap")
    ap.add_argument("--no-display", action="store_true",
                    help="do not open a display window")
    ap.add_argument("--out", default="output.mp4",
                    help="output video path (default output.mp4)")
    ap.add_argument("--model", default=None,
                    help="yolov8n.onnx path (default: next to script)")
    ap.add_argument("--conf", type=float, default=CONF,
                    help="detection confidence threshold")
    ap.add_argument("--capacity", type=int,
                    default=DEFAULT_CAPACITY,
                    help="vehicle capacity for the occupancy %% "
                         "(default 40; e.g. 12 for a minibus)")
    ap.add_argument("--alert-pct", type=float, default=ALERT_PCT,
                    help="overcrowding threshold, %% of capacity "
                         "(default 90)")
    ap.add_argument("--sustain", type=float, default=SUSTAIN_S,
                    help="seconds at/above the threshold before "
                         "the alert fires (default 3)")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    weights = args.model or os.path.join(here, "yolov8n.onnx")
    stem = os.path.splitext(args.out)[0]
    events_path = stem + "_events.log"
    summary_path = stem + "_summary.txt"

    sim = BusSim() if args.simulate else None
    cap = None
    total_frames = None
    if sim is None:
        cap = open_source(args.source)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frames = int(args.duration * FPS)

    writer = cv2.VideoWriter(args.out,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (WORK_W, CANVAS_H))
    if not writer.isOpened():
        print(f"Could not open video writer for {args.out!r}")
        sys.exit(1)

    detector = None if args.simulate else YoloPersonDetector(
        weights, conf=args.conf)
    tracker = OccupancyTracker(capacity=args.capacity,
                               alert_pct=args.alert_pct,
                               sustain_s=args.sustain)
    if not args.no_display:
        cv2.namedWindow("Bus passenger occupancy",
                        cv2.WINDOW_NORMAL)

    frame_no = 0
    t = 0.0
    started = time.time()
    mode_label = "SIMULATION" if args.simulate else "REAL MODE"
    loop_passes = 0

    while frame_no < max_frames:
        if sim is not None:
            raw = sim.frame()
        else:
            ok, raw = cap.read()
            if not ok:
                if args.loop and total_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loop_passes += 1
                    tracker.on_loop(t)
                    continue
                break
        frame = cv2.resize(raw, (WORK_W, WORK_H))

        if frame_no % DETECT_EVERY == 0:
            dets = sim_detect(frame) if sim is not None \
                else detector.detect(frame)
            tracker.update(dets, t)

        canvas = draw_canvas(frame, tracker, t, mode_label)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Bus passenger occupancy", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
        frame_no += 1
        t = frame_no / FPS

    writer.release()
    if cap is not None:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    summ = tracker.summary(t, frame_no, loop_passes)
    with open(events_path, "w", encoding="utf-8") as fh:
        for et, text in tracker.events:
            fh.write(f"{et:7.1f}s  {text}\n")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Bus passenger occupancy\n")
        fh.write(f"mode: {mode_label}\n")
        fh.write(f"duration: {summ['duration_s']} s "
                 f"({summ['frames']} frames)\n")
        fh.write(f"detection rounds: {summ['detection_rounds']}\n")
        fh.write(f"person detections: {summ['detections']}\n")
        fh.write(f"capacity: {summ['capacity']}  "
                 f"alert threshold: {summ['alert_pct']:.0f}% "
                 f"({summ['alert_threshold']} passengers) "
                 f"sustained {args.sustain:.0f} s\n")
        fh.write(f"passenger tracks: {summ['passenger_tracks']} "
                 f"(track segments, not distinct people)\n")
        fh.write(f"peak visible passengers: {summ['peak']} "
                 f"({100.0 * summ['peak'] / summ['capacity']:.0f}% "
                 f"of capacity)\n")
        fh.write(f"mean visible passengers: {summ['mean']}\n")
        fh.write(f"final count: {summ['final_count']}\n")
        fh.write(f"overcrowding episodes: "
                 f"{summ['overcrowding_episodes']}\n")
        fh.write(f"loop passes: {summ['loop_passes']} "
                 f"(tracks reset at each wrap)\n")
        fh.write("note: visible passengers only -- riders "
                 "occluded behind seats can be missed.\n")
        fh.write("events:\n")
        for et, text in tracker.events:
            fh.write(f"  {et:7.1f}s  {text}\n")

    wall = time.time() - started
    print(f"Done: {frame_no} frames in {t:.1f} s of video "
          f"({wall:.0f} s wall time)")
    print(f"  rounds: {summ['detection_rounds']} | person "
          f"detections: {summ['detections']}")
    print(f"  passenger tracks: {summ['passenger_tracks']} | "
          f"peak: {summ['peak']} | mean: {summ['mean']} | "
          f"final: {summ['final_count']}")
    print(f"  capacity: {summ['capacity']} | occupancy peak: "
          f"{100.0 * summ['peak'] / summ['capacity']:.0f}% | "
          f"overcrowding episodes: "
          f"{summ['overcrowding_episodes']} | "
          f"loops: {summ['loop_passes']}")
    print(f"  video: {args.out}")
    print(f"  events: {events_path}")
    print(f"  summary: {summary_path}")


if __name__ == "__main__":
    main()
