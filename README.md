# Bus Passenger Occupancy

Live visible-passenger counting for a bus interior camera: YOLOv8n
person detection with centroid tracking, an occupancy board against a
configurable vehicle capacity, and a sustained **OVERCROWDING** alert
with a timestamped event log.

Built by **Abdul Hanan** — Computer Vision Developer
(Python · OpenCV · PyTorch · YOLOv8).

## What it does

- **Detection** — YOLOv8n person detection through OpenCV DNN
  (`yolov8n.onnx` included; no torch/ultralytics needed at run time),
  every 3rd frame, with centroid tracking and persistent passenger IDs.
- **Live count** — passengers currently tracked. A track is held
  briefly (~0.9 s) through a missed detection so the count does not
  flicker. Peak and mean occupancy are tracked over the run.
- **Occupancy board** — count / capacity as a percentage with a bar.
  Capacity is configurable (`--capacity`, default 40 for a typical
  city bus; use e.g. `--capacity 12` for a minibus). The percentage is
  only as meaningful as the capacity you set for the vehicle in view.
- **OVERCROWDING alert** — when occupancy stays at or above
  `--alert-pct` (default 90% of capacity) continuously for
  `--sustain` seconds (default 3 s, time-based, not frame count), an
  OVERCROWDING event fires and the board shows a red alert until
  occupancy drops back below the threshold. One event per continuous
  episode, not one per frame.
- **Event log + summary** — written next to the output video as
  `<output>_events.log` and `<output>_summary.txt`, with count
  changes, peaks, loop wraps and alert start/end, all timestamped.

## Demo (real footage, honest numbers)

The demo video was rendered by running this code in real mode on a
fresh free-licence clip — Mixkit **"Friends laughing on a bus"**
(inside a bus at night, three seated passengers visible), looped to
30 s (2 loop wraps, tracks reset at each wrap), at the default
capacity of 40:

- 900 frames, 300 detection rounds, 762 person detections
- **Peak 3 visible passengers, mean 3.0, final count 3** — the board
  reads **3 / 40 = 8% occupancy (LOW OCCUPANCY)** for essentially the
  whole demo, with one brief dip to 2 at 5.9 s before returning to 3
  at 6.0 s
- 9 passenger tracks in total (the same 3 passengers re-tracked after
  each of the 2 loop wraps — track segments, not distinct people)
- **0 overcrowding episodes** — correctly, because 3 passengers in a
  40-capacity bus is not overcrowding. The alert was **not** faked on
  the real footage by shrinking the capacity.

The OVERCROWDING path was verified separately in **simulation only**
(see below): the rendered bus filled to 38 visible passengers
(95% of 40), the alert fired at 17.1 s after the 3 s sustain, and it
cleared at 25.8 s when passengers alighted back to 29 (72%).

## Honest limits

- **Visible passengers only.** Riders occluded behind seat backs,
  standing passengers or each other can be missed, and a reflection in
  a window can occasionally be counted. This is an occupancy estimate
  for operations awareness, not a fare-audit or safety-certification
  count.
- **One camera sees one part of the vehicle.** Passengers outside the
  frame are not counted, so if the camera does not see the whole
  saloon, set `--capacity` to the capacity of the area it covers.
- **Track totals are track segments, not distinct people** — a
  passenger hidden for over ~1.5 s gets a new ID.

## Usage (Windows CMD)

```bat
pip install -r requirements.txt
python bus_passenger_occupancy.py --source pick
python bus_passenger_occupancy.py
python bus_passenger_occupancy.py --source 0
python bus_passenger_occupancy.py --source bus.mp4 --loop --out demo.mp4
python bus_passenger_occupancy.py --source bus.mp4 --capacity 12
python bus_passenger_occupancy.py --simulate --out sim.mp4
```

- Running with no arguments (or `--source pick`) opens a file-picker
  dialog to choose a video. Press **Q** to quit.
- `--source` accepts a video file, a webcam index, or `pick`.
- `--capacity`, `--alert-pct` and `--sustain` tune the occupancy
  board and alert; `--loop` loops a short clip (tracks reset at each
  wrap); `--duration` caps the run length in seconds.

## Simulation mode

`--simulate` renders a bus interior (2 + aisle + 2 seats, nine rows)
that fills passenger by passenger, adds two standing passengers in the
aisle, then partly empties — and feeds those rendered frames through
the **same** tracker, occupancy and alert logic as real mode. The sim
detector finds the figures from the rendered pixels with a colour
mask; it never reads the simulation's ground truth. It exists as an
internal logic check (it is how the OVERCROWDING alert above was
verified), **not** as a demo of real-world performance.

## Files

- `bus_passenger_occupancy.py` — the full pipeline (real + simulation)
- `yolov8n.onnx` — YOLOv8n weights for OpenCV DNN (auto-exported via
  Ultralytics if missing)
- `requirements.txt` — `opencv-python-headless`, `numpy`

## Author

Abdul Hanan — Computer Vision Developer.
GitHub: https://github.com/alishan24456-glitch
