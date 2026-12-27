"""SIMULATION: live camera detection, pretend drone in a 15 x 15 m maze.
Run: python maze_sim.py
Keys: W/S forward/back, A/D turn left/right, M = save map, Q = quit.
Height, tilt and drone position are ASSUMED, so map positions are not real."""
import argparse, csv, json, time
from pathlib import Path
import cv2
import numpy as np
import quick
from survivor_tracker import Tracker, center
from survivor_registry import grid_box
from floor_math import floor_position
from math import cos, sin, radians
from collections import deque

M = 40   # map pixels per metre
GAP_SECONDS = 5   # nothing visible for this long -> next appearance counts again
CONFIRM = 8       # frames in a row before counting (about 1 s at 8 FPS)
PAD = 30          # pixels; boxes this close are treated as one person


def merge_boxes(boxes):
    boxes = [list(b) for b in boxes]
    i = 0
    while i < len(boxes):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if (a[0] <= b[2] + PAD and b[0] <= a[2] + PAD and
                    a[1] <= b[3] + PAD and b[1] <= a[3] + PAD):
                boxes[i] = [min(a[0], b[0]), min(a[1], b[1]),
                            max(a[2], b[2]), max(a[3], b[3])]
                del boxes[j]
                i = -1          # start again after a merge
                break
        i += 1
    return boxes


class AppearanceCounter:
    def __init__(self):
        self.survivors = []
        self.present = 0        # already counted in this appearance
        self.last_seen = None
        self.history = deque(maxlen=CONFIRM)

    def update(self, positions, visible, now):
        if self.last_seen is not None and now - self.last_seen >= GAP_SECONDS:
            self.present = 0
            self.history.clear()
        if visible:
            self.last_seen = now
        self.history.append(len(positions))
        if len(self.history) < CONFIRM:
            return
        new = min(self.history) - self.present
        if new > 0:
            for x, y in positions[self.present:self.present + new]:
                self.survivors.append(
                    {"id": f"S{len(self.survivors) + 1:02d}", "x": x, "y": y})
            self.present += new


def to_world(drone, right, ahead):
    x, y, h = drone
    h = radians(h)
    return (x + ahead*cos(h) + right*sin(h), y + ahead*sin(h) - right*cos(h))


def map_image(drone, registry):
    side = 15 * M
    img = np.full((side, side, 3), 255, np.uint8)
    pt = lambda x, y: (int(x*M), int(side - y*M))
    for i in range(0, 16, 2):
        cv2.line(img, pt(i, 0), pt(i, 15), (200, 200, 200), 1)
        cv2.line(img, pt(0, i), pt(15, i), (200, 200, 200), 1)
    for c in range(8):
        for r in range(8):
            cv2.putText(img, f"{chr(65+c)}{r+1}", pt(2*c+0.1, 2*r+0.2), 0, 0.4, (150, 150, 150), 1)
    x, y, h = drone
    tip = pt(x + 0.8*cos(radians(h)), y + 0.8*sin(radians(h)))
    cv2.arrowedLine(img, pt(x, y), tip, (255, 0, 0), 3, tipLength=0.4)
    for p in registry.survivors:
        cv2.circle(img, pt(p["x"], p["y"]), 7, (0, 0, 255), -1)
        cv2.putText(img, f'{p["id"]} {grid_box(p["x"], p["y"])}', pt(p["x"]+0.2, p["y"]), 0, 0.5, (0, 0, 255), 1)
    cv2.putText(img, f"SIMULATION  Survivors: {len(registry.survivors)}", (8, 18), 0, 0.55, (0, 0, 0), 2)
    return img


SIZE = 640


def draw(img, tracker, fps):
    for t in tracker.tracks:          # grey = seen, ID not assigned yet
        if not t.confirmed and t.missed == 0:
            x1, y1, x2, y2 = map(int, t.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (160, 160, 160), 2)
            cv2.putText(img, f"{t.conf:.0%} ...", (x1, max(40, y1-6)), 0, 0.55, (160, 160, 160), 2)
    for t in tracker.active:
        x1, y1, x2, y2 = map(int, t.box)
        color = (0, 255, 0) if t.missed == 0 else (0, 165, 255)
        cx, cy = map(int, center(t.box))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.circle(img, (cx, cy), 4, color, -1)
        label = f"T{t.track_id:02d} {t.conf:.0%} X={cx} Y={cy}" + (" LOST" if t.missed else "")
        cv2.putText(img, label, (x1, max(40, y1-6)), 0, 0.55, color, 2)
        pts = np.array([(int(x), int(y)) for _, x, y in t.history], np.int32)
        cv2.polylines(img, [pts], False, color, 1)
    visible = sum(t.missed == 0 for t in tracker.active)
    cv2.putText(img, f"FPS {fps:.1f}  Visible {visible}  Active {len(tracker.active)}"
                f"  Track IDs {tracker.total_confirmed}", (8, 22), 0, 0.6, (0, 255, 255), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blob", default=str(Path(quick.__file__).with_name("airmouse_yolov8n.blob")))
    ap.add_argument("--conf", type=float, default=0.35, help="needed to start a track")
    ap.add_argument("--low-conf", type=float, default=0.20, help="can keep a track alive")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--max-lost", type=float, default=1.5)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--height", type=float, default=1.2, help="assumed drone height, metres")
    ap.add_argument("--tilt", type=float, default=20, help="assumed downward tilt, degrees")
    a = ap.parse_args()
    cal = json.loads(Path("config/camera_calibration.json").read_text())
    registry = AppearanceCounter()
    drone = [1.0, 1.0, 90.0]      # x, y, heading (90 = up the map)
    if not Path(a.blob).is_file():
        raise SystemExit(f"Blob not found: {a.blob}")

    import depthai as dai
    out = Path("runs_tracking") / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    tracker = Tracker(alpha=a.alpha, high_conf=a.conf, max_lost_s=a.max_lost)
    summary, fps, last = {}, 0.0, None
    det_file = open(out/"detections.csv", "w", newline="")
    trk_file = open(out/"tracks.csv", "w", newline="")
    det_csv, trk_csv = csv.writer(det_file), csv.writer(trk_file)
    det_csv.writerow("device_s frame track_id confidence left top right bottom".split())
    trk_csv.writerow("device_s frame track_id missed confidence raw_x raw_y filt_x filt_y foot_x foot_y".split())

    try:
        with dai.Device(quick.build(False, a.low_conf)) as device:
            q_rgb = device.getOutputQueue("rgb", maxSize=4, blocking=False)
            q_nn = device.getOutputQueue("det", maxSize=4, blocking=False)
            while True:
                packet, msg = q_nn.get(), q_rgb.get()
                # wait for the frame that belongs to this result
                while msg.getSequenceNum() != packet.getSequenceNum():
                    if msg.getSequenceNum() < packet.getSequenceNum():
                        msg = q_rgb.get()
                    else:
                        packet = q_nn.get()
                seq = packet.getSequenceNum()
                now = msg.getTimestamp().total_seconds()
                if last is not None and now > last:
                    inst = 1 / (now - last)
                    fps = inst if fps == 0 else 0.9*fps + 0.1*inst
                last = now

                dets = [(tuple(float(np.clip(v, 0, 1)) * (SIZE-1) for v in (d.xmin, d.ymin, d.xmax, d.ymax)),
                         float(d.confidence)) for d in packet.detections if d.label == 0]
                matches = tracker.update(dets, now)
                for i, (box, conf) in enumerate(dets):
                    t = matches.get(i)
                    det_csv.writerow([now, seq, t.track_id if t else 0, round(conf, 3),
                                      *[round(v, 1) for v in box]])
                for t in tracker.active:
                    rx, ry = center(t.raw_box)
                    fx, fy = center(t.box)
                    seen = t.missed == 0
                    trk_csv.writerow([now, seq, t.track_id, t.missed, round(t.conf, 3),
                                      round(rx, 1) if seen else "", round(ry, 1) if seen else "",
                                      round(fx, 1), round(fy, 1), round(fx, 1), round(t.box[3], 1)])
                    if seen:
                        s = summary.setdefault(t.track_id, {"track_id": t.track_id,
                            "first_seen_s": t.first_seen, "observations": t.hits - 1,
                            "best_confidence": 0})
                        s.update(last_seen_s=now, observations=s["observations"] + 1,
                                 best_confidence=max(s["best_confidence"], round(t.conf, 3)),
                                 pixel_x=round(fx), pixel_y=round(fy),
                                 world_x_m=None, world_y_m=None, localization_valid=False)

                raw = msg.getCvFrame()
                view = raw.copy()
                draw(view, tracker, fps)
                positions = []
                boxes = merge_boxes([t.raw_box for t in tracker.active if not t.missed])
                for x1, y1, x2, y2 in boxes:
                    # box touching the bottom edge means the feet are cut off
                    pos = None if y2 >= SIZE - 8 else floor_position(
                        (x1+x2)/2, y2, cal["K"], cal["distortion"], a.height, a.tilt)
                    if pos is None:
                        text = "show feet"
                    else:
                        right, ahead = pos
                        x, y = to_world(drone, right, ahead)
                        positions.append((x, y))
                        text = f"ahead {ahead:.2f}m right {right:.2f}m {grid_box(x, y) or 'outside'}"
                    cv2.putText(view, text, (int(x1), int(y1) + 20), 0, 0.5, (0, 255, 255), 2)
                registry.update(positions, bool(boxes), now)
                cv2.putText(view, f"Survivors (simulated): {len(registry.survivors)}",
                            (8, 46), 0, 0.6, (0, 255, 255), 2)
                if not a.headless:
                    cv2.imshow("Layer 3 tracking", view)
                    cv2.imshow("Maze map", map_image(drone, registry))
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    move = {ord("w"): 0.25, ord("s"): -0.25}.get(key, 0)
                    turn = {ord("a"): 15, ord("d"): -15}.get(key, 0)
                    drone[0] = min(15, max(0, drone[0] + move*cos(radians(drone[2]))))
                    drone[1] = min(15, max(0, drone[1] + move*sin(radians(drone[2]))))
                    drone[2] = (drone[2] + turn) % 360
                    if key == ord("m"):
                        cv2.imwrite(str(out/"survivor_map.png"), map_image(drone, registry))
                        (out/"survivors.json").write_text(json.dumps([
                            {"id": p["id"], "x_m": round(p["x"], 2), "y_m": round(p["y"], 2),
                             "grid": grid_box(p["x"], p["y"]), "simulated": True}
                            for p in registry.survivors], indent=2))
    except KeyboardInterrupt:
        pass
    finally:
        det_file.close()
        trk_file.close()
        (out/"tracks.json").write_text(json.dumps(list(summary.values()), indent=2))
        print("Saved to", out)


if __name__ == "__main__":
    main()
