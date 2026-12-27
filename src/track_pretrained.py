"""Tracking with the PRETRAINED model. Needs quick.py and airmouse_yolov8n.blob.
Keys: S = save images, Q/ESC = quit."""
import argparse, csv, json, time
from pathlib import Path
import cv2
import numpy as np
import quick
from survivor_tracker import Tracker, center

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
    a = ap.parse_args()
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
                if not a.headless:
                    cv2.imshow("Layer 3 tracking", view)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("s"):
                        cv2.imwrite(str(out/f"{seq}_raw.jpg"), raw)
                        cv2.imwrite(str(out/f"{seq}_marked.jpg"), view)
    except KeyboardInterrupt:
        pass
    finally:
        det_file.close()
        trk_file.close()
        (out/"tracks.json").write_text(json.dumps(list(summary.values()), indent=2))
        print("Saved to", out)


if __name__ == "__main__":
    main()
