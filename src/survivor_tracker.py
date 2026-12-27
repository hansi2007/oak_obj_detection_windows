"""Multi-person tracker with smoothing. No camera or ROS code in this file.
Boxes are pixel (xmin, ymin, xmax, ymax). Times are in seconds."""
from dataclasses import dataclass, field
from math import hypot


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)
    return inter / union if union > 0 else 0.0


def center(b):
    return (b[0]+b[2]) / 2, (b[1]+b[3]) / 2


@dataclass
class Track:
    track_id: int            # 0 until confirmed
    box: tuple               # smoothed box
    raw_box: tuple
    conf: float
    first_seen: float
    last_seen: float
    hits: int = 1
    missed: int = 0
    confirmed: bool = False
    history: list = field(default_factory=list)   # (time, x, y)


class Tracker:
    def __init__(self, alpha=0.5, high_conf=0.35, confirm_hits=3,
                 max_lost_s=1.5, min_iou=0.2, max_dist=0.8, history_len=40):
        self.alpha = alpha                # 1 = no smoothing
        self.high_conf = high_conf        # needed to START a track
        self.confirm_hits = confirm_hits
        self.max_lost_s = max_lost_s
        self.min_iou = min_iou
        self.max_dist = max_dist          # centre gate, fraction of box size
        self.history_len = history_len
        self.tracks = []
        self.next_id = 1

    def _score(self, t, box):
        overlap = iou(t.box, box)
        (ax, ay), (bx, by) = center(t.box), center(box)
        size = max(t.box[2]-t.box[0], t.box[3]-t.box[1], 1)
        dist = hypot(ax-bx, ay-by) / size
        if overlap < self.min_iou and dist > self.max_dist:
            return None
        return overlap + max(0.0, 1.0 - dist)

    def update(self, detections, now):
        """detections: list of (box, confidence). Returns matches {det_index: Track}."""
        self.tracks = [t for t in self.tracks if now - t.last_seen <= self.max_lost_s]
        matches, used = {}, set()
        # Strong detections are matched first, weak ones only keep tracks alive.
        for strong in (True, False):
            pairs = []
            for i, (box, conf) in enumerate(detections):
                if (conf >= self.high_conf) != strong:
                    continue
                for k, t in enumerate(self.tracks):
                    s = self._score(t, box)
                    if s is not None and k not in used:
                        pairs.append((t.confirmed, s, i, k))
            for _, _, i, k in sorted(pairs, reverse=True):
                if i in matches or k in used:
                    continue
                used.add(k)
                t, (box, conf) = self.tracks[k], detections[i]
                a = self.alpha
                t.box = tuple(a*n + (1-a)*o for n, o in zip(box, t.box))
                t.raw_box, t.conf, t.last_seen = box, conf, now
                t.hits += 1
                t.missed = 0
                matches[i] = t

        for k, t in enumerate(self.tracks):
            if k not in used:
                t.missed += 1
        # Unconfirmed tracks get only one missed frame (removes false blips).
        self.tracks = [t for t in self.tracks if t.confirmed or t.missed <= 1]

        for i, (box, conf) in enumerate(detections):
            if i not in matches and conf >= self.high_conf:
                t = Track(0, box, box, conf, now, now)
                self.tracks.append(t)
                matches[i] = t

        seen = {id(t) for t in matches.values()}
        for t in [t for t in self.tracks if id(t) in seen]:   # oldest first
            if not t.confirmed and t.hits >= self.confirm_hits:
                t.confirmed, t.track_id = True, self.next_id
                self.next_id += 1
            t.history = (t.history + [(now, *center(t.box))])[-self.history_len:]
        return matches

    @property
    def active(self):
        return [t for t in self.tracks if t.confirmed]

    @property
    def total_confirmed(self):
        return self.next_id - 1
