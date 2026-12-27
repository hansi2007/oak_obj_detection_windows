"""Turns floor positions (metres) into unique survivors and grid boxes.
The positions below are SAMPLE values; the camera does not produce them yet."""
from math import hypot, isfinite

ARENA_M = 15.0   # arena size
CELL_M = 2.0     # grid box size: confirm with your team


def grid_box(x, y):
    """BOX-A1 starts at (0, 0). Returns None if outside the arena."""
    if not (isfinite(x) and isfinite(y) and 0 <= x <= ARENA_M and 0 <= y <= ARENA_M):
        return None
    return f"BOX-{chr(ord('A') + int(x // CELL_M))}{int(y // CELL_M) + 1}"


class Registry:
    def __init__(self, same_person_m=0.6, confirm_hits=3):
        self.radius = same_person_m
        self.confirm_hits = confirm_hits
        self.people = []

    def update(self, positions):
        """positions: list of (x, y) seen in ONE frame."""
        valid = [p for p in positions if grid_box(*p)]
        pairs = sorted((hypot(x - s["x"], y - s["y"]), i, k)
                       for i, (x, y) in enumerate(valid)
                       for k, s in enumerate(self.people))
        done, used = set(), set()
        for d, i, k in pairs:        # nearest first, one detection per person
            if d > self.radius or i in done or k in used:
                continue
            done.add(i)
            used.add(k)
            s, (x, y) = self.people[k], valid[i]
            s["hits"] += 1
            s["x"] += (x - s["x"]) / s["hits"]     # running average
            s["y"] += (y - s["y"]) / s["hits"]
        for i, (x, y) in enumerate(valid):
            if i not in done:
                self.people.append({"x": x, "y": y, "hits": 1, "id": None})
        for s in self.people:
            if s["id"] is None and s["hits"] >= self.confirm_hits:
                s["id"] = f"S{len(self.survivors) + 1:02d}"

    @property
    def survivors(self):
        return [s for s in self.people if s["id"]]


if __name__ == "__main__":
    reg = Registry()
    for _ in range(3):
        reg.update([(4.25, 2.65), (10.1, 7.9)])     # two people
    for _ in range(3):
        reg.update([(4.40, 2.55)])                  # first person seen again
    for s in reg.survivors:
        print(s["id"], f"X={s['x']:.2f} m Y={s['y']:.2f} m", grid_box(s["x"], s["y"]))
    print("Total survivors:", len(reg.survivors))
