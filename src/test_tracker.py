import unittest
from survivor_tracker import Tracker

A, B = (100, 100, 200, 300), (400, 100, 500, 300)


class TrackerTest(unittest.TestCase):
    def run_frames(self, tracker, frames):
        for i, dets in enumerate(frames):
            tracker.update(dets, i * 0.125)
        return tracker

    def test_two_people_keep_ids_when_order_swaps(self):
        t = self.run_frames(Tracker(), [[(A, .9), (B, .8)]]*3 + [[(B, .8), (A, .9)]])
        self.assertEqual(sorted((x.track_id, x.box) for x in t.active), [(1, A), (2, B)])

    def test_single_blip_is_not_confirmed(self):
        t = self.run_frames(Tracker(), [[(A, .9)], [], [], []])
        self.assertEqual(t.total_confirmed, 0)

    def test_short_dropout_keeps_id(self):
        t = self.run_frames(Tracker(), [[(A, .9)]]*3 + [[]]*5 + [[(A, .9)]])
        self.assertEqual([x.track_id for x in t.active], [1])

    def test_expires_after_long_loss(self):
        t = self.run_frames(Tracker(), [[(A, .9)]]*3 + [[]]*20)
        self.assertEqual(t.active, [])

    def test_weak_detection_keeps_but_never_starts(self):
        t = self.run_frames(Tracker(), [[(A, .9)]]*3 + [[(A, .25), (B, .25)]]*3)
        self.assertEqual(t.total_confirmed, 1)
        self.assertEqual(t.active[0].missed, 0)


if __name__ == "__main__":
    unittest.main()
