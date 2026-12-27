import unittest
from survivor_registry import Registry, grid_box


def feed(reg, frame, n=3):
    for _ in range(n):
        reg.update(frame)


class RegistryTest(unittest.TestCase):
    def test_revisit_is_not_counted_twice(self):
        r = Registry(); feed(r, [(4.2, 2.6)]); feed(r, [(9, 9)]); feed(r, [(4.4, 2.5)])
        self.assertEqual(len(r.survivors), 2)

    def test_two_close_people_in_one_frame_stay_separate(self):
        r = Registry(); feed(r, [(4.0, 4.0), (4.4, 4.0)])
        self.assertEqual(len(r.survivors), 2)

    def test_single_false_reading_is_ignored(self):
        r = Registry(); r.update([(1, 1)])
        self.assertEqual(r.survivors, [])

    def test_grid(self):
        self.assertEqual(grid_box(4.25, 2.65), "BOX-C2")
        self.assertIsNone(grid_box(-0.1, 3))
        self.assertIsNone(grid_box(3, 16))


if __name__ == "__main__":
    unittest.main()
