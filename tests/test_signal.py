"""The traffic light that starts lap 2."""
import unittest

import cv2
import numpy as np

from src.perception.signal import DARK, SignalWatch, lamps

# Lighter than the housing test's threshold, so a lens drawn on bare
# background is NOT taken for a lamp unless a housing is drawn as well.
BACKGROUND = (120, 120, 120)
GREEN, RED = (40, 255, 50), (15, 20, 255)


def frame(colour=None, *, at=(470, 70), radius=15, housing=True,
          size=(640, 480)):
    """A BGR frame with one lit lens and, if asked, its housing.

    The housing goes above a green lens and below a red one, which is where
    the rest of the stack is on the real light: red at the top of the three,
    green at the bottom.
    """
    width, height = size
    image = np.full((height, width, 3), BACKGROUND, np.uint8)
    if colour is None:
        return image
    x, y = at
    if housing:
        above = colour is GREEN
        top = y - 4 * radius if above else y + radius
        cv2.rectangle(image, (x - 2 * radius, top),
                      (x + 2 * radius, top + 3 * radius),
                      (DARK // 3,) * 3, -1)
    cv2.circle(image, (x, y), radius, colour, -1)
    return image


class LampTest(unittest.TestCase):
    def test_a_missing_frame_is_nothing_lit(self):
        """The bench stubs drive with no camera at all."""
        self.assertEqual(lamps(None), dict(red=False, green=False))

    def test_an_empty_frame_is_nothing_lit(self):
        self.assertEqual(lamps(frame()), dict(red=False, green=False))

    def test_it_reads_the_green_lamp(self):
        self.assertTrue(lamps(frame(GREEN))['green'])

    def test_it_reads_the_red_lamp(self):
        self.assertTrue(lamps(frame(RED))['red'])

    def test_a_lens_with_no_housing_is_not_a_lamp(self):
        """A green cone is a green blob. What it has not got is a stack of
        dark lenses above it, and the course is full of green cones."""
        self.assertFalse(lamps(frame(GREEN, housing=False))['green'])

    def test_a_lamp_on_the_left_is_scenery(self):
        """The light stands to the right of the lane on the top straight."""
        self.assertFalse(lamps(frame(GREEN, at=(120, 70)))['green'])

    def test_a_lamp_below_the_top_third_is_not_read(self):
        """Below the horizon is pavement and cones, not a light on a mast."""
        self.assertFalse(lamps(frame(GREEN, at=(470, 300)))['green'])

    def test_a_frame_that_is_not_bgr_bytes_is_refused(self):
        with self.assertRaises(ValueError):
            lamps(np.zeros((480, 640), np.uint8))


class WatchTest(unittest.TestCase):
    def test_it_waits_for_a_run_of_green(self):
        """One frame is not enough: starting early is a disqualification."""
        watch = SignalWatch(confirm_frames=4)
        for _ in range(3):
            self.assertFalse(watch.update(frame(GREEN)))
        self.assertTrue(watch.update(frame(GREEN)))

    def test_a_broken_run_starts_again(self):
        watch = SignalWatch(confirm_frames=4)
        watch.update(frame(GREEN))
        watch.update(frame(GREEN))
        watch.update(frame())
        for _ in range(3):
            self.assertFalse(watch.update(frame(GREEN)))
        self.assertTrue(watch.update(frame(GREEN)))

    def test_red_never_says_go(self):
        watch = SignalWatch(confirm_frames=2)
        for _ in range(20):
            self.assertFalse(watch.update(frame(RED)))
        self.assertTrue(watch.saw_red)

    def test_once_it_has_gone_it_stays_gone(self):
        """The light leaves the frame as soon as the car moves off, and the
        lap must not stop because of that."""
        watch = SignalWatch(confirm_frames=1)
        self.assertTrue(watch.update(frame(GREEN)))
        self.assertTrue(watch.update(frame()))
        self.assertTrue(watch.go)


if __name__ == '__main__':
    unittest.main()
