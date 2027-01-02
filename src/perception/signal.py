"""The traffic light, read from one camera frame.

The lamp test is ported from `sim/rl/signal_vision.py` on the RL branch, which
had already solved the part that is easy to get wrong: a red cone and the ring
of a speed limit sign both pass a plain colour-and-roundness test, and the
course is full of both. What tells the lamp apart is the dark housing stacked
next to it, since nothing else on the track is a lit disc with a black box
above or below it.

Taken rather than imported because that module also carries `transverse` and
`numeral`, for the stop line and the 40/80 signs. `FinishLine` already reads
the stop line from the lane finder's crossings, and the speed signs belong to
a mission we are not driving, so the rest would be code nobody calls.

Frames here are BGR, which is what the vehicle code passes around; the RL
version takes RGB. The thresholds are the same numbers either way because the
conversion to HSV is told which it is being given.

WHY GREEN AND NOT RED. The camera sits 0.2298 m up and looks 0.474 rad down,
so with a 60 degree vertical field the top of the frame is only 2.8 degrees
above horizontal: at the 1.2 m the car stops at, everything above z 0.289 m is
out of shot. The red lens is at z 0.308 m and the green at z 0.172 m. Red is
therefore clipped away exactly when the car is waiting at the line, and only
comes into frame from about 1.7 m back. Red is reported when it is visible and
is worth logging, but the thing that starts the lap is green coming on, which
is also how 양유경 described the real sequence.
"""
import cv2
import numpy as np

# Where the lamp has to be across the frame. The light stands to the right of
# the lane, so anything in the left half is scenery.
RIGHT_OF = 0.53
# A lit lens is a filled round blob, not a thin sliver or a wide wall.
MIN_SIDE = 3
FILL = 0.55
ASPECT = (0.55, 1.65)
MAX_WIDTH = 0.105
# The housing: how dark, and how much of the patch beside the lens.
DARK = 85
DARK_SHARE = 0.45

RED = ((0, 110, 110), (10, 255, 255))
RED_WRAP = ((170, 110, 110), (179, 255, 255))
GREEN = ((55, 110, 110), (87, 255, 255))
GREEN_MIN_FILL = 0.30  # a clipped highlight still needs enough green lens pixels
HIGHLIGHT = ((0, 0, 245), (180, 44, 255))


def _lens_boxes(mask, highlights=None):
    """Find coloured lens candidates, filling clipped highlights only inside them."""
    width = mask.shape[1]
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, dx, dy = cv2.boundingRect(contour)
        if min(dx, dy) < MIN_SIDE or x + dx / 2 < RIGHT_OF * width:
            continue
        if not ASPECT[0] < dx / dy < ASPECT[1] or dx > MAX_WIDTH * width:
            continue
        colour = mask[y:y + dy, x:x + dx] > 0
        if highlights is not None and colour.mean() >= GREEN_MIN_FILL:
            colour |= highlights[y:y + dy, x:x + dx]
        if colour.mean() >= FILL:
            yield x, y, dx, dy


def _dark_housing(patch):
    return bool(patch.size and (patch.max(axis=2) < DARK).mean() > DARK_SHARE)


def _main_lenses(boxes):
    """Ignore small fragments at the same level as a larger nearby lens."""
    selected = []
    for x, y, dx, dy in sorted(boxes, key=lambda box: box[2] * box[3], reverse=True):
        cx, cy = x + dx / 2, y + dy / 2
        duplicate = any(
            dx * dy <= width * height / 2
            and abs(cx - (left + width / 2)) <= 1.5 * width
            and abs(cy - (top + height / 2)) <= 0.6 * height
            for left, top, width, height in selected
        )
        if not duplicate:
            selected.append((x, y, dx, dy))
    return selected


def _upper_lamps(hsv, highlights, box):
    """Check the red and amber positions in the same stack as a green candidate."""
    x, y, dx, dy = box
    centre = y + dy / 2
    left, right = max(0, x - dx // 5), x + dx + dx // 5
    seen = []
    for near, far in ((2.15, 3.55), (0.65, 2.15)):
        lo, hi = max(0, round(centre - far * dy)), max(0, round(centre - near * dy))
        hue, sat, value = hsv[lo:hi, left:right].transpose(2, 0, 1)
        warm = ((hue <= 42) | (hue >= 170)) & (sat >= 100) & (value >= 200)
        bright = warm | highlights[lo:hi, left:right]
        # A few pixels at the rim of another lens are not a second lit lamp.
        seen.append(np.count_nonzero(bright) >= max(10, 0.08 * dx * dy))
    return seen


def lamps(bgr):
    """Report the lit lenses. Green is permissive only with both upper lamps off.

    A frame of None, which the stubs in the tests pass, reads as nothing lit
    rather than raising, so a run without a camera simply never sees a signal.
    """
    blank = dict(red=False, amber=False, green=False)
    if bgr is None:
        return blank
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError('BGR uint8 프레임이 필요하다')
    top = bgr[:bgr.shape[0] // 3]
    hsv = cv2.cvtColor(cv2.GaussianBlur(top, (3, 3), .55), cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, *RED) | cv2.inRange(hsv, *RED_WRAP)
    green = cv2.inRange(hsv, *GREEN)
    highlights = cv2.inRange(hsv, *HIGHLIGHT) > 0
    candidates = _main_lenses(_lens_boxes(green, highlights))
    if not candidates:
        blank['red'] = any(_dark_housing(top[y + dy:y + 2 * dy, x:x + dx])
                           for x, y, dx, dy in _lens_boxes(red))
        return blank

    for box in candidates:
        x, y, dx, dy = box
        red_on, amber_on = _upper_lamps(hsv, highlights, box)
        blank['red'] |= red_on
        blank['amber'] |= amber_on
        if _dark_housing(top[max(0, y - dy):y, x:x + dx]):
            blank['green'] = True
    blank['green'] &= not (blank['red'] or blank['amber'])
    return blank


class SignalWatch:
    """Hold the car until the light turns green.

    Green has to hold for `confirm_frames` in a row. One frame is not enough:
    a green cone that happens to sit in front of a dark background can pass
    the housing test for a frame as the car settles, and starting early is a
    disqualification rather than a slow lap.
    """

    def __init__(self, *, confirm_frames=4):
        self.confirm_frames = confirm_frames
        self.run = 0
        self.state = 'waiting'
        self.saw_red = False

    @property
    def go(self):
        return self.state == 'go'

    def update(self, bgr):
        """One frame. Returns True once the light has said go."""
        if self.go:
            return True
        seen = lamps(bgr)
        self.saw_red = self.saw_red or seen['red']
        self.run = self.run + 1 if seen['green'] else 0
        if self.run >= self.confirm_frames:
            self.state = 'go'
        return self.go

    def report(self):
        return (f'signal: {self.state}, 초록 {self.run}프레임 연속'
                + (', 빨강 본 적 있음' if self.saw_red else ''))
