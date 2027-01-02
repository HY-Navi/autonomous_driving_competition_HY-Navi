"""Lane perception: paint mask, bird's eye view, lane lines, centre target point.

Neither MuJoCo nor ROS appears here. The camera is described by plain numbers and
the input is one BGR frame, so the same code runs on simulator frames now and on
the car's camera topic later. Lengths are metres, angles radians, + is to the left.

Reference: Aninnom/ERICAR ericar_driver/lane_vision.py, which traces back to the
ORDA mentoring answer.py. The pipeline shape is theirs; the geometry, the paint
colours and the lane widths are this track's.
"""
import math
from itertools import combinations

import cv2
import numpy as np


# The track paints white lines on a dark mat, with a yellow dashed centre in one
# section. Thresholds are HSV; the simulator renders paint close to pure white.
# Painted white is a saturated 255 in V; the mat it is painted on is not.
# Measured on the 2026-12-31 drive, where the old floor of 150 let the mat and
# the hall floor past as paint and the grid filled with a blob the sliding
# windows then fitted. By band, the share of pixels the mask took at 150:
#
#     frame 020   hall floor 34.5%   far mat 23.5%   near mat 9.4%
#     frame 052   hall floor 40.9%   far mat 46.2%   near mat 8.5%
#
# The mat reads V 113 to 119 near the car and brightens to 136 to 148 at the
# far end of the grid, which is why the far half went solid. The paint is 255
# throughout. Raising the floor to 200 took the far mat from 34.4% to 3.3% and
# the grid from 22622 px to 4503, against the 5600 two 0.035 m lines should make.
#
# That was the whole of the false finish: the stop line watcher counts
# crossings in this grid, and on a grid that is a third blob it found a
# checkerboard 6.79 m into a 19.3 m lap and stopped the car. The two frames
# the approach fired on read `right` at +0.22 and +0.18 before and
# `leftright` at -0.16 and -0.11 after.
#
# But 200 was only right for the light it was measured in, and the finals hall
# is not this one. `paint_masks` sets the floor from each frame instead and
# keeps these two as its bounds: WHITE[0][2] is where it may not go below.
WHITE = (np.array([0, 0, 150]), np.array([180, 70, 255]))
WHITE_KEEP = 4.0        # per cent of the frame the white mask aims to take
WHITE_FLOOR = 150       # V the per-frame floor never goes below: bare mat tops out at 148
YELLOW = (np.array([18, 90, 90]), np.array([38, 255, 255]))


class Camera:
    """Pinhole camera fixed to the car, looking forward and tilted down.

    forward, above_ground: lens position in metres, measured from base_link (the
    midpoint of the two axles) and from the ground.
    pitch: downward tilt in radians, so the optical axis points below horizontal.
    fovy: vertical field of view in radians. MuJoCo stores exactly this.
    size: (width, height) of the frames this camera produces, in pixels.
    """

    def __init__(self, forward, above_ground, pitch, fovy, size):
        self.forward, self.above_ground, self.pitch = forward, above_ground, pitch
        self.fovy, self.size = fovy, size
        # Square pixels, so one focal length serves both axes.
        self.focal = size[1] / 2 / math.tan(fovy / 2)

    def ground_limit(self):
        """Closest ground distance ahead of base_link that the frame can show.

        The bottom row looks down at pitch + fovy/2; anything nearer falls below
        the frame. Worth checking before choosing a lookahead the camera cannot see.
        """
        below = self.pitch + self.fovy / 2
        return self.forward + self.above_ground / math.tan(below)

    def project(self, forward, left):
        """Ground points (metres ahead of and left of base_link) to pixel columns/rows.

        Returns (x, y) float arrays plus a mask of the points that land in frame.
        Points at or behind the horizon get a False mask entry.
        """
        width, height = self.size
        dx = forward - self.forward
        depth = math.cos(self.pitch) * dx + math.sin(self.pitch) * self.above_ground
        up = math.sin(self.pitch) * dx - math.cos(self.pitch) * self.above_ground
        safe = np.maximum(depth, 1e-3)
        x = (width - 1) / 2 - self.focal * left / safe
        y = (height - 1) / 2 - self.focal * up / safe
        inside = (depth > 0) & (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
        return x, y, inside


class BirdsEye:
    """Resample a camera frame onto a fixed metric grid of the ground.

    Rows run from `far` at the top to `near` at the bottom, columns span
    `view_width` centred on base_link, so one pixel is a constant number of
    metres and a lane keeps its width wherever it appears.

    `far` is 1.60 m because that is as far as this lens is worth reading. Counting
    the image rows that actually cover each 20 cm band of ground, from a straight,
    car on the lane centre:

        0.6-0.8 m   86 rows,  2.3 mm of ground per row
        1.4-1.6 m   13 rows, 15.4 mm
        1.6-1.8 m    9 rows, 22.2 mm
        2.2-2.4 m    6 rows, 33.3 mm

    The grid runs at 381 rows per metre, so a band at 2.2 m asks 76 grid rows of
    6 real ones: that is interpolation, not sight. Pushing far to 2.00 m turned a
    completed lap into a failure at 8.1 m. The lens sits 0.23 m up with 10.6 deg
    of downtilt, which is what compresses distance into so few rows; raising or
    tilting the camera is the only way to see further, not a larger grid.

    Measured on this track, 1.20 m wide beat 2.00 m in a closed-loop lap (103 mm
    worst offset against 651 mm): the wider window pulls in paint from the next
    straight once the car is in a corner and the search starts on the wrong line.
    Dropping `far` from 1.60 to 1.30 was worse again, so the long rows earn their
    keep even though the lens barely resolves them.

    `near` was 0.55 for as long as the URDF carried the CAD camera tilt of 10.58
    degrees, which could not show ground closer than 0.523 m: 0.55 sat right on
    that edge, not because the near rows were unwanted. The measured mount is
    27.16 degrees down and reaches 0.40 m, so 0.45 is now available with more
    headroom than 0.55 ever had. Those extra rows are what lets the car find the
    lane again from a large lateral offset: with 0.55 the 'same lane' avoidance
    layout went blind at the end of the bay and never recovered, straying 1.573 m
    outside the loop, while 0.45 completes it and widens the tightest pass from
    0.246 to 0.274 m. Check Camera.ground_limit() before lowering it further.
    """

    def __init__(self, camera, *, near=0.45, far=1.60, view_width=1.20,
                 width_px=240, height_px=400):
        self.camera = camera
        self.near, self.far, self.view_width = near, far, view_width
        self.width_px, self.height_px = width_px, height_px
        self.scale = width_px / view_width              # pixels per metre across
        self.row_m = (far - near) / (height_px - 1)     # metres per row down
        rows, cols = np.indices((height_px, width_px), dtype=np.float32)
        forward = far - rows / (height_px - 1) * (far - near)
        left = (0.5 - cols / (width_px - 1)) * view_width
        x, y, inside = camera.project(forward, left)
        # Send out-of-frame cells to -1 so remap fills them with the border value.
        self.map_x = np.where(inside, x, -1).astype(np.float32)
        self.map_y = np.where(inside, y, -1).astype(np.float32)
        self.inside = inside

    def forward_at(self, row):
        """Metres ahead of base_link for a grid row."""
        return self.far - row / (self.height_px - 1) * (self.far - self.near)

    def row_at(self, forward):
        """Grid row for a distance ahead of base_link."""
        return (self.far - forward) / (self.far - self.near) * (self.height_px - 1)

    def left_at(self, col):
        """Metres left of base_link for a grid column."""
        return (0.5 - col / (self.width_px - 1)) * self.view_width

    def warp(self, image):
        """Resample one frame or mask onto the grid."""
        return cv2.remap(image, self.map_x, self.map_y, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT)


def paint_masks(bgr):
    """Split a BGR frame into white and yellow paint masks.

    The white floor follows the frame rather than sitting at a number measured
    in one hall's light. Paint is saturated: V 255 pixels are a steady 6.3% of
    the frame on the drive and 7.0% on the push, so the brightest WHITE_KEEP
    percent is the paint and nothing else, whatever the exposure. WHITE_FLOOR
    holds it above bare mat, which reads 113 near the car and 148 at the far end
    of the grid.

    Measured on 48 drive frames and 191 push frames, with the light scaled to
    stand in for a hall lit differently, by how often a lane is found at all
    and how near the two lines sit to the 73 px a 0.365 m lane is in the grid:

                            x0.6                x1.0                x1.5
        fixed 200      0% valid    -       96% valid  1.6   100% valid 14.2
        this mask     96% valid  1.1       96% valid  1.1    94% valid  2.0

    A fixed floor is blind a fifth of the way down and takes in mat and hall
    floor a half up, where the grid went from 4448 px to 51049 against the
    5600 two 0.035 m lines should make. This one holds 1710 to 6952.

    The 2026-12-31 105 run is what this costs on the track. The car ran wide in
    the first corner at 0.8886 m/s, three and a half times the 0.2563 m/s of
    byte 98, and reached the edge of the mat. The hall floor beyond it filled
    the grid to 30720 px, a third of the whole grid, the windows fitted that
    blob and named it `right` at +0.159, and the wheel went to 50 of 45..135.
    The same frame through this mask gives 1578 px and no line at all, which is
    the honest answer: by then there was no lane in view to find.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return white_paint(hsv), cv2.inRange(hsv, *YELLOW)


def white_paint(hsv):
    floor = max(np.percentile(hsv[:, :, 2], 100 - WHITE_KEEP), WHITE_FLOOR)
    low = WHITE[0].copy()
    low[2] = floor
    return cv2.inRange(hsv, low, WHITE[1])


class LaneFinder:
    """Grid of paint to one pure pursuit target point on the lane centre.

    `pursuit_distance` was swept in a closed-loop run, worst offset from the lane
    centre over 900 frames, with the corner hold of src.control.pursuit in place:

        0.60  1361 mm   0.76   361 mm   0.80   133 mm
        0.70   376 mm   0.77    99 mm   0.85   156 mm
        0.75   369 mm   0.78    97 mm   0.90   245 mm

    Short lookaheads lose because the lens cannot see inside 0.655 m of the rear
    axle, so the target has to be extrapolated. Note the step between 0.76 and
    0.77, not a smooth optimum: below it the car leaves the first corner too wide
    to find the lane again on the next straight, and everything after is lost. So
    err high rather than low, since 0.78 upwards decays gently while 0.02 m lower
    falls off a cliff.

    The two lines sit `lane_width` apart centre to centre: sim/track/build.py
    makes that LINE + BLACK = 0.365 m, and the grid measures 0.366 m. The corner
    arcs are concentric (outer 1.105 m, lane centre 0.905 m), so unlike the track
    ERICAR drove, this lane keeps one width and needs no widening by curvature.

    The target is reported from the rear axle, not from base_link, because that
    is the point a front-steered car turns about. `reference_behind` is how far
    the rear axle sits behind the grid origin.
    """

    def __init__(self, bev, *, lane_width=0.365, windows=12, margin=0.09,
                 minimum_pixels=25, pursuit_distance=0.78, reference_behind=0.135,
                 refit_tolerance=0.02, smoothing=0.55, extrapolate=0.25,
                 max_curvature=5.0, lookahead_gain=1.80, lookahead_max=0.90,
                 lookahead_smoothing=0.08, forget_after=15,
                 divider_width=0.015, name_drift=0.02, check_boundaries=False,
                 divider_by_shape=False):
        self.bev, self.lane_width = bev, lane_width
        self.windows, self.margin = windows, margin
        self.minimum_pixels, self.refit_tolerance = minimum_pixels, refit_tolerance
        self.pursuit_distance, self.reference_behind = pursuit_distance, reference_behind
        self.pursuit_floor = pursuit_distance   # follow_speed never goes below it
        self.forget_after = forget_after        # blind frames before the name memory goes
        self.smoothing, self.extrapolate = smoothing, extrapolate
        self.max_curvature = max_curvature
        self.lookahead_gain, self.lookahead_max = lookahead_gain, lookahead_max
        self.lookahead_smoothing = lookahead_smoothing
        # Paint is 0.035 m wide in the grid, measured on both lines of three real
        # frames on 2026-12-31, the same in all of them. What the orange cones
        # beside the start line left in the yellow mask was 0.005 m: 144 lone
        # pixels scattered over 216 rows, speckle off their edges rather than a
        # line. It passed the count and the length gate, a parabola went through
        # it, and 97% of the white paint was erased as "past the divider" - the
        # car saw no lane at all, dropped to the lost speed, which is 0.84 above
        # the deadband and cannot move it, and gave up where it stood.
        self.divider_width = divider_width
        self.name_drift = name_drift   # metres the lone line name memory may move per frame
        self.previous_centre = None   # grid column, seeds the next search
        self.named_centre = None      # grid column, names a lone line
        self.blind = 0                # frames in a row with no fit at all
        self.divider = False          # yellow centre line in view this frame
        self.expected_offset = 0.0    # metres right of the lane centre the car is held at
        self.last_lone_line = None    # name, curve, observed span, and corner continuity
        self.check_boundaries = check_boundaries
        self.divider_by_shape = divider_by_shape
        self.tracked_boundaries = {}

    def find_starts(self, grid):
        """Columns to start the lowest window on, from a histogram of the near rows."""
        band = grid[int(self.bev.height_px * 0.72):]
        histogram = band.sum(axis=0) / 255.0
        middle = self.previous_centre if self.previous_centre is not None else self.bev.width_px / 2
        middle = int(np.clip(middle, 1, self.bev.width_px - 1))
        starts = {}
        for side, columns in (('left', np.arange(middle)), ('right', np.arange(middle, self.bev.width_px))):
            if len(columns) and histogram[columns].max() >= 2:
                starts[side] = int(columns[histogram[columns].argmax()])
        return starts

    def sliding_window(self, rows, cols, start, side, boxes):
        """Walk windows up the grid collecting paint, carrying the last shift along.

        Carrying the shift is what lets the window stay on a line that curves away;
        without it the window falls off the line a third of the way up a corner.
        """
        margin = self.margin * self.bev.scale
        picked, last, missing, x = [], None, 0, float(start)
        height = self.bev.height_px
        for i in range(self.windows):
            low, high = height - (i + 1) * height // self.windows, height - i * height // self.windows
            boxes.append(dict(side=side, x0=x - margin, x1=x + margin, y0=low, y1=high))
            inside = np.flatnonzero((rows >= low) & (rows < high) & (np.abs(cols - x) < margin))
            if len(inside) >= self.minimum_pixels:
                mean = float(cols[inside].mean())
                x = mean + (0.0 if last is None else float(np.clip(mean - last, -margin, margin)))
                last, missing = mean, 0
                picked.extend(inside.tolist())
            elif picked:
                missing += 1
                if missing > 1:
                    break
        return picked

    def label_lines(self, fits, spans, counts):
        """Drop a line that was found twice, then name what is left by where it sits.

        Once the lane curves out of the histogram band both searches can walk onto
        the same painted line. Averaging the two centre estimates that come out of
        that puts the target half a lane off, which steers the wrong way into a
        corner, so the duplicate has to go before anything else uses the fits.

        The side a line was searched from is only a guess. With both lines the
        near ends decide; with one, see `name_single`.
        """
        if not fits:
            return fits, spans
        near = {s: float(np.polyval(fits[s], spans[s][1])) for s in fits}
        if len(fits) == 2 and abs(near['left'] - near['right']) < 0.6 * self.lane_width * self.bev.scale:
            keep = max(fits, key=lambda s: counts[s])
            fits, spans, near = {keep: fits[keep]}, {keep: spans[keep]}, {keep: near[keep]}
        if len(fits) == 1:
            side = next(iter(fits))
            name = self.name_single(fits[side])
            return {name: fits[side]}, {name: spans[side]}
        if near['left'] > near['right']:              # searches crossed over
            fits = dict(left=fits['right'], right=fits['left'])
            spans = dict(left=spans['right'], right=spans['left'])
        return fits, spans

    def continuing_corner_line(self, fit, span):
        """Keep the name of a curved boundary that matches the last observation."""
        if self.last_lone_line is None or self.divider or self.expected_offset:
            return None
        name, previous, previous_span, was_corner = self.last_lone_line
        if not was_corner:
            return None
        if self.boundary_matches(fit, span, previous, previous_span):
            return name
        return None

    def boundary_matches(self, fit, span, previous, previous_span, *, tracking=False):
        low = max(span[0], previous_span[0])
        high = min(span[1], previous_span[1])
        if high - low < (0.12 if tracking else 0.16) * self.bev.height_px:
            return False
        rows = np.linspace(low, high, 5)
        difference = np.abs(np.polyval(fit - previous, rows))
        # The boundary can shift quickly as the camera rotates through a corner.
        # For tracking, allow that displacement only if the tangents also agree.
        if difference.max() > (0.15 if tracking else self.margin) * self.bev.scale:
            return False
        if not tracking:
            return True
        scale = self.bev.scale * self.bev.row_m
        angle = np.arctan(np.polyval(np.polyder(fit), rows) / scale)
        previous_angle = np.arctan(np.polyval(np.polyder(previous), rows) / scale)
        return bool(np.median(np.abs(angle - previous_angle)) <= math.radians(20))

    def compatible_boundaries(self, fits, spans):
        """Require a measured lane-width gap and similar directions over shared paint."""
        low = max(span[0] for span in spans.values())
        high = min(span[1] for span in spans.values())
        if high - low < 0.16 * self.bev.height_px:
            return False
        rows = np.linspace(low, high, 5)
        left, right = fits['left'], fits['right']
        scale = self.bev.scale
        left_slope, right_slope = (
            np.polyval(np.polyder(fit), rows) / (scale * self.bev.row_m)
            for fit in (left, right))
        angle = np.abs(np.arctan(left_slope) - np.arctan(right_slope))
        width = (np.polyval(right - left, rows) / scale
                 / np.hypot(1, (left_slope + right_slope) / 2))
        return bool(np.median(np.abs(width - self.lane_width)) <= 0.12
                    and np.median(angle) <= math.radians(25))

    def checked_boundaries(self, fits, spans):
        """Keep tracked boundaries through misses and verify any proposed partner."""
        matched = {}
        for side, (previous, previous_span) in self.tracked_boundaries.items():
            for candidate, fit in fits.items():
                if candidate not in matched.values() and self.boundary_matches(
                        fit, spans[candidate], previous, previous_span, tracking=True):
                    matched[side] = candidate
                    break
        confirmed = bool(matched)
        if len(fits) == 2 and self.compatible_boundaries(fits, spans):
            # A credible pair can add the other boundary, provided it agrees
            # with the identities that carried forward from earlier frames.
            if not self.tracked_boundaries or (
                    confirmed and all(side == candidate for side, candidate in matched.items())):
                return fits, spans, confirmed
        if not self.tracked_boundaries and len(fits) == 1:
            return fits, spans, False
        return ({side: fits[candidate] for side, candidate in matched.items()},
                {side: spans[candidate] for side, candidate in matched.items()},
                confirmed)

    def tracked_fragments(self, fragments):
        """Update an existing curve from short paint without fitting new curvature."""
        fits, spans = {}, {}
        for side, (previous, previous_span) in self.tracked_boundaries.items():
            best = None
            for y, x in fragments:
                overlap = (y >= previous_span[0]) & (y <= previous_span[1])
                if np.count_nonzero(overlap) < 3 * self.minimum_pixels:
                    continue
                y, x = y[overlap], x[overlap]
                if np.ptp(y) < 0.07 * self.bev.height_px:
                    continue
                residual = x - np.polyval(previous, y)
                close = np.abs(residual) <= self.margin * self.bev.scale
                if close.sum() < 3 * self.minimum_pixels or close.mean() < 0.75:
                    continue
                y, residual = y[close], residual[close]
                if np.ptp(y) < 0.07 * self.bev.height_px:
                    continue
                correction = np.polyfit(y, residual, 1)
                if np.max(np.abs(np.polyval(correction, previous_span))) > self.margin * self.bev.scale:
                    continue
                scale = self.bev.scale * self.bev.row_m
                slope = np.polyval(np.polyder(previous), y) / scale
                angle = np.arctan(slope + correction[0] / scale) - np.arctan(slope)
                if np.median(np.abs(angle)) > math.radians(15):
                    continue
                if best is None or len(y) > best[0]:
                    fit = previous + np.r_[0.0, correction]
                    best = len(y), fit, (float(y.min()), float(y.max()))
            if best is not None:
                _, fits[side], spans[side] = best
        return fits, spans

    def name_single(self, fit):
        """Name the only line in sight so that the lane centre stays continuous.

        Naming it by which side of the car it sits on flips the moment the line
        crosses the car's centreline, and in a corner it does. Measured on the top
        left corner at 19 rad/s, the name went from right to left in one frame,
        the reported error jumped +311 mm to -148 mm, the wheel unwound from 0.284
        to 0.051 rad and the car took the rest of the corner at full speed, which
        is the swing out onto the left straight.

        A lane centre cannot move half a lane width in a thirtieth of a second, so
        the name that keeps it where it was is the right one. With nothing yet
        remembered the old rule stands, and when both lines come back into view
        `label_lines` names them by position and corrects the memory.

        For a new or unmatched line, the centre memory can keep a name the
        position makes implausible. A line more
        than half a lane from where the lane centre should be cannot be the line
        on the far side of that centre: calling it that puts the centre a whole
        lane away, with the car outside the lane entirely. On the 2026-12-31
        drive 10 of the 28 lone line frames carried such a name, and on the push
        6 of 60; the car read `right` at +0.22 to +0.38 for 266 of 800 rows while
        the line it could see was to its left. Position settles those and centre
        memory settles ambiguous positions. In a corner, find can keep
        the previous name when the observed curve itself matches.

        Measured on both sets, naming only:

                            impossible names   |error| > 0.2 m
            memory alone      10/28 · 6/60      22/48 · 30/191
            with position      0/28 · 0/60      12/48 · 24/191

        Lines found, lines paired and the spacing of the pairs do not move at
        all: this renames, it does not re-detect.

        `expected_offset` is what keeps this honest while the car is off the
        centre on purpose. Measured against the car's own centreline instead,
        the rule fires during a lane change, where the car sits between lanes by
        design, and `test_the_same_two_cars_with_the_lanes_swapped` fails.
        """
        row = self.bev.height_px * 0.8
        at = float(np.polyval(fit, row))
        half = self.lane_width / 2 * self.bev.scale
        middle = (self.bev.width_px - 1) / 2 - self.expected_offset * self.bev.scale
        if at < middle - half:
            return 'left'
        if at > middle + half:
            return 'right'
        if self.named_centre is None:
            return 'left' if at < middle else 'right'
        return min((('left', at + half), ('right', at - half)),
                   key=lambda guess: abs(guess[1] - self.named_centre))[0]

    def centre_points(self, side, fit, span):
        """Points on the lane centre, offset inward from one fitted line.

        Walking the normal inward from a single line keeps a target even when the
        other line is missing, which is most of a corner.
        """
        bev = self.bev
        rows = np.arange(span[0], span[1] + 1, 3.0)
        if len(rows) < 3:
            return None
        cols = np.polyval(fit, rows)
        slope = np.polyval(np.polyder(fit), rows)
        forward = np.array([bev.forward_at(r) for r in rows])
        left = np.array([bev.left_at(c) for c in cols])
        # Travel direction along the line, in metres: up one row is row_m forward.
        tf, tl = np.full_like(rows, bev.row_m), slope / bev.scale
        norm = np.hypot(tf, tl)
        tf, tl = tf / norm, tl / norm
        # Inward is to the right of travel for the left line, to the left for the right one.
        nf, nl = (tl, -tf) if side == 'left' else (-tl, tf)
        half = self.lane_width / 2
        return forward + half * nf, left + half * nl

    def target(self, centres):
        """The centre-line point `pursuit_distance` from the rear axle.

        The centre points are fitted as lateral(ahead) in metres and the chord is
        solved on that curve, so the target may sit nearer than the nearest point
        the camera saw. That matters on this track: the lens cannot see inside
        0.655 m of the rear axle, while the corner radius is only 0.905 m, and a
        lookahead that large makes pure pursuit cut the corner. Extrapolation is
        capped at `extrapolate` metres so a bad fit cannot invent a far-off target.
        """
        forward, left = centres
        ahead = forward + self.reference_behind
        usable = ahead > 0.05
        if usable.sum() < 3:
            return None
        ahead, left = ahead[usable], left[usable]
        curve = np.polyfit(ahead, left, 2)
        floor = max(0.1, ahead.min() - self.extrapolate)
        samples = np.linspace(floor, max(ahead.max(), floor + 0.05), 400)
        chord = np.hypot(samples, np.polyval(curve, samples))
        i = int(np.argmin(np.abs(chord - self.pursuit_distance)))
        # Refuse a target the curve never actually reaches near the wanted chord.
        if abs(chord[i] - self.pursuit_distance) > 0.12:
            return None
        return float(samples[i]), float(np.polyval(curve, samples[i]))

    def expect_offset(self, shift):
        """Where the lane centre should sit, before find(), once a frame.

        `shift` is the offset the follower is holding, in the units and sign of
        lane['error']: positive holds the car to the right of the lane centre,
        so the centre itself sits that far to the car's left. A plain lap leaves
        it at zero; the lane change and the cone run set it while they take the
        car off the centre on purpose, and `name_single` needs to know, or it
        would rule out the very names a lane change makes true.
        """
        self.expected_offset = float(shift)

    def follow_speed(self, velocity):
        """Grow the lookahead with speed, before find(), once a frame.

        Pure pursuit needs the target further out as the car goes faster, or it
        aims at a point it has nearly reached. `pursuit_distance` alone capped the
        lap at 8 rad/s at the wheels; scaled this way the car completes a lap at
        11, which is 0.314 m/s against 0.226 m/s, and 11.5 fails.

        The gain is not simply `pursuit_distance` over the speed it was tuned at,
        which would be 2.44. That value tracked well enough through a corner but
        left the lookahead long on the straights, where the car converges back to
        the centre, and the return was too slow to finish inside the 1.97 m side
        straights: the car came out of a corner 168 mm wide, overshot to 79 mm
        inside, and met the next corner still leaning in. Measured over a lap,
        worst distance from the lane centre by gain: 2.44 gave 168 mm, 2.20 gave
        143, 2.00 gave 126, 1.90 gave 89, 1.80 gave 79, 1.60 gave 112. Shortening
        it is also what let the speed rise: at 2.44 the car lapped at 12 rad/s at
        the wheels, at 1.80 it laps at 19, which is 0.526 m/s against 0.332.

        `lookahead_max` is what lets the car take a corner without slowing at all.
        A pure pursuit target 1.40 m away on a 0.905 m radius corner sits about
        101 degrees round it, past the exit, so the geometry asks for almost no
        steering and the car runs straight on: at full speed with the corner
        slowdown switched off it left the lane after 4.6 m. Capping the lookahead
        fixes it, and the useful range is broad. Worst distance from the lane
        centre over a flat out lap:

            0.78  328 mm, off the lane    0.95   83 mm
            0.85   96 mm                  1.05  109 mm
            0.90   75 mm                  1.40  off the lane at 4.6 m

        0.78 is the floor, where the lookahead no longer grows at all, and that
        is too short to hold the straights: it finished the lap but with 22
        frames of every wheel outside the lane, which is a failure.

        It is smoothed because following the measured speed directly
        swung the lookahead 0.78 to 1.06 and back through one corner, and the
        target jumped with it: the reported error went +0.49 to +0.14 in four
        frames, which the jump guard then had to absorb.
        """
        want = min(self.lookahead_max, max(self.pursuit_floor, self.lookahead_gain * velocity))
        self.pursuit_distance += self.lookahead_smoothing * (want - self.pursuit_distance)
        return self.pursuit_distance

    def on_yellow(self, fit, span, yellow, reach=4):
        """Share of a fit's length that runs over yellow paint."""
        rows = np.arange(int(span[0]), int(span[1]) + 1)
        cols = np.clip(np.round(np.polyval(fit, rows)).astype(int), 0, self.bev.width_px - 1)
        hits = 0
        for row, col in zip(rows, cols):
            lo, hi = max(0, col - reach), min(self.bev.width_px, col + reach + 1)
            hits += yellow[row, lo:hi].any()
        return hits / max(1, len(rows))

    def name_by_yellow(self, fits, spans, yellow):
        """Force the yellow divider to be the right line, whatever side it is on.

        Position alone names the lines, and in the bottom left corner the loop's
        white line falls away to the edge of the view while the yellow divider
        sits left of the car. Named 'left', the divider puts the centre half a
        lane further right, which is the middle of the passing bay, and the car
        changed lane every time it came out of that corner. The divider is the
        outer edge of the loop lane by construction, so it is always the right
        line and the lane is always inside it.
        """
        if not fits or not yellow.any():
            return fits, spans
        painted = {s: self.on_yellow(fits[s], spans[s], yellow) for s in fits}
        divider = max(painted, key=painted.get)
        if painted[divider] < 0.5 or divider == 'right':
            return fits, spans
        other = next((s for s in fits if s != divider), None)
        if other is not None and painted[other] >= 0.5:
            return fits, spans                      # both on yellow, trust position
        named = {'right': fits[divider]}, {'right': spans[divider]}
        if other is not None:
            named[0]['left'], named[1]['left'] = fits[other], spans[other]
        return named

    def row_width(self, grid):
        """Mean paint per occupied row, in metres: how wide the thing is."""
        counts = (grid > 0).sum(axis=1)
        counts = counts[counts > 0]
        return float(counts.mean()) / self.bev.scale if len(counts) else 0.0

    def dashed_divider(self, bright):
        """Find repeated, aligned short paint strips without using their hue."""
        _, labels, stats, centres = cv2.connectedComponentsWithStats(bright)
        units = np.array([1 / self.bev.scale, self.bev.row_m])
        ids = [i for i, (_, _, width, height, area) in enumerate(stats) if i
               and area >= 24 and 0.035 <= np.hypot(*(units * [width, height])) <= 0.23]
        # In a cluttered frame, leave the divider unconfirmed and bound the
        # number of strip combinations searched in a control tick.
        if not 3 <= len(ids) <= 32:
            return np.zeros_like(bright)
        points = centres[ids] * units
        best = []
        for a, b, c in combinations(np.argsort(points[:, 1]), 3):
            axis = points[c] - points[a]
            length = np.linalg.norm(axis)
            if not 0.23 <= length <= 0.64 or axis[1] < 0.40 * length:
                continue
            along = axis / length
            normal = np.array([-along[1], along[0]])
            offsets = points - points[a]
            pitch = length / 2
            if (abs(offsets[b] @ along - pitch) > 0.035
                    or abs(offsets[b] @ normal) > 0.020):
                continue
            progress = offsets @ along
            aligned = ((np.abs(offsets @ normal) <= 0.020)
                       & (np.abs(progress - np.round(progress / pitch) * pitch) <= 0.035))
            found = []
            for index in np.flatnonzero(aligned):
                label = ids[index]
                x, y, w, h, _ = stats[label]
                rows, cols = np.where(labels[y:y+h, x:x+w] == label)
                pixels = np.column_stack((cols, rows)) * units
                width = np.ptp(pixels @ normal)
                span = np.ptp(pixels @ along)
                if 0.012 <= width <= 0.068 and 0.032 <= span <= min(0.20, pitch - 0.018):
                    found.append(label)
            if len(found) > len(best) and self.divider_has_edge(
                    bright, points[a], points[c], normal, units):
                best = found
        if len(best) < 3:
            return np.zeros_like(bright)
        return np.isin(labels, best).astype(np.uint8) * 255

    def divider_has_edge(self, bright, first, last, normal, units):
        """Confirm continuous paint at a lane-width offset on at least one side."""
        samples = np.linspace(first, last, 24)
        reach = max(1, round(0.04 * self.bev.scale))
        for offset in (-0.11, -0.055, 0.0, 0.055, 0.11):
            for side in (-1, 1):
                edge = samples + side * (self.lane_width + offset) * normal
                cols, rows = np.rint(edge / units).astype(int).T
                inside = ((cols >= 0) & (cols < self.bev.width_px)
                          & (rows >= 0) & (rows < self.bev.height_px))
                hits = sum(bright[y, max(0, x-reach):x+reach+1].any()
                           for x, y in zip(cols[inside], rows[inside]))
                if hits >= 18:
                    return True
        return False

    def keep_inside_yellow(self, white, yellow):
        """Join the two paint grids, dropping everything beyond the yellow line.

        The bottom of this track is two lanes wide: the loop lane, then a yellow
        dashed divider, then a passing bay. Both lanes are a white line and a
        yellow line 0.365 m apart, so paint alone cannot tell them apart, and the
        car drove the length of the bottom straight in the bay, dead centre at
        y = -2.08, until the bay ended at x = 2.605 and the lane vanished.

        The yellow line is the one rule that separates them: it is the outer edge
        of the loop lane and must stay on the right. Erasing the paint past it
        leaves the bay invisible, and if the car is already in the bay the loop
        lane is the only thing left to steer back to. Columns grow to the right.
        """
        both = cv2.bitwise_or(white, yellow)
        spots = yellow.nonzero()
        if (len(spots[0]) < 60 or np.ptp(spots[0]) < 0.25 * self.bev.height_px
                or self.row_width(yellow) < self.divider_width):
            self.divider = False
            return both                              # no divider in sight
        # The divider is painted on the bottom straight and nowhere else, so
        # seeing it is how the car knows it is in the two lane section. That is
        # a perceptual gate: it works whatever the hall's layout turns out to be.
        edge = np.polyval(np.polyfit(*spots, 2), np.arange(self.bev.height_px))
        keep = np.arange(self.bev.width_px)[None, :] <= (edge + self.margin * self.bev.scale / 3)[:, None]
        # How much white this erases is deliberately not checked. With the car
        # already out in the bay the divider is to its left and almost every
        # white pixel goes, which is the whole point: what is left is the loop
        # lane to steer back to. A guard on that read as sensible and took the
        # lane change away in the simulator, 1 of 2 changes made.
        self.divider = True
        return both * keep.astype(np.uint8)

    def crossings(self, grid, fits, *, share=0.5, min_fill=0.30, min_rows=4):
        """Paint laid across the lane, which is what the finish markings are.

        The two lane lines run up the sides of the grid and nothing else fills the
        middle, so a band of paint there is a marking painted across the lane. How
        much of the lane it fills says which one it is. Measured on this track,
        approaching the finish on the top straight:

            white stop line   fills 1.00 of the lane, 13 rows (35 mm)
            checkerboard      fills 0.50, because it alternates by row

        The window follows the lane centre taken from `fits` rather than the middle
        of the grid: the car can sit 140 mm off centre, which is further than half
        the window, and a window pinned to the grid would then read a lane line as
        a marking.

        Returns one dict per band, nearest first: `forward` to its middle in metres
        from base_link, `fill` at its strongest row, and `length` in metres.
        """
        if not fits:
            return []
        bev = self.bev
        rows = np.arange(bev.height_px)
        half = self.lane_width * bev.scale / 2
        if 'left' in fits and 'right' in fits:
            centre = (np.polyval(fits['left'], rows) + np.polyval(fits['right'], rows)) / 2
        elif 'left' in fits:
            centre = np.polyval(fits['left'], rows) + half
        else:
            centre = np.polyval(fits['right'], rows) - half
        reach = max(1, int(share * half))
        columns = np.clip(np.round(centre)[:, None] + np.arange(-reach, reach + 1)[None, :],
                          0, bev.width_px - 1).astype(int)
        fill = grid[rows[:, None], columns].mean(axis=1) / 255.0
        painted = fill >= min_fill
        found, start = [], None
        for row in range(bev.height_px + 1):
            if row < bev.height_px and painted[row]:
                start = row if start is None else start
                continue
            if start is not None:
                if row - start >= min_rows:
                    found.append(dict(
                        forward=float(bev.forward_at((start + row - 1) / 2)),
                        fill=float(fill[start:row].max()),
                        length=float((row - start) * (bev.far - bev.near)
                                     / (bev.height_px - 1))))
                start = None
        return sorted(found, key=lambda band: band['forward'])

    def find(self, bgr):
        """One frame to a lane result. `forward` and `error` are from the rear axle."""
        bev = self.bev
        if self.divider_by_shape:
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            white = white_paint(hsv)
            bright = bev.warp(cv2.inRange(hsv[:, :, 2], 185, 255))
            divider = self.dashed_divider(bright)
        else:
            white, yellow = paint_masks(bgr)
            divider = bev.warp(yellow)
        grid = self.keep_inside_yellow(bev.warp(white), divider)
        rows, cols = grid.nonzero()
        result = dict(valid=False, error=0.0, forward=self.pursuit_distance, curvature=0.0,
                      grid=grid, boxes=[], fits={}, spans={}, centres={}, targets={},
                      across=0.0, heading=0.0, divider=self.divider)
        fits, spans, counts = {}, {}, {}
        fragments = []
        for side, start in self.find_starts(grid).items():
            picked = self.sliding_window(rows, cols, start, side, result['boxes'])
            if len(picked) < 3 * self.minimum_pixels:
                continue
            y, x = rows[picked], cols[picked]
            if np.ptp(y) < 0.16 * bev.height_px:      # too short a stub to trust as a curve
                if self.check_boundaries and not self.divider:
                    fragments.append((y, x))
                continue
            fit = np.polyfit(y, x, 2)
            # Drop pixels the fit disagrees with and fit again: a stop line touching
            # the lane line drags the curve sideways otherwise.
            near = np.abs(x - np.polyval(fit, y)) < self.refit_tolerance * bev.scale
            if near.sum() >= 3 * self.minimum_pixels and not near.all():
                y, x = y[near], x[near]
                fit = np.polyfit(y, x, 2)
            fits[side], spans[side] = fit, (float(y.min()), float(y.max()))
            counts[side] = len(y)
        fits, spans = self.label_lines(fits, spans, counts)
        continuing = None
        if len(fits) == 1:
            side = next(iter(fits))
            continuing = self.continuing_corner_line(fits[side], spans[side])
            if continuing is not None:
                fits, spans = {continuing: fits[side]}, {continuing: spans[side]}
        fits, spans = self.name_by_yellow(fits, spans, divider)
        if self.check_boundaries:
            checked_fits, checked_spans, confirmed = self.checked_boundaries(fits, spans)
            result['boundary_confirmed'] = confirmed
            if not self.divider:
                fits, spans = checked_fits, checked_spans
                if not fits and fragments:
                    fits, spans = self.tracked_fragments(fragments)
                    result['tracked_fragment'] = bool(fits)
        self.last_lone_line = None
        result.update(fits=fits, spans=spans)
        if not fits:
            self.previous_centre = None
            self.blind += 1
            if self.blind >= self.forget_after:
                self.named_centre = None
            return result
        self.blind = 0

        targets = {}
        for side, fit in fits.items():
            span = spans[side]
            if result.get('tracked_fragment'):
                # The fragment corrects the last observed curve. Keep that
                # curve's observed reach for pursuit, without extending it
                # from the fragment or recording it as a fresh observation.
                span = self.tracked_boundaries[side][1]
            centres = self.centre_points(side, fit, span)
            if centres is None:
                continue
            result['centres'][side] = centres
            point = self.target(centres)
            if point is not None:
                targets[side] = point
        if not targets:
            return result

        forward, error = np.mean(list(targets.values()), axis=0)
        # Remember the lane centre only with both lines; a single line gives a
        # centre guess that would pin the next search to the wrong column.
        row = bev.height_px * 0.8
        columns = [np.polyval(f, row) + (self.lane_width / 2 * bev.scale) * (1 if s == 'left' else -1)
                   for s, f in fits.items()]
        centre = float(np.mean(columns))
        if self.previous_centre is not None:
            centre = self.smoothing * centre + (1 - self.smoothing) * self.previous_centre
        self.previous_centre = centre if len(fits) == 2 else None
        self.remember_centre(centre, len(fits))
        across, heading = self.pose_in_lane(result['centres'])
        result.update(valid=True, forward=float(forward), error=float(error),
                      across=across, heading=heading,
                      fits=fits, spans=spans, targets=targets,
                      curvature=max(self.line_curvature(f, spans[s]) for s, f in fits.items()))
        # Refuse a fit the track cannot produce. The tightest painted line here is
        # the inner edge of a corner, radius 0.7225 m, and a parabola through an
        # arc reads a little higher than that, up to 3.4 measured on a real corner.
        # Anything far above is a bad fit, not a tight bend. Over the bottom two
        # lane section the finder locked onto the passing bay and reported 8.4,
        # then 19.7, which is a 5 cm radius, and the sign of the error flipped
        # with it; the car then held full lock the wrong way and left the mat.
        if result['curvature'] > self.max_curvature:
            result.update(valid=False, error=0.0, across=0.0, heading=0.0,
                          curvature=0.0)
        elif len(fits) == 1 and not self.divider and not self.expected_offset:
            side = next(iter(fits))
            # A short visible arc can fit almost straight as the car turns.
            # Keep its corner identity until the observed boundary stops matching.
            corner = continuing is not None or result['curvature'] >= 1.0
            self.last_lone_line = side, fits[side], spans[side], corner
        if self.check_boundaries and result['valid'] and not result.get('tracked_fragment'):
            self.tracked_boundaries = {side: (fit, spans[side]) for side, fit in fits.items()}
        return result

    def remember_centre(self, centre, lines):
        """Carry the memory `name_single` names a lone line against.

        It outlives `previous_centre`, which seeds the next search and a lone
        line cannot be trusted to set, because naming a lone line is exactly
        what a corner needs and exactly when both lines are gone.

        But a single line must not WRITE it freely, because the centre here was
        computed FROM the name just given: a wrong name shifts the memory half a
        lane the way the mistake went, and the next frame picks the same wrong
        name because the memory now agrees with it. Measured on the 191 hand
        pushed frames of 2026-12-31, that latched for runs of five to eight
        frames and only broke when both lines came back. Error with one line ran
        0.281 m against 0.060 m with two, on a 0.365 m lane - a whole lane out.
        Frame 169 read +0.340 and frame 170 read -0.141, half a second and about
        0.15 m of pushing apart.

        Freezing it outright is wrong too: the lane change leaves the lane on
        purpose and the centre really does move. Frozen, byte 117 went from
        rejoining 0.162 m off the loop lane to 1.565 m.

        What separates the two is speed. A wrong name moves the centre half a
        lane, 0.1825 m, in ONE frame. The manoeuvre spreads a whole lane over
        about a second, which at 30 Hz is 12 mm a frame. So a lone line carries
        the memory at a crawl it cannot jump a name with, and the first wrong
        frame leaves the memory still nearer the right name.
        """
        if lines == 2 or self.named_centre is None:
            self.named_centre = centre
            return
        step = self.name_drift * self.bev.scale
        self.named_centre += float(np.clip(centre - self.named_centre, -step, step))

    def pose_in_lane(self, centres):
        """Where the car sits in the lane and which way it points, at the car.

        `error` is the lane centre's offset at `pursuit_distance`, which is what
        the follower steers by and is not where the car is. Yawed, the two are
        a long way apart: coming off the bottom left corner the car ran 19 to 35
        degrees across the lane and `error` read +0.25 to +0.35 m with the car
        sitting on the lane centre to within 5 mm. Anything that wants the car's
        place across the lane, rather than a steering command, wants this.

        Returns (across, heading). `across` is metres, positive the same way
        `error` is, so on a straight the two agree. `heading` is radians,
        positive when the lane runs off to the car's left, which is the angle
        the car's own frame has to be turned through to line up with the lane.
        """
        nearest = None
        for forward, left in centres.values():
            if len(forward) < 2:
                continue
            order = np.argsort(forward)
            forward, left = np.asarray(forward)[order], np.asarray(left)[order]
            if nearest is None or forward[0] < nearest[0][0]:
                nearest = (forward, left)
        if nearest is None:
            return 0.0, 0.0
        forward, left = nearest
        # Reach a little along the line for the heading: neighbouring points are
        # one BEV row apart and their slope is mostly fitting noise.
        far = min(len(forward) - 1,
                  max(1, int(np.searchsorted(forward, forward[0] + 0.30))))
        run = forward[far] - forward[0]
        rise = left[far] - left[0]
        heading = math.atan2(rise, run) if run > 1e-6 else 0.0
        # The nearest centre point is at the bird's eye view's own near edge,
        # 0.45 m out, not under the car, and at an angle that stretch carries a
        # lot of sideways: at 30 degrees it is 0.26 m of the 0.27 measured with
        # the car dead on the lane centre. Walk back along the lane to the car.
        across = left[0] - forward[0] * math.tan(heading)
        return float(across), float(heading)

    def line_curvature(self, fit, span):
        """Largest curvature of one fitted line over the rows it covers, in 1/m."""
        bev = self.bev
        rows = np.arange(span[0], span[1] + 1, 3.0)
        slope = np.polyval(np.polyder(fit), rows) / (bev.scale * bev.row_m)
        return float(np.max(np.abs(2 * fit[0]) / bev.scale / bev.row_m ** 2
                            / (1 + slope ** 2) ** 1.5))
