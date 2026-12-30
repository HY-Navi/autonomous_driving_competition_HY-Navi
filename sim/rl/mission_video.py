"""Two-lap mission telemetry for simulated pose tracking and the ARS controller."""
import cv2

from .mission_scene import CAR_HALF_X, CAR_HALF_Y
from .video import GOLD, MINT, MUTED, WHITE, Video, label, point


INK = (13, 22, 33)
PANEL = (18, 31, 45)
GREEN = (158, 233, 68)
RED = (255, 89, 59)


def _cone(frame, centre, colour):
    cv2.circle(frame, centre, 6, INK, -1, cv2.LINE_AA)
    cv2.circle(frame, centre, 5, colour, -1, cv2.LINE_AA)
    cv2.circle(frame, centre, 1, WHITE, -1, cv2.LINE_AA)


def _parked(frame, x, y, colour=(50, 117, 205)):
    left, top = point(x-CAR_HALF_X, y+CAR_HALF_Y)
    right, bottom = point(x+CAR_HALF_X, y-CAR_HALF_Y)
    cv2.rectangle(frame, (left, top), (right, bottom), colour, -1)
    cv2.rectangle(frame, (left, top), (right, bottom), INK, 1)
    cv2.rectangle(frame, (right-12, top+2), (right-4, bottom-2), (138, 191, 251), -1)
    cv2.rectangle(frame, (left+4, top+3), (left+14, bottom-3), (29, 60, 106), -1)
    for y in (top+3, bottom-3):
        cv2.circle(frame, (left+1, y), 1, RED, -1)
        cv2.circle(frame, (right-1, y), 1, WHITE, -1)


class MissionVideo(Video):
    """Keep the lap clocks, live trajectory and steering overlay of a regular replay."""
    rgb_heading = 'MuJoCo  /  SIM POSE + ARS  /  2x'
    map_heading = 'MISSION TEST    /    TRAJECTORY'
    margin_heading = 'MIN GAP'

    def __init__(self, car, path, domain, green, red, cars):
        super().__init__(car, path, domain=domain, laps=2)
        self.green = [point(*xy) for xy in green]
        self.red = point(*red)
        self.cars = tuple(cars)

    def _map_details(self, frame, row):
        palette = getattr(self, 'colours', None)
        for i, centre in enumerate(self.green):
            _cone(frame, centre, palette[i] if palette else GREEN)
        if row['active']:
            _cone(frame, self.red, palette[-3] if palette else RED)
            for i, xy in enumerate(self.cars):
                _parked(frame, *xy, colour=palette[i-2] if palette else (50, 117, 205))

        # The route diverts into the north-west infield. Keep its entrance and exit clear.
        cv2.rectangle(frame, (284, 260), (571, 433), PANEL, -1)
        label(frame, (303, 287), 'MISSION PHASE', .46, MUTED)
        phase = row['phase'].replace('_', ' ').upper()
        width = cv2.getTextSize(phase, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0][0]
        label(frame, (303, 318), phase, min(.71, 245/max(1, width)), WHITE, 2)
        cv2.line(frame, (303, 333), (551, 333), (53, 73, 93))
        label(frame, (303, 357), '40 - 80 ZONE    /    MIN 20 s', .47, MUTED)
        seconds = row['zone_s']
        colour = MUTED if seconds is None else (MINT if seconds >= 20 else GOLD)
        value = '--.-- s' if seconds is None else f'{seconds:05.2f} s'
        label(frame, (303, 395), value, .95, colour, 2)
        cv2.rectangle(frame, (303, 410), (551, 414), (44, 62, 79), -1)
        if seconds is not None and seconds > 0:
            end = 303 + round(248*min(seconds/20, 1.))
            cv2.rectangle(frame, (303, 410), (end, 414), colour, -1)
