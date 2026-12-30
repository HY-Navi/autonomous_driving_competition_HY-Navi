"""Camera racing policy shared by MuJoCo and the Jetson. No actuator I/O."""
import json
from math import isfinite, radians
from pathlib import Path

from .racing_vision import Arc

# Angle gain, bend gain, image-to-image lead, feedback, straight speed and slowdown.
# Speeds are rear wheel rad/s in MuJoCo, never real motor codes.
INITIAL = (1.25, 0., .25, .10, 25., 5.)
KIND = 'camera-only-racing-v3'
CORNER_KIND = 'camera-only-corners-v4'


def control(weights, angle, previous, steer, last_speed=0.):
    """Inputs are derived from RGB and command history only."""
    gain, bend, lead, smoothing, straight, slowdown = weights[:6]
    turn = min(1., abs(angle)/.28)
    target = (gain + bend*turn)*angle + lead*(angle-previous)
    target += smoothing*(steer-target)
    delta = max(-.15, min(.15, target-steer))
    speed = straight-slowdown*turn
    if len(weights) == 9:
        # Brake on rising curvature, keep the brake through steering unwind
        # and limit reacceleration. No pose, true speed or ground friction.
        brake_lead, hold, recovery = weights[6:]
        load = max(abs(angle), hold*abs(steer)) + brake_lead*abs(angle-previous)
        speed = min(straight-slowdown*min(1., load/.25), last_speed+recovery)
    return max(-.42, min(.42, steer+delta)), max(12., min(60., speed))


class CameraPolicy:
    def __init__(self):
        path = Path(__file__).resolve().parents[2] / 'results/rl/racing/selected.json'
        p = json.loads(path.read_text())
        self.weights = p['weights']
        if (p['kind'] != KIND or p['width'] != 240 or p['fps'] != 20 or
                len(self.weights) != 6 or not all(map(isfinite, self.weights))):
            raise ValueError('카메라 정책 형식 오류')
        self.arc = Arc(radians(p['profile']['pitch_deg']))
        self.previous = self.steer = 0.
        print(f"카메라 ARS {p['epoch']}회차 · 전진 코드는 기존 98 고정", flush=True)

    def update(self, rgb):
        import cv2
        frame = cv2.resize(rgb, (240, 180), interpolation=cv2.INTER_AREA)
        angle = self.arc.observe(frame, self.previous)
        if angle is None or not isfinite(angle):
            raise RuntimeError('카메라 정책 차선 인식 끊김')
        self.steer, _ = control(self.weights, angle, self.previous, self.steer)
        self.previous = angle
        return self.steer
