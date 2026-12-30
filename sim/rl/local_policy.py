"""RGB and past commands only. All distances are local to a visible event."""
from math import cos, isfinite, radians, tan

from . import cone_vision, park_vision, rejoin_vision, signal_vision
from .racing_vision import Arc

FPS = 5
# Lane gain and lead, stop distance, cone entry range, initial bend length,
# rejoin lead, bend angle, visual gain, passing range, shift angle and half length.
INITIAL = (1.12, .42, .30, 1.36, 1.17, .113, .308, .55, 1.37, .296, .534)


def clip(x, lo, hi):
    return min(hi, max(lo, x))


def pulse(s, length, step):
    """Average a distance-limited action over the current camera interval."""
    return clip((length-s)/step, 0., 1.)


class Driver:
    # The RGB-only baseline uses the original sampled threshold.
    entry_lead_ticks = 0.

    def __init__(self, weights, pitch_deg, cruise, *, field=False):
        if len(weights) not in (11, 12) or not all(map(isfinite, weights)):
            raise ValueError('Expected 11 or 12 finite mission coefficients')
        self.field = field
        self.handover = weights[11] if len(weights) == 12 else 0.
        self.w = weights
        self.cruise = cruise
        self.arc = Arc(radians(pitch_deg), robust=True)
        self.phase = 'start'
        self.frames = self.red_hits = self.lost = 0
        self.last = self.steer = self.velocity = 0.
        self.moving = False
        self.line = self.block = self.park = None
        self.readings = []
        self.merge = None
        self.distance = 0.
        self.outer = False
        self.passed = 0
        self.shift = None
        self.bias = 0.
        self.sign = self.zone_time = 0
        self.cues = {}

    def change(self, phase):
        self.phase, self.frames = phase, 0
        self.distance = 0.

    def cones(self, rgb):
        return cone_vision.observe(rgb, self.arc.pitch, self.steer, field=self.field)

    def parked(self, rgb):
        return park_vision.observe(rgb, self.arc.pitch)

    def sign_seen(self, light):
        return light['sign_40' if self.phase == 'approach_40' else 'sign_80']

    def green_ready(self, light):
        return light['green']

    def lane_angle(self, rgb):
        return self.arc.observe(rgb[:, ::-1] if self.outer else rgb,
                                -self.last if self.outer else self.last)

    def lane(self, rgb):
        angle = self.lane_angle(rgb)
        if angle is None:
            self.lost += 1
            return self.steer
        self.lost = 0
        if self.outer:
            angle = -angle
        gain, lead = self.w[:2]
        steer = gain*angle + lead*(angle-self.last)
        self.last = angle
        return steer

    def update(self, rgb):
        # Command-based dead reckoning only between local features.
        self.frames += 1
        target = self.cruise if self.moving else 0.
        self.velocity += (.49 if target else .8)*(target-self.velocity)
        step = self.velocity/FPS
        self.distance += step
        for name in ('line', 'block', 'park'):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value-step)
        self.cues = {}
        steer, self.moving = self.decide(rgb, step)
        self.steer = clip(steer, -.34, .34)
        return self.steer, self.moving

    def decide(self, rgb, step):
        if self.phase in ('start', 'lap_1', 'red_light', 'wait_green', 'approach_40', 'zone'):
            self.cues = light = signal_vision.observe(rgb, self.arc.pitch)
            line = light['line_m']
            if self.phase == 'start':
                if self.green_ready(light):
                    self.change('lap_1')
                else:
                    return self.lane(rgb), False
            if self.phase == 'lap_1':
                self.red_hits = self.red_hits+1 if light['red'] else 0
                if self.red_hits >= 2:
                    self.change('red_light')
            if self.phase == 'red_light':
                if line and (self.line is None or abs(line-self.line) < .14):
                    self.line = line
                    if .48 < line < 1.2:
                        self.readings.append((self.frames/FPS, line))
                elif len(self.readings) >= 8 and self.line < .48:
                    # Refine the commanded speed from the approaching stripe
                    # before it disappears under the camera.
                    t0 = sum(t for t, d in self.readings)/len(self.readings)
                    rate = -sum((t-t0)*d for t,d in self.readings)
                    rate /= sum((t-t0)**2 for t,d in self.readings)
                    self.cruise = .28*self.cruise+.72*clip(rate, .204, .246)
                    self.readings.clear()
                if self.line is not None and self.line < -self.w[2]+.085:
                    self.change('wait_green')
                    return 0., False
            if self.phase == 'wait_green':
                if not self.green_ready(light) or self.frames < 4:
                    return 0., False
                self.change('find_block')
                self.line = None
            if self.phase in ('approach_40', 'zone'):
                if self.phase == 'zone':
                    self.zone_time += 1
                if self.sign_seen(light):
                    self.sign = FPS*7
                if self.sign:
                    self.sign -= 1
                    if line and (self.line is None or abs(line-self.line) < .16):
                        self.line = line
                if self.line is not None and self.line <= 0:
                    if self.phase == 'approach_40':
                        self.change('zone')
                    elif self.zone_time >= 20*FPS:
                        self.change('finish')
                    self.line = None
                    self.sign = 0
                # Reserve a short stopping distance at the exit if ahead of schedule.
                if (self.phase == 'zone' and self.line is not None and
                        self.line < .22 and self.zone_time < 20*FPS):
                    return 0., False
        if self.phase in ('find_block', 'cone_gates'):
            self.cues = cones = self.cones(rgb)
            if self.phase == 'find_block':
                red = cones['red_m']
                if red and cones['green'] and (self.block is None or abs(red-self.block)<.22):
                    self.block = red
                # Allow for steering lag. Keep the signed offset for the bend end.
                if self.block is None or self.block > self.w[3]+self.entry_lead_ticks*step:
                    return self.lane(rgb), self.frames < FPS*6
                self.change('cone_gates')
                self.distance = self.w[3]-self.block
            first, lead, bend, feedback = self.w[4:8]
            s = self.distance
            if self.merge is None and s > 1.95 and not cones['green']:
                exit_lane = rejoin_vision.observe(rgb, self.arc.pitch)
                self.cues['exit'] = exit_lane
                if exit_lane:
                    d, angle = exit_lane
                    radius = .27/tan(bend)
                    # The rear axle sweeps radius*(1-cos(angle)) towards
                    # the stripe pair. Anticipate slew while unwinding right.
                    excess = d-radius*(1-cos(angle))-lead
                    if .60 < d < 1.15 and 1.08 < angle < 1.55 and excess < 2*step:
                        portion = clip(excess/(2*step), 0., 1.)
                        self.merge = s+radius*(angle-.22)+lead+2*step*portion
                        return bend*(1.-2*portion), True
            if self.merge is None and s < 2.65:
                left = pulse(s, first, max(step, .01))
                turn = .34*left - bend*(1-left)
                angle = cones['angle']
                if angle is not None and turn*angle > 0 and (.24 < s < .82 or first+.13 < s):
                    turn += feedback*(angle-turn)
                return turn, True
            if self.merge is not None and s < self.merge:
                return bend, True
            self.change('rejoin')
            self.last = .28
        if self.phase in ('rejoin', 'passing'):
            return self.avoid(rgb, step), True
        return self.lane(rgb), True

    def avoid(self, rgb, step):
        start, turn, half = self.w[8:11]
        if self.shift is not None:
            s = self.distance-self.shift
            # Recover visual feedback early on the final merge into the corner.
            handover = self.handover if self.passed == 2 else 0.
            if s < half*2-self.bias-handover:
                a = pulse(s, half-self.bias, step)
                b = pulse(s, 2*half-self.bias, step)
                return (1 if self.outer else -1)*turn*(2*a-b)
            self.outer = not self.outer
            self.shift = None
            self.bias = 0.
            self.last = 0.
        if self.park is not None and self.park < -.355:
            self.passed += 1
            self.park = None
        if self.passed == 2:
            if not self.outer:
                self.change('approach_40')
                return self.lane(rgb)
            self.shift = self.distance
            return turn
        angle = self.lane(rgb)
        hit = self.parked(rgb)
        self.cues = dict(park=hit)
        if hit is not None and abs(angle) < .10:
            x, y = hit
            if .6 < x < 1.80 and abs(y) < .54 and (
                    self.park is None or abs(self.park-x)<.23):
                self.park = x
                if self.phase == 'rejoin':
                    self.change('passing')
                if x <= start and abs(y-1.32*x*angle) < .19:
                    self.bias = clip(angle*1.18, -.07, .14) if not self.outer else 0.
                    self.shift = self.distance
                    return turn if self.outer else -turn
        return angle
