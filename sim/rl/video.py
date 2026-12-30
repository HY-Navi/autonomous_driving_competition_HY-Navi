"""Silent 2x replay of the actual MuJoCo rollout with ground-truth telemetry."""
from math import cos, sin
from pathlib import Path
import subprocess

import cv2
import mujoco as mj
import numpy as np

from sim.track.build import BLACK
from .drive import HZ

WHITE = (237, 241, 248)
MUTED = (156, 177, 198)
MINT = (78, 229, 189)
GOLD = (255, 192, 94)
LAP_COLOURS = (MINT, (132, 174, 255))


def point(x, y):
    return round(372 + 80*x), round(353 - 80*y)


def label(img, pos, text, size=.6, color=WHITE, weight=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)


class Video:
    fps = HZ
    rgb_heading = 'MuJoCo  /  ARS  /  RGB + MAP  /  2x'
    map_heading = 'TRAJECTORY    /    LANE 1'
    margin_heading = 'MIN CLEARANCE'

    def __init__(self, car, path: Path, domain=None, laps=1):
        self.domain = domain
        self.map = cv2.resize(car.track_rgb(), (688, 474), interpolation=cv2.INTER_AREA)
        self.path = path
        self.laps = laps
        self.crossings = []
        self.previous = None
        self.minimum = float('inf')
        self.renderer = None

    def __enter__(self):
        self.stream = subprocess.Popen([
            'ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', '1280x720', '-r', str(self.fps), '-i', '-', '-an', '-c:v', 'libx264',
            '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags',
            '+faststart', str(self.path)], stdin=subprocess.PIPE)
        return self

    def _advance(self, row):
        """Update the map and split clocks on every control tick, including skipped frames."""
        self.minimum = min(self.minimum, row['margin_m'])
        x, y = point(row['x'], row['y'])
        pixel = x-28, y-116
        if self.previous is not None and self.previous != pixel:
            colour = LAP_COLOURS[(len(self.crossings)-1) % 2] if self.crossings else MUTED
            cv2.line(self.map, self.previous, pixel, colour, 3, cv2.LINE_AA)
        self.previous = pixel
        valid = row['margin_m'] > 0 and row.get('pose_error_m', True) is not None
        if valid and row['gate'] == 1 + 4*len(self.crossings):
            self.crossings.append(row['t'])
        return valid and row['gate'] == 1 + 4*self.laps

    def _clocks(self, frame, row, done, current):
        now = row['t']
        elapsed = now - self.crossings[0] if self.crossings else 0.
        if self.laps == 1:
            title = 'FINISH' if done else ('TIMED LAP' if self.crossings else 'APPROACH')
            label(frame, (758, 557), title, .7, GOLD, 2)
            label(frame, (1040, 557), f'{elapsed:05.2f} s', 1., WHITE, 2)
        else:
            for slot, lap in enumerate(range(max(0, current-2), max(2, current))):
                colour = LAP_COLOURS[lap % 2]
                x = 740 + slot*171
                value = '--.-- s'
                if lap < len(self.crossings):
                    end = self.crossings[lap+1] if lap+1 < len(self.crossings) else now
                    value = f'{end - self.crossings[lap]:05.2f} s'
                label(frame, (x, 524), f'LAP {lap+1}', .50, colour)
                label(frame, (x, 563), value, .82, colour, 2)
            title = 'FINISH' if done else ('TOTAL' if self.crossings else 'APPROACH')
            label(frame, (1082, 524), title, .50, GOLD)
            label(frame, (1082, 563), f'{elapsed:05.2f} s', .82, WHITE, 2)
        gates = 1 + 4*self.laps
        for i in range(gates):
            colour = LAP_COLOURS[max(0, i-1)//4 % 2]
            left, right = round(520*i/gates), round(520*(i+1)/gates)
            frame[582:588, 740+left:732+right] = colour if i < row['gate'] else (44, 62, 79)

    def __call__(self, car, trace, rgb):
        row = trace[-1]
        done = self._advance(row)
        if len(trace) % 2 == 0 and not done:
            return
        current = min(self.laps, max(1, len(self.crossings)))
        heading = self.rgb_heading if rgb is not None else 'MuJoCo  /  ARS  /  SIM POSE  /  2x'
        if rgb is None:
            if self.renderer is None:
                self.renderer = mj.Renderer(car.model, height=480, width=640)
            self.renderer.update_scene(car.data, camera='front')
            rgb = self.renderer.render()
        frame = np.full((720, 1280, 3), (13, 22, 33), np.uint8)
        frame[116:590, 28:716] = self.map
        frame[116:500, 740:1252] = cv2.resize(rgb, (512, 384), interpolation=cv2.INTER_AREA)
        number = f'{current}/{self.laps}' if self.laps > 1 else '01'
        label(frame, (28, 50), f'HY-NAVI   /   LAP {number}', 1.08, WHITE, 2)
        label(frame, (740, 46), heading, .63, MINT, 2)
        label(frame, (28, 96), self.map_heading, .55, MUTED)
        h, w = rgb.shape[:2]
        label(frame, (740, 96), f'FRONT CAMERA    /    {w} x {h}', .55, MUTED)
        self._map_details(frame, row)
        self._telemetry(frame, row, done, current)

    def _map_details(self, frame, row):
        if self.domain:
            d = self.domain
            scene_name = 'RANDOMIZED'
            settings = [
                    ('Base light', f'{d.light:.2f}x'), ('Friction', f'{d.friction:.2f}'),
                    ('Pitch shift', f'{d.pitch_deg:+.2f} deg'), ('Pixel noise', f'{d.sigma:.1f} / 255')]
            if hasattr(d, 'servo_ticks'):
                settings = [
                    ('Jetson delay', f'{d.jetson_ticks*1000/HZ:.0f} ms'),
                    ('Servo lag', f'{d.tau_s*1000:.0f} ms'),
                    ('Radial k1', f'{d.k1:+.3f}'),
                    ('Lane width', f'{(BLACK+d.dw_m)*1000:.1f} mm')]
            if hasattr(d, 'floor_rgb'):
                settings = [
                    ('Base light', f'{d.light:.2f}x'),
                    ('Dust level', f'{d.dust:.1f} / 255'),
                    ('Fleck density', f'{d.specks*100:.2f}%'),
                    ('Sensor noise', f'{d.sigma:.1f} / 255')]
                cv2.rectangle(frame, (154, 247), (593, 450), (18, 31, 45), -1)
                scene_name = 'INDOOR'
            label(frame, (183, 280), f'{scene_name}    /    {d.seed}', .65, MINT, 2)
            for i, (key, value) in enumerate(settings):
                label(frame, (183, 323 + 34*i), key, .64, MUTED)
                label(frame, (400, 323 + 34*i), value, .64, WHITE)

    def _telemetry(self, frame, row, done, current):
        x, y, a = row['x'], row['y'], row['yaw']
        arrow = [(.25, 0), (.08, .095), (-.205, .095), (-.205, -.095), (.08, -.095)]
        body = np.int32([point(x + u*cos(a) - v*sin(a), y + u*sin(a) + v*cos(a))
                         for u, v in arrow])
        cv2.fillConvexPoly(frame, body, GOLD, cv2.LINE_AA)
        cv2.polylines(frame, [body], True, (0, 0, 0), 1, cv2.LINE_AA)
        self._clocks(frame, row, done, current)
        third = (('SPEED', f"{row['speed_mps']:.2f} m/s") if 'speed_mps' in row else
                 ('CENTRE OFFSET', f"{row['offset_m']*1000:+.1f} mm"))
        metrics = [('SIM TIME', f"{row['t']:.2f} s"), ('STEER', f"{row['steer_rad']:+.3f} rad"),
                   third,
                   (self.margin_heading, f"{self.minimum*1000:.1f} mm")]
        for i, (key, value) in enumerate(metrics):
            label(frame, (28+310*i, 634), key, .55, MUTED)
            label(frame, (28+310*i, 684), value, 1.05, MINT if i == 3 else WHITE, 2)
        if done:
            cv2.imwrite(str(self.path.with_suffix('.png')), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        self.stream.stdin.write(frame.tobytes() * (self.fps if done else 1))

    def __exit__(self, exc_type, exc, tb):
        if self.renderer is not None:
            self.renderer.close()
        self.stream.stdin.close()
        if self.stream.wait() and exc_type is None:
            raise RuntimeError('ffmpeg failed to encode the replay')
