"""Evaluate frame-only steering on the MuJoCo inner lane at 20 Hz."""
import argparse
import csv
import json
from math import asin, cos, degrees, isfinite, radians, sin
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from sim import scene
from sim.track.build import LANE_WIDTH
from .course import EDGES, Lap, clearance, distance
from .drive import Car, SPEED


FPS = 20


def outside(pose):
    """Approximate a full exit using the sampled car footprint, including paint."""
    x, y, yaw = pose
    c, s = cos(yaw), sin(yaw)
    offsets = [distance(x+c*u-s*v, y+s*u+c*v) for u, v in EDGES]
    return min(offsets) > LANE_WIDTH/2 or max(offsets) < -LANE_WIDTH/2


def camera_pitch(car, pitch_deg):
    # MuJoCo looks down local -Z. Rotate about local +X (image right).
    cam = car.model.camera('front').id
    nominal = asin(car.data.cam_xmat[cam, 8])
    if pitch_deg is not None:
        rotation = np.empty(4)
        mj.mju_axisAngle2Quat(rotation, np.array([1., 0., 0.]), nominal - radians(pitch_deg))
        quat = car.model.cam_quat[cam]
        mj.mju_mulQuat(quat, quat.copy(), rotation)
        mj.mj_forward(car.model, car.data)
    return degrees(asin(car.data.cam_xmat[cam, 8]))


def run(out, seconds=60, pitch_deg=None):
    from .reactive import steer_frame, steering_code

    out.mkdir(parents=True, exist_ok=True)
    car = Car()
    pose = car.start()
    pitch = camera_pitch(car, pitch_deg)
    lap = Lap()
    trace = []
    partial_start = None
    recoveries = []
    status = 'timeout'
    with mj.Renderer(car.model, height=480, width=640) as renderer:
        for tick in range(seconds * FPS + 1):
            t = tick / FPS
            renderer.update_scene(car.data, camera='front')
            rgb = renderer.render()
            # Ground truth only scores the trial. No pose, map or odometry is passed in.
            margin = clearance(pose)
            trace.append(dict(t=t, x=pose[0], y=pose[1], yaw=pose[2], gate=lap.gate,
                              margin_m=margin, offset_m=distance(*pose[:2]), steer_rad=None))
            if margin <= 0 and outside(pose):
                status = 'lane_exit'
                break
            if margin <= 0 and partial_start is None:
                partial_start = t
            if margin > 0 and partial_start is not None:
                recoveries.append(round(t - partial_start, 3))
                partial_start = None
            if lap.finish is not None:
                status = 'complete' if partial_start is None else 'unrecovered'
                break
            if tick == seconds * FPS:
                break
            angle = steer_frame(rgb, radians(pitch))
            if angle is None or not isfinite(angle):
                status = 'vision_lost'
                break
            angle = (90 - steering_code(angle)) * .039
            trace[-1]['steer_rad'] = float(angle)
            for side in ('left', 'right'):
                car.data.actuator('steering_' + side).ctrl[0] = angle
                car.data.actuator('drive_' + side).ctrl[0] = SPEED
            mj.mj_step(car.model, car.data, nstep=scene.HZ // FPS)
            mj.mj_forward(car.model, car.data)
            new = car.pose()
            lap.update(pose, new, (tick + 1) / FPS)
            pose = new
    car.close()
    Image.fromarray(rgb).save(out / 'last.png')
    with (out / 'trace.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=trace[0].keys())
        writer.writeheader()
        writer.writerows(trace)
    summary = dict(status=status, gates=lap.gate, total_s=t, pitch_deg=pitch,
                   hz=FPS, wheel_rad_s=SPEED, min_margin_m=min(r['margin_m'] for r in trace),
                   recovery_times_s=recoveries,
                   lap_s=lap.finish-lap.start if status == 'complete' else None)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pitch-deg', type=float, help='absolute downward angle (default: URDF)')
    p.add_argument('--seconds', type=int, default=60)
    p.add_argument('--out', type=Path, default=Path('data/rl/reactive'))
    args = p.parse_args()
    if args.seconds < 1 or (args.pitch_deg is not None and not 0 <= args.pitch_deg < 90):
        p.error('Expected positive seconds and pitch in [0, 90) degrees')
    summary = run(args.out, args.seconds, args.pitch_deg)
    print(json.dumps(summary))
    return 0 if summary['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
