"""Run a directed checker-to-checker test in the obstacle-free scene."""
import argparse
from contextlib import nullcontext
import csv
import json
from math import hypot, isfinite, radians
from pathlib import Path

from .course import Lap, clearance, distance
from .drive import Car, HZ, INITIAL, steer
from .vision import Localizer

import mujoco as mj

POLICY = Path(__file__).with_name('policy.json')
CASES = [(0., 0.)] + [(y, a) for y in (-.03, 0., .03) for a in (-3, 0, 3) if y or a]


def load_policy(path):
    weights = json.loads(path.read_text())['weights']
    if len(weights) != 4 or not all(map(isfinite, weights)):
        raise ValueError('Expected four finite steering weights')
    return weights


def run(car, weights, offset=0., yaw_deg=0., renderer=None, record=None, *, tracker=Localizer):
    pose = car.start(offset=offset, yaw_error=radians(yaw_deg))
    lap = Lap()
    localizer = tracker() if renderer else None
    angle = travel = 0.
    margin = clearance(pose)
    status = 'timeout'
    trace = []
    for tick in range(60 * HZ + 1):
        t = tick / HZ
        rgb = None
        estimate = pose
        if renderer:
            renderer.update_scene(car.data, camera='front')
            rgb = renderer.render()
            estimate = localizer.observe(rgb)
        error = distance(*pose[:2])
        drift = hypot(pose[0]-estimate[0], pose[1]-estimate[1]) if estimate else None
        trace.append(dict(t=t, x=pose[0], y=pose[1], yaw=pose[2], steer_rad=angle,
                          offset_m=error, margin_m=margin, gate=lap.gate, pose_error_m=drift))
        if record is not None:
            record(car, trace, rgb)
        if margin <= 0:
            status = 'lane_exit'
            break
        if estimate is None:
            status = 'vision_lost'
            break
        if lap.finish is not None:
            status = 'complete'
            break
        if tick == 60 * HZ:
            break
        angle = steer(weights, estimate, angle)
        if localizer:
            localizer.predict(angle)
        new = car.advance(angle)
        travel += hypot(new[0] - pose[0], new[1] - pose[1])
        lap.update(pose, new, (tick+1) / HZ)
        pose, margin = new, clearance(new)
    car.data.ctrl[:] = 0.
    summary = dict(offset_m=offset, yaw_deg=yaw_deg, status=status, gates=lap.gate,
                   total_s=t, lap_s=lap.finish-lap.start if status == 'complete' else None,
                   travel_m=travel, min_margin_m=min(r['margin_m'] for r in trace),
                   max_abs_offset_m=max(abs(r['offset_m']) for r in trace))
    return summary, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, default=POLICY)
    p.add_argument('--initial', action='store_true', help='use untrained feedback')
    p.add_argument('--camera', action='store_true', help='estimate pose using front RGB and map')
    p.add_argument('--suite', action='store_true', help='run nine starts')
    p.add_argument('--video', action='store_true', help='record the nominal start with ffmpeg')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    name = 'camera' if args.camera else 'state'
    weights = INITIAL if args.initial else load_policy(args.policy)
    out = args.out or Path('data/rl') / (name + ('-initial' if args.initial else ''))
    out.mkdir(parents=True, exist_ok=True)
    car = Car()
    results = []
    with (mj.Renderer(car.model, height=480, width=640) if args.camera else nullcontext()) as renderer:
        for i, case in enumerate(CASES if args.suite else CASES[:1]):
            video = nullcontext()
            if args.video and i == 0:
                from .video import Video
                video = Video(car, out / 'lap.mp4')
            with video as record:
                result, trace = run(car, weights, *case, renderer, record)
            with (out / f'trace-{i}.csv').open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=trace[0].keys())
                writer.writeheader()
                writer.writerows(trace)
            results.append(result)
            print(json.dumps(result), flush=True)
    car.close()
    report = dict(mode=name, weights=weights, results=results,
                  completed=sum(r['status'] == 'complete' for r in results))
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"{report['completed']}/{len(results)} completed, {out}")
    return 0 if report['completed'] == len(results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
