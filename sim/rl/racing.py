"""Camera-only racing in MuJoCo. World coordinates are used only for scoring."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
from math import cos, degrees, exp, hypot, isfinite, radians, sin
from multiprocessing.util import Finalize
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from sim import scene
from sim.track.build import LINE, START_Y
from .adaptive import NOMINAL
from .course import EDGES, Lap, R
from .drive import Car, HZ
from .racing_policy import CORNER_KIND, INITIAL, KIND, control
from .racing_vision import Arc
from .road import Road
from .surface import Surface, SurfaceCamera, decorate, read_field_profile

FPS = 20
PROFILE = Path(__file__).resolve().parents[2] / 'results/rl/field/profile.json'


def sample(seed, profile, friction, jitter, *, nominal=False):
    """Keep the measured stripe spacing independent of the common radius change."""
    d = Surface.sample(seed, profile)
    pitch = profile['pitch_deg'] - degrees(NOMINAL)
    # Keep the complete Surface stress ranges around the measured mount.
    s = 0. if nominal else 1.
    return replace(d, friction=friction, dr_m=s*jitter*d.dr_m/.04,
                   dx_m=s*d.dx_m, dy_m=s*d.dy_m, dw_m=s*d.dw_m,
                   start_m=s*d.start_m, start_deg=s*d.start_deg,
                   pitch_deg=pitch+s*(d.pitch_deg-pitch), yaw_deg=s*d.yaw_deg,
                   roll_deg=s*d.roll_deg, height_m=s*d.height_m, k1=s*d.k1)


def conditions(seed, count, friction):
    """Stratify friction across the batch, independently of the optical seed."""
    lo, hi = friction
    rng = np.random.default_rng([seed, 31003])
    values = lo + (hi-lo)*(rng.permutation(count)+rng.random(count))/count
    return [(seed+i, float(mu)) for i, mu in enumerate(values)]


def footprint(road, pose):
    x, y, yaw = pose
    c, s = cos(yaw), sin(yaw)
    values = [road.distance(x+c*u-s*v, y+s*u+c*v) for u, v in EDGES]
    lo, hi = min(values), max(values)
    edge = road.black/2 + LINE
    return road.black/2-max(hi, -lo)-.001, lo > edge or hi < -edge


def init_worker(width):
    global car, camera
    cv2.setNumThreads(1)
    car = Car(decorate=decorate)
    camera = SurfaceCamera(car.model, width)
    Finalize(camera, camera.close, exitpriority=10)


def episode(job):
    weights, domain, pitch, laps, video = job
    road = Road(domain)
    road.apply(car.model, camera.renderer)
    camera.reset(domain)
    pose = car.start(.6, road.start_y-START_Y+domain.start_m, radians(domain.start_deg))
    context = nullcontext()
    if video:
        from .racing_video import RacingVideo
        context = RacingVideo(car, video, domain, laps)
    with context as record:
        return rollout(weights, road, domain, radians(pitch), pose, laps, record)


class Delay:
    """Split a 30 Hz latency into 20 Hz periods and residual physics steps."""
    def __init__(self, ticks):
        periods, self.remaining = divmod(ticks * (scene.HZ // HZ), scene.HZ // FPS)
        self.queue = deque([(0., 0.)] * periods)

    def push(self, steer, speed):
        self.queue.append((steer, speed))
        return self.queue.popleft()


def rollout(weights, road, d, pitch, pose, laps, record):
    lap = Lap(laps)
    vision = Arc(pitch, robust=len(weights) == 9)
    steps = scene.HZ // FPS
    delay = Delay(d.jetson_ticks + d.servo_ticks)
    alpha = 1. - exp(-1/(FPS*d.tau_s))
    steer = servo = previous = speed = requested = 0.
    minimum = 1.
    overlap = longest = total = 0
    missing = missed = dropped = 0
    trace = []
    penalty = 0.
    limit = FPS * 60 * laps
    for tick in range(limit+1):
        t = tick/FPS
        margin, outside = footprint(road, pose)
        minimum = min(margin, minimum)
        overlap = overlap+1 if margin <= 0 else 0
        longest = max(longest, overlap)
        total += int(margin <= 0)
        status = None
        if outside:
            status = 'lane_exit'
        elif overlap > FPS:
            status = 'unrecovered'
        elif lap.finish is not None:
            status = 'complete' if not overlap else 'unrecovered'
        elif tick == limit:
            status = 'timeout'
        if not status or record:
            camera.update_scene(car.data)
            rgb = camera.render()
        if not status:
            dropped = camera.dropped
            angle = vision.observe(rgb, previous)
            if angle is None or not isfinite(angle):
                missing += 1
                missed += 1
                if missing > 2:
                    status = 'vision_lost'
            else:
                missing = 0
        if record:
            trace.append(dict(t=t, x=pose[0], y=pose[1], yaw=pose[2], gate=lap.gate,
                              margin_m=margin, speed_mps=speed, steer_rad=servo,
                              target_mps=requested*.04, complete=status=='complete', terminal=status))
            record(car, trace, rgb)
        if status:
            break

        if missing:
            # Hold the last steering command for at most 100 ms in simulation.
            command, requested = steer, min(12., requested)
        else:
            command, requested = control(weights, angle, previous, steer, requested)
            previous = angle
        penalty += .15*max(0., .012-margin) + .025*(command-steer)**2
        steer = command
        command, drive = delay.push(command, requested)
        gain = d.gain_left if command > 0 else d.gain_right
        servo += alpha * (max(-.45, min(.45, gain*command+d.trim_rad))-servo)
        if delay.remaining:
            mj.mj_step(car.model, car.data, nstep=delay.remaining)
        for side in ('left', 'right'):
            car.data.actuator('steering_'+side).ctrl[0] = servo
            car.data.actuator('drive_'+side).ctrl[0] = drive
        mj.mj_step(car.model, car.data, nstep=steps-delay.remaining)
        mj.mj_forward(car.model, car.data)
        new = car.pose()
        speed = FPS*hypot(new[0]-pose[0], new[1]-pose[1])
        lap.update(pose, new, (tick+1)/FPS)
        pose = new

    complete = status == 'complete'
    duration = lap.finish-lap.start if complete else None
    crossings = lap.times[::4]
    if lap.finish is not None and not complete:
        crossings.pop()
    # A failure can never earn a time bonus for stopping early.
    score = (100.-duration/laps-min(25., penalty/laps) if complete else
             -60.+10*lap.gate/laps+min(4., t/10)-min(10., penalty))
    return dict(status=status, score=score, gates=lap.gate, steps=tick, lap_s=duration,
                splits_s=[b-a for a, b in zip(crossings, crossings[1:])],
                total_s=t, min_margin_m=minimum, overlap_s=total/FPS,
                longest_overlap_s=longest/FPS, radius_m=road.radius, domain=asdict(d),
                dropped=dropped, missed=missed,
                estimated_pitch_deg=degrees(vision.pitch))


def summarize(results):
    times = [r['lap_s'] for r in results if r['status']=='complete']
    return dict(tested=len(results), completed=len(times),
                median_s=float(np.median(times)) if times else None,
                mean_return=float(np.mean([r['score'] for r in results])))


def evaluate(policy, out, cases, workers, laps=1, video=False, nominal=False):
    size = {KIND: 6, CORNER_KIND: 9}.get(policy['kind'])
    if size != len(policy['weights']) or not all(map(isfinite, policy['weights'])):
        raise ValueError('Expected a matching camera-only policy and coefficient count')
    if policy.get('fps', FPS) != FPS or not 0 <= policy['jitter'] <= .04:
        raise ValueError('Expected a 20 Hz policy and up to 0.04 m corner variation')
    profile = policy['profile']
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(policy['weights'], sample(seed, profile, mu, policy['jitter'], nominal=nominal),
             profile['pitch_deg'], laps, out/'lap.mp4' if video and i == 0 else None)
            for i, (seed, mu) in enumerate(cases)]
    with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(policy['width'],)) as pool:
        results = list(pool.map(episode, jobs))
    summary = summarize(results)
    report = dict(**summary, laps=laps, policy=policy, nominal_geometry=nominal, results=results)
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for r in results:
        d = r['domain']
        print(f"{d['seed']} mu={d['friction']:.3f} R={r['radius_m']:.3f} "
              f"{r['status']} gates={r['gates']} t={r['total_s']:.2f} margin={r['min_margin_m']*1000:.1f}mm")
    print(summary)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--laps', type=int, choices=(1,2), default=1)
    p.add_argument('--count', type=int, default=1)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--seed', type=int, default=810000)
    p.add_argument('--video', action='store_true')
    p.add_argument('--nominal', action='store_true', help='Use measured geometry and aligned start')
    p.add_argument('--friction', type=float, nargs=2, metavar=('MIN','MAX'))
    args = p.parse_args()
    if min(args.count, args.workers) < 1 or args.seed < 0:
        p.error('Expected positive count/workers and non-negative seed')
    policy = json.loads(args.policy.read_text()) if args.policy else dict(
        kind=KIND, weights=INITIAL, profile=read_field_profile(PROFILE), width=240,
        jitter=.02, friction=[.5,1.3], radius_m=R)
    friction = args.friction or policy['friction']
    if not 0 < friction[0] <= friction[1] < float('inf'):
        p.error('Invalid friction bounds')
    evaluate(policy, args.out, conditions(args.seed, args.count, friction), args.workers,
             args.laps, args.video, args.nominal)


if __name__ == '__main__':
    main()
