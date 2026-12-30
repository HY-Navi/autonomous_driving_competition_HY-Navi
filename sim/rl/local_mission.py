"""Local MuJoCo evaluator. State and directed gates are private to the referee."""
import argparse
from collections import deque
from contextlib import nullcontext
import csv
from dataclasses import replace
import json
from math import cos, degrees, exp, hypot, radians, sin
from multiprocessing.util import Finalize
from pathlib import Path

import cv2
import numpy as np

from sim import scene
from sim.track.build import CHECKER_X, PITCH, STOP_X
from .adaptive import NOMINAL
from .course import EDGES, Lap
from .drive import Car, HZ
from . import fusion_scene
from .fusion_policy import DEFAULT, FusionDriver, read_policy, steering_code
from .local_policy import Driver, FPS, INITIAL, clip
from .mission import obstacle_gap
from .mission_path import GAP, LOW, RED, corridor, positions, rear
from .mission_scene import CONE_RADIUS, activate, add_obstacles, is_collision
from .road import Road
from .surface import Surface, SurfaceCamera, decorate, read_field_profile

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/'results/rl/mission_local'
PROFILE = read_field_profile(ROOT/'results/rl/field/profile.json')
DATA = json.loads((RESULTS/'dynamics.json').read_text())
FIT = DATA['fit']
CRUISE = DATA['scan_registration']['straight_mps_p10_p50_p90'][1]
PAIRS = corridor()[1]
GREEN = [p for *_, ends in PAIRS for p in ends]
SCAN_PHASES = ('lap_1', 'wait_green', 'find_block', 'cone_gates', 'rejoin', 'passing')


def load_policy(path):
    data = json.loads(path.read_text())
    if (data.get('kind') != 'local-rgb-mission-v1' or data.get('fps') != FPS
            or data.get('width') != 320 or data.get('profile') != PROFILE
            or data.get('fit') != FIT or data.get('cruise_mps') != CRUISE
            or data.get('speed_code') != 98):
        raise ValueError('Incompatible mission policy, camera or dynamics calibration')
    return data['weights']


def fusion_weights(path=DEFAULT):
    policy = read_policy(path)
    if policy['profile'] != PROFILE or policy['fit'] != FIT or policy['cruise_mps'] != CRUISE:
        raise ValueError('Mismatched mission camera or dynamics calibration')
    return policy['weights']


def build(root):
    decorate(root)
    scene.add_static(root, scene.FIXTURES)
    root.find(".//body[@name='traffic_light']").set('pos', '-1.63 2.44 .24')
    add_obstacles(root, GREEN, RED, positions(0, True))


def build_random(root):
    build(root)
    for i in range(len(GREEN)):
        root.find(f".//body[@name='mission_green_{i}']").set('mocap', 'true')


def init_worker(random_layout=False):
    global car, camera
    cv2.setNumThreads(1)
    car = Car(decorate=build_random if random_layout else build)
    camera = SurfaceCamera(car.model, 320)
    Finalize(camera, camera.close, exitpriority=10)


def domain(seed, scale):
    d = Surface.sample(seed, PROFILE)
    pitch = PROFILE['pitch_deg']-degrees(NOMINAL)
    return replace(d, dx_m=0., dy_m=0., dw_m=0., dr_m=scale*d.dr_m*.5,
                   pitch_deg=pitch+scale*(d.pitch_deg-pitch)*.33,
                   yaw_deg=scale*d.yaw_deg*.5, roll_deg=scale*d.roll_deg*.5,
                   height_m=scale*d.height_m*.3, k1=scale*d.k1*.25,
                   start_m=scale*d.start_m, start_deg=scale*d.start_deg,
                   drop=d.drop*scale, sigma=d.sigma*.55, glare=d.glare*.6,
                   shadow=d.shadow*.6)


class Plant:
    """Motor code to rear-wheel command and effective steer. Never used by Driver."""
    def __init__(self, seed, scale, top_speed=.56):
        u = np.random.default_rng([seed, 8291]).uniform
        self.speed = CRUISE*(1+scale*u(-.09, .09))
        # Unmeasured code-110 response. Apply the same run-level motor error
        # at both endpoints. Interpolation is only a simulation hypothesis.
        self.top_speed = top_speed * (self.speed/CRUISE)
        self.left = 1+scale*u(-.05, .05)
        self.right = 1+scale*u(-.08, .08)
        self.zero = FIT['intercept_rad']+scale*u(-.006, .006)
        self.delay = FIT['lag_ms']/1000+scale*u(-.065, .065)
        # Subtract the 3 ticks of effective response in the 5 Hz replay fit.
        self.queue = deque([(90, 90)]*(round(self.delay*HZ)-3))
        self.code = 90
        self.drive = self.angle = 0.
        self.starting = 0
        self.contact = False

    def advance(self, car, steer, moving, *, guard=None, speed_code=98):
        requested = steering_code(steer, FIT) if guard is None else guard.held[0]
        for index in range(HZ//FPS):
            if guard is not None:
                guard.motor_tick(index)
                requested,moving = guard.held
                speed_code = guard.adapter.speed_code
            self.code += clip(requested-self.code, -15, 15)
            self.queue.append((self.code, speed_code if moving else 90))
            code, throttle = self.queue.popleft()
            on = throttle >= 98
            angle = self.zero+(90-code)*FIT['gain_rad_per_code']
            # At 98, MuJoCo's parallel steering loses ~5% of commanded curvature
            # and the rear speed falls by about angle² with fixed wheel targets.
            self.angle = angle*(self.left if angle>0 else self.right)/.95
            self.starting = self.starting+1 if on else 0
            speed = self.speed+(self.top_speed-self.speed)*(throttle-98)/12
            target = speed if self.starting > 3 else 0.
            self.drive += (target-self.drive)*(1-exp(-1/(HZ*(.29 if on else .09))))
            pose = car.advance(self.angle, self.drive*(1+self.angle**2)/.03962)
            self.contact |= is_collision(car.model, car.data)
        return pose


def road_gap(road, pose, bay):
    if not bay:
        return road.clearance(pose)
    x, y, a = pose
    c, s = cos(a), sin(a)
    points = [(x+c*u-s*v, y+s*u+c*v) for u, v in EDGES]
    return road.black/2-.001-max(max(v-LOW, LOW-PITCH-v) if abs(u)<2.57
                                 else abs(road.distance(u,v)) for u,v in points)


def yellow_crossed(pose, road):
    x, y, yaw = pose
    if y > -1.45 or abs(x) > 2.8:
        return False
    c, s = cos(yaw), sin(yaw)
    return any(abs(x+c*u-s*v) <= 2.5 and y+s*u+c*v < LOW-road.black/2
               for u, v in EDGES)


def episode(job):
    weights, seed, inner, scale, out, video, *modes = job
    mode = modes[0] if modes else 'legacy'
    policy = modes[1] if len(modes) > 1 else DEFAULT
    straight_code, top_speed = modes[2:] if len(modes) > 2 else (98, .56)
    if mode not in ('legacy', 'rgb', 'fusion', 'guarded', 'guarded_open'):
        raise ValueError(mode)
    d = domain(seed, scale)
    road = Road(d)
    road.apply(car.model, camera.renderer)
    lamps = scene.lamp_colours(seed)
    scene.set_signal(car.model, 'green', colours=lamps)
    camera.reset(d)
    car.start(.6, d.start_m, radians(d.start_deg))
    cars = positions(seed, inner)
    for i, xy in enumerate(cars):
        index = car.model.body_mocapid[car.model.body(f'mission_car_{i}').id]
        car.data.mocap_pos[index, :2] = xy
    guard = None
    if mode in ('guarded','guarded_open'):
        from .guarded_mission import Guarded
        guard = Guarded(car, camera, weights, seed, scale, room=mode=='guarded', policy=policy,
                        straight_code=straight_code)
        driver = guard.adapter.driver
    elif mode == 'fusion':
        # Parent-policy training evaluates its own coefficients without
        # silently adding the later lane checkpoint.
        lane = read_policy(policy).get('lane_policy') if policy is not None else None
        driver = FusionDriver(weights, PROFILE['pitch_deg'], CRUISE, lane_policy=lane)
    else:
        driver = Driver(weights, PROFILE['pitch_deg'], CRUISE)
    layout = ((PAIRS, GREEN, RED, []) if mode == 'legacy' else fusion_scene.apply(car, seed))
    pairs, cones, block, colours = layout
    plant = Plant(seed, scale, top_speed=top_speed)
    context = nullcontext()
    if out:
        out.mkdir(parents=True, exist_ok=True)
    if video:
        from .mission_video import MissionVideo

        class LocalVideo(MissionVideo):
            fps = 15
            rgb_heading = ('MuJoCo  /  GUARDED  /  6x' if guard else
                           'MuJoCo  /  RGB + LIDAR  /  6x' if mode=='fusion'
                           else 'MuJoCo  /  RGB ONLY + ARS  /  6x')
        context = LocalVideo(car, out/'mission.mp4', d, cones, block, cars)
        if colours:
            context.colours = [tuple(round(255*x) for x in fusion_scene.PALETTE[c]) for c in colours]
    with context as record, guard or nullcontext():
        result, trace = simulate(driver, plant, cars, road, record, pairs, cones, block, scale,
                                 guard, lamps=lamps)
    result['lamp_rgba'] = lamps
    if guard:
        result['protection'] = guard.report()
        result.update(straight_code=straight_code, assumed_110_mps=top_speed)
        result['laser_frames'] = guard.adapter.guard.scans
    if colours:
        result.update(mode=mode, colours=colours, block=block, cones=cones)
    result.update(seed=seed, inner_first=inner, scale=scale, friction=d.friction,
                  dr_m=d.dr_m, cars=cars, speed_mps=plant.speed, delay_s=plant.delay,
                  left=plant.left, right=plant.right, trim=plant.zero)
    if out:
        (out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        with (out/'trace.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=trace[0])
            writer.writeheader()
            writer.writerows(trace)
    return result


def simulate(driver, plant, cars, road, record, gates=PAIRS, cones=GREEN, block=RED, scale=0.,
             guard=None, *, lamps=None):
    lap = Lap(2)
    trace, events, changes = [], {}, {}
    pose = car.pose()
    speed = 0.
    active = returned = False
    pairs = 0
    zone = None
    min_gap = min_obstacle = 1.
    overlap = longest = total = 0
    last_x = pose[0]
    status = None
    rng = np.random.default_rng([camera.domain.seed, 871])
    laser_frames = cone_frames = car_frames = 0
    for tick in range(230*FPS+1):
        t = tick/FPS
        x, y, yaw = pose
        rx, ry = rear(pose)
        gate = lap.gate
        if gate == 3 and rx > 1.7 and not active:
            activate(car.model, car.data)
            scene.set_signal(car.model, 'red', colours=lamps)
            active = True
            events['blockers'] = t
        if active and 'green' not in events:
            if gate >= 5:
                status = 'stop_missed'
            elif speed < .009:
                if not (CHECKER_X+.05 < x-.255 and x+.205 < STOP_X-.0175):
                    status = 'stop_outside_box'
                else:
                    events.setdefault('stop', t)
                    events.setdefault('stop_x', x)
                    if t-events['stop'] >= 1.6:
                        scene.set_signal(car.model, 'green', colours=lamps)
                        events['green'] = t
            elif 'stop' in events:
                status = 'early_restart'
        if 'green' in events and speed > .03:
            events.setdefault('restart', t)
        detour = 'restart' in events and not returned
        if detour:
            if pairs < len(gates):
                u, v, heading, ends = gates[pairs]
                if (rx-u)*cos(heading)+(ry-v)*sin(heading) >= 0:
                    if hypot(rx-u, ry-v) > hypot(ends[0][0]-u, ends[0][1]-v)-CONE_RADIUS:
                        status = 'cone_gate_missed'
                    else:
                        pairs += 1
                        events[f'pair_{pairs}'] = t
            if y < -.51:
                if pairs != len(gates) or road.clearance(pose) < -.035:
                    status = 'reentry_failed'
                else:
                    returned = True
                    detour = False
                    events['rejoined'] = t
        bay = returned and y < -1.55 and -2.9 < x < 2.9
        if bay:
            for i, (cx, cy) in enumerate(cars):
                if last_x <= cx < x:
                    if abs(y-cy) < .23:
                        status = 'pass_failed'
                    events[f'pass_{i+1}'] = t
        if gate == 8:
            events.setdefault('zone_in', t)
            if last_x > STOP_X >= x and y > 1.7:
                events['zone_out'] = t
                zone = t-events['zone_in']
                if zone < 20:
                    status = 'speed_zone_short'
        gap = obstacle_gap(pose, cones+[block] if active else cones, cars if active else [])
        margin = gap if detour else min(gap, road_gap(road, pose, bay))
        min_obstacle = min(min_obstacle, gap)
        min_gap = min(min_gap, margin)
        overlap = overlap+1 if margin <= 0 else 0
        longest = max(longest, overlap)
        total += int(margin <= 0)
        if gap <= 0 or plant.contact:
            status = 'obstacle_contact'
        elif 'restart' not in events and yellow_crossed(pose, road):
            status = 'yellow_crossed'
        elif margin < -.035 or overlap > FPS:
            status = 'lane_exit'
        camera.update_scene(car.data)
        rgb = camera.render()
        if guard:
            try:
                _, moving = guard.command(rgb)
                steer = driver.steer if moving else 0.
                if guard.adapter.finished and lap.finish is None:
                    status = 'early_neutral'
            except (RuntimeError,ValueError) as exc:
                guard.failure = str(exc)
                guard.held = guard.adapter.stop()
                status,steer,moving = 'protection_stop',0.,False
        elif isinstance(driver, FusionDriver):
            needs_scan = driver.phase in SCAN_PHASES
            points = fusion_scene.scan(car, rng, scale) if needs_scan else np.empty((0,2))
            steer, moving = driver.update(rgb, points)
            laser_frames += int(needs_scan)
        else:
            steer, moving = driver.update(rgb)
        cone_frames += int(bool(driver.cues.get('points')))
        car_frames += int(driver.cues.get('park') is not None)
        changes.setdefault(driver.phase, t)
        if lap.finish is not None and not status and (guard is None or guard.adapter.finished):
            status = ('complete' if not overlap and returned and zone and 'pass_1' in events and
                      'pass_2' in events and driver.phase == 'finish' else 'mission_incomplete')
        if not status and driver.phase == 'find_block' and not moving:
            status = 'block_unresolved'
        if tick == 230*FPS:
            status = 'timeout'
        trace.append(dict(t=t, x=x, y=y, yaw=yaw, gate=gate, phase=driver.phase,
                          active=active, speed_mps=speed, steer_rad=plant.angle,
                          margin_m=margin, obstacle_gap_m=gap,
                          zone_s=zone if zone is not None else t-events['zone_in'] if gate>=8 else None,
                          requested=steer, move=moving, s=driver.distance, lost=driver.lost,
                          speed_code=guard.adapter.speed_code if guard else (98 if moving else 90),
                          line=driver.line, block=driver.block, park=driver.park,
                          shift=driver.shift, outer=driver.outer, cues=driver.cues))
        if record:
            record(car, trace, rgb)
        if status:
            break
        try:
            new = plant.advance(car, steer, moving,guard=guard)
        except (RuntimeError,ValueError) as exc:
            if not guard:
                raise
            guard.failure = str(exc)
            guard.held = guard.adapter.stop()
            status = 'protection_stop'
            break
        speed = hypot(new[0]-x, new[1]-y)*FPS
        lap.update(pose, new, (tick+1)/FPS)
        pose, last_x = new, x
    car.data.ctrl[:] = 0.
    return dict(status=status, total_s=t, gate_times_s=lap.times, gates=lap.gate,
                laser_frames=laser_frames, cone_frames=cone_frames, car_frames=car_frames,
                events=events, phases=changes, pairs=pairs, speed_zone_s=zone,
                overlap_s=total/FPS, longest_overlap_s=longest/FPS,
                min_obstacle_m=min_obstacle, min_margin_m=min_gap, end_x=x, end_y=y,
                lap_times_s=[b-a for a,b in zip(lap.times[::4], lap.times[4::4])],
                elapsed_s=lap.finish-lap.start if status=='complete' else None), trace


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=91)
    parser.add_argument('--outer-first', action='store_true')
    parser.add_argument('--scale', type=float, default=0.)
    parser.add_argument('--fusion', action='store_true', help='Paired camera and laser mission')
    parser.add_argument('--guarded', action='store_true', help='Run onboard checks in closed loop')
    parser.add_argument('--straight-code', type=int, choices=range(98,111), default=98)
    parser.add_argument('--top-speed', type=float, default=.56, help='Simulated m/s at 110')
    parser.add_argument('--open', action='store_true', help='Exclude simulated hall wall reflections')
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.scale <= 1:
        parser.error('--scale must be in [0, 1]')
    if args.open and not args.guarded:
        parser.error('--open requires --guarded')
    if (args.straight_code > 98 and not args.guarded) or not .28 < args.top_speed <= .72:
        parser.error('Use --guarded for acceleration and a top speed in (.28, .72] m/s')
    mode = ('guarded_open' if args.open else 'guarded' if args.guarded else
            'fusion' if args.fusion else 'legacy')
    if args.fusion or args.guarded:
        weights = fusion_weights(args.policy or DEFAULT)
        out = args.out or Path('data/rl/fusion')/mode
    else:
        weights = load_policy(args.policy or RESULTS/'mission.json')
        out = args.out or Path('data/rl/mission_local')
    init_worker(args.fusion or args.guarded)
    try:
        result = episode((weights, args.seed, not args.outer_first, args.scale, out,
                          args.video, mode, args.policy or DEFAULT, args.straight_code, args.top_speed))
    finally:
        camera.close()
        car.close()
    print(result)
    raise SystemExit(0 if result['status']=='complete' else 1)
