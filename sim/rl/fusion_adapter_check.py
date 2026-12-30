"""Replay a recorded MuJoCo fusion episode through the onboard MissionAdapter.

This tests preflight, projection, 5 Hz actions, 20 Hz holds and phase timeouts.
Uses the current onboard path guard with synthetic wall returns. No device I/O.
"""
import argparse
import csv
import hashlib
import json
from math import radians, tau
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from sim import scene
from src.vehicle import mission_adapter
from . import fusion_scene, local_mission
from .fusion_policy import DEFAULT, FPS, read_policy, steering_code
from .mission_scene import activate
from .road import Road


class ReplayClock:
    """Synthetic capture timestamps; leave process-wide time untouched."""
    now = 3_000_000_000

    def monotonic_ns(self):
        return self.now

    def sample(self, adapter, frame, scan):
        self.stage = 'scan'
        adapter.scan(scan, self.now-135_000_000)
        actions = []
        for i in range(20//FPS):
            self.stage = f'camera_{i}'
            actions.append(adapter.update(frame, self.now-30_000_000))
            self.now += 50_000_000
        return actions


def frames(car, camera, summary, trace):
    seed, scale = summary['seed'], summary['scale']
    d = local_mission.domain(seed, scale)
    Road(d).apply(car.model, camera.renderer)
    for i in range(4):
        car.model.geom(f'hall_wall{i}').group[0] = 0
    lamps = summary.get('lamp_rgba')
    scene.set_signal(car.model, 'green', colours=lamps)
    camera.reset(d)
    car.start(.6, d.start_m, radians(d.start_deg))
    for i, xy in enumerate(summary['cars']):
        index = car.model.body_mocapid[car.model.body(f'mission_car_{i}').id]
        car.data.mocap_pos[index, :2] = xy
    _, cones, block, colours = fusion_scene.apply(car, seed)
    if (not np.allclose(cones, summary['cones']) or not np.allclose(block, summary['block'])
            or colours != summary['colours']):
        raise ValueError('Trace layout differs from current simulation')
    plant = local_mission.Plant(seed, scale)
    rng = np.random.default_rng([seed, 871])
    events = summary['events']
    previous = 'start'
    for tick, row in enumerate(trace):
        t = tick/FPS
        pose = [float(row[key]) for key in ('x', 'y', 'yaw')]
        if not np.allclose(car.pose(), pose, atol=1e-7, rtol=0):
            raise ValueError(f'Trace timing or dynamics differ at {t}s')
        if t == events.get('blockers'):
            activate(car.model, car.data)
            scene.set_signal(car.model, 'red', colours=lamps)
        if t == events.get('green'):
            scene.set_signal(car.model, 'green', colours=lamps)
        camera.update_scene(car.data)
        # Exact inverse of the onboard 2x area downsampling for simulated RGB.
        frame = cv2.resize(camera.render(), (640, 480), interpolation=cv2.INTER_NEAREST)
        r = scene.lidar_ranges(car.model, car.data, beams=1080)
        # The simulator only consumes laser noise samples in these phases.
        if scale and previous in local_mission.SCAN_PHASES:
            r[rng.random(len(r)) < .06*scale] = np.inf
            r += rng.normal(0, .003*scale, len(r))
        scan = SimpleNamespace(ranges=r, angle_min=0., angle_increment=tau/len(r),
                               range_min=.05, range_max=12., scan_time=.135)
        yield t, row, frame, scan, tick+1 < len(trace)
        previous = row['phase']
        if tick+1 < len(trace):
            plant.advance(car, float(row['requested']), row['move'] == 'True')
    # The referee stops at the timing line. The physical adapter uses a
    # distance estimate and can still require an extra tick before neutral.
    if summary['status'] == 'complete':
        for i in range(1, 6):
            pose = plant.advance(car, float(row['requested']), row['move'] == 'True')
            camera.update_scene(car.data)
            frame = cv2.resize(camera.render(), (640, 480), interpolation=cv2.INTER_NEAREST)
            scan.ranges = scene.lidar_ranges(car.model, car.data, beams=1080)
            command = yield t+i/FPS, None, frame, scan, False
            if command is None:
                break
            row = dict(requested=command[0],move=str(command[1]))


def replay(policy, samples):
    adapter = mission_adapter.MissionAdapter(policy)
    clock = ReplayClock()
    stats = dict(preflight=False, ticks=0, action_matches=0, phase_matches=0,
                 applied_action_matches=0,
                 hold_matches=0, first_difference=None, rejection=None, finish_stop_s=None)
    stats['extra_ticks'] = 0
    with patch.object(mission_adapter, 'time', clock):
        command = None
        while True:
            try:
                t, row, frame, scan, applied = samples.send(command)
            except StopIteration:
                break
            try:
                if not stats['preflight']:
                    for _ in range(FPS):
                        if any(a != mission_adapter.NEUTRAL for a in clock.sample(adapter, frame, scan)):
                            raise RuntimeError('Non-neutral action in preflight')
                    if not adapter.ready:
                        raise RuntimeError('Preflight did not complete')
                    stats['preflight'] = True
                actions = clock.sample(adapter, frame, scan)
            except (RuntimeError, ValueError) as exc:
                stats['rejection'] = dict(t=t, phase=adapter.driver.phase, stage=clock.stage,
                                          reason=str(exc), latched=adapter.finished)
                break
            phase = adapter.driver.phase
            if row is None:
                stats['extra_ticks'] += 1
                if adapter.finished:
                    stats['finish_stop_s'] = t
                    break
                command = (adapter.driver.steer,actions[0][1])
                continue
            expected = ((steering_code(float(row['requested']), local_mission.FIT), True)
                        if row['move'] == 'True' else mission_adapter.NEUTRAL)
            held = all(a == actions[0] for a in actions)
            stats['ticks'] += 1
            stats['action_matches'] += int(actions[0] == expected)
            # local_mission.simulate logs its terminal output but breaks before plant.advance.
            stats['applied_action_matches'] += int(applied and actions[0] == expected and held)
            stats['phase_matches'] += int(phase == row['phase'])
            stats['hold_matches'] += int(held)
            if not stats['first_difference'] and (actions[0] != expected or phase != row['phase'] or not held):
                stats['first_difference'] = dict(t=t, expected=expected, actual=actions,
                                                 expected_phase=row['phase'], actual_phase=phase)
            if adapter.finished:
                stats['finish_stop_s'] = t
                break
            if not applied and stats['first_difference']:
                break
    return stats


def check(folder, path=DEFAULT):
    summary = json.loads((folder/'summary.json').read_text())
    if summary.get('mode') != 'fusion':
        raise ValueError('Expected a fusion rollout folder')
    with (folder/'trace.csv').open(newline='') as stream:
        trace = list(csv.DictReader(stream))
    if not trace or (len(trace)-1)/FPS != summary['total_s']:
        raise ValueError('Incomplete trace')
    for tick, row in enumerate(trace):
        active = tick/FPS >= summary['events'].get('blockers', float('inf'))
        if (float(row['t']) != tick/FPS or row['active'] != str(active)
                or row['move'] not in ('True', 'False')):
            raise ValueError(f'Invalid trace at tick {tick}')
    policy = read_policy(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    local_mission.init_worker(True)
    try:
        samples = frames(local_mission.car, local_mission.camera, summary, trace)
        stats = replay(policy, samples)
    finally:
        local_mission.camera.close()
        local_mission.car.close()
    return dict(seed=summary['seed'], inner_first=summary['inner_first'], policy=path.name,
                policy_sha256=digest, simulation_status=summary['status'],
                trace_ticks=len(trace), applied_ticks=len(trace)-1, **stats,
                scope='Open-loop playback of logged actions. Synthetic timestamps, one 5 Hz '
                      'image and scan held for four 20 Hz callbacks, first sample repeated '
                      'for preflight. Stop commands compared as neutral. Applied counts '
                      'exclude the final unapplied simulator output. No sensor latency '
                      'measurement, ROS or hardware. Includes synthetic wall returns and '
                      'the onboard path guard. Up to five extra simulated '
                      'ticks after a completed trace check the neutral request separately.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--policy', type=Path, default=DEFAULT)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = check(args.folder, args.policy)
    path = args.out or args.folder/'adapter_check.json'
    path.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    path.write_text(text+'\n')
    print(text)
