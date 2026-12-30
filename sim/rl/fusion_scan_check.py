"""Check the Jetson front guard at recorded MuJoCo poses, without device access."""
import argparse
from collections import Counter
import csv
import json
from math import cos, sin, tau
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from sim import scene
from src.vehicle.lidar_guard import MIN_FRONT_M, assess
from . import fusion_scene, local_mission
from .mission_scene import activate
from .road import Road


BEAMS = 1080


def summarize(rows):
    counts = Counter(scan.reason for _, _, scan in rows)
    passing = counts['dense'] + counts['distributed']
    return dict(frames=len(rows), accepted=passing, near=counts['near'],
                coverage_rejected=len(rows)-passing-counts['near'],
                nearest_m=min((scan.nearest for _, _, scan in rows
                               if scan.nearest is not None), default=None),
                reasons=dict(counts))


def replay(car, camera, summary, trace, *, room=False):
    seed = summary['seed']
    domain = local_mission.domain(seed, summary['scale'])
    Road(domain).apply(car.model, camera.renderer)
    if room:
        # Only for a counterfactual coverage check. Do not change the policy's inputs.
        for i in range(4):
            car.model.geom(f'hall_wall{i}').group[0] = 0
    car.start()
    for i, xy in enumerate(summary['cars']):
        index = car.model.body_mocapid[car.model.body(f'mission_car_{i}').id]
        car.data.mocap_pos[index, :2] = xy
    _, cones, block, _ = fusion_scene.apply(car, seed)
    if not np.allclose(cones, summary['cones']) or not np.allclose(block, summary['block']):
        raise ValueError('Trace layout differs from current simulation')
    start = summary['events'].get('blockers')
    active = False
    base = car.data.joint('base').qpos
    samples, close = [], []
    first_rejection = None
    for row in trace:
        t = float(row['t'])
        if (row['active'] == 'True') != (start is not None and t >= start):
            raise ValueError('Inconsistent blocker activation time')
        if row['active'] == 'True' and not active:
            activate(car.model, car.data)
            active = True
        yaw = float(row['yaw'])
        base[:2] = float(row['x']), float(row['y'])
        base[3:] = cos(yaw/2), 0., 0., sin(yaw/2)
        mj.mj_forward(car.model, car.data)
        ranges, ids = scene.lidar_ranges(car.model, car.data, beams=BEAMS, diagnostic_ids=True)
        scan = assess(SimpleNamespace(
            ranges=ranges,
            angle_min=0., angle_increment=tau/BEAMS, range_min=.05, range_max=12.))
        phase = row['phase']
        if not first_rejection and scan.reason not in ('dense','distributed'):
            first_rejection = dict(t=t,phase=phase,reason=scan.reason,nearest_m=scan.nearest)
        if scan.reason == 'near':
            indices = np.flatnonzero(ranges == scan.nearest)
            index = min(indices,key=lambda j:abs(j-BEAMS//2))
            hit = car.model.geom(ids[index]).name
            if (not samples or samples[-1][2].reason != 'near' or samples[-1][1] != phase
                    or close[-1]['object'] != hit):
                close.append(dict(phase=phase, first_s=t, object=hit,nearest_m=scan.nearest, frames=0))
            close[-1]['last_s'] = t
            close[-1]['frames'] += 1
            close[-1]['nearest_m'] = min(close[-1]['nearest_m'], scan.nearest)
        samples.append((t, phase, scan))
    if not samples or samples[-1][0] != summary['total_s']:
        raise ValueError('Incomplete trace')
    phases = dict.fromkeys(phase for _, phase, _ in samples)
    return dict(seed=seed, inner_first=summary['inner_first'], beams=BEAMS,
                near_threshold_m=MIN_FRONT_M, simulation_status=summary['status'],
                synthetic_room=room, first_rejection=first_rejection,
                scope='Independent planar raycasts on the logged trajectory, without '
                      'noise, dropouts or sensor age. A rejection would end '
                      'a live run. Later samples describe hypothetical poses only.',
                overall=summarize(samples),
                phases={phase: summarize([r for r in samples if r[1] == phase])
                        for phase in phases},
                near_intervals=close)


def check(folder, *, room=False):
    summary = json.loads((folder/'summary.json').read_text())
    if summary.get('mode') != 'fusion':
        raise ValueError('Expected a fusion rollout folder')
    local_mission.init_worker(True)
    try:
        with (folder/'trace.csv').open(newline='') as stream:
            return replay(local_mission.car, local_mission.camera, summary, csv.DictReader(stream),
                          room=room)
    finally:
        local_mission.camera.close()
        local_mission.car.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Fusion rollout containing summary.json and trace.csv')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--room', action='store_true', help='Include reflections from synthetic walls')
    args = parser.parse_args()
    report = check(args.folder, room=args.room)
    path = args.out or args.folder/('scan_room.json' if args.room else 'scan_check.json')
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report['overall'], report['near_intervals'])
