"""Render the same competition layouts with the red, green and unlit lenses."""
import argparse
from dataclasses import replace
import json
from math import radians
from pathlib import Path

import cv2
import numpy as np

from sim import scene
from sim.track.build import STOP_X
from . import fusion_scene, local_mission as env, signal_vision
from .drive import Car
from .mission_scene import activate
from .surface import SurfaceCamera


POSES = {'start': .60, 'approach': STOP_X+1.2, 'line': STOP_X+.55, 'stopped': -.64}
STATES = ('off', 'red', 'green')


def _visible(camera, unlit):
    """Score framing separately from classification, including cropped red lenses.

    Difference between two noise-free renders at the same camera tick is
    available only to the evaluator, never to the policy.
    """
    change = cv2.absdiff(camera.renderer.render(), unlit)
    mask = cv2.remap(change, *camera.maps, cv2.INTER_LINEAR).max(axis=2) >= 32
    y, x = np.where(mask)
    return len(x) >= 9 and np.ptp(x) >= 2 and np.ptp(y) >= 2


def check(first, count, images=None):
    """Single-frame errors, with communication loss excluded. No vehicle I/O."""
    if images:
        images.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    car = Car(decorate=env.build_random)
    camera = SurfaceCamera(car.model, 320)
    summary = {pose: {state: dict(correct=0, red=0, green=0, visible=0, detected_visible=0)
                      for state in STATES}
               for pose in POSES}
    errors = []
    try:
        for seed in range(first, first+count):
            d = replace(env.domain(seed, 1.), drop=0.)
            camera.reset(d)
            lamps = scene.lamp_colours(seed)
            for pose, x in POSES.items():
                car.start(x, d.start_m, radians(d.start_deg))
                fusion_scene.apply(car, seed)
                if pose != 'start':
                    activate(car.model, car.data)
                for state in STATES:
                    if state != 'off':
                        scene.set_signal(car.model, 'off')
                        camera.update_scene(car.data)
                        unlit = camera.renderer.render()
                    scene.set_signal(car.model, state, colours=lamps)
                    camera.update_scene(car.data)
                    visible = state != 'off' and bool(_visible(camera, unlit))
                    rgb = camera.render()
                    result = signal_vision.observe(rgb, radians(env.PROFILE['pitch_deg']))
                    detected = [k for k in ('red', 'green') if result[k]]
                    good = detected == ([] if state == 'off' else [state])
                    row = summary[pose][state]
                    row['correct'] += int(good)
                    row['visible'] += int(visible)
                    row['detected_visible'] += int(visible and good)
                    for k in detected:
                        row[k] += 1
                    if not good:
                        errors.append(dict(seed=seed, pose=pose, state=state, visible=visible,
                                           detected=detected))
                    if images and (seed < first+3 or not good):
                        cv2.imwrite(str(images/f'{seed}_{pose}_{state}.png'),
                                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        camera.close()
        car.close()
    return dict(scope='Single RGB frames from four poses. Random camera, light, cones and lenses. '
                      'No transport loss, physical calibration or closed-loop score.',
                first=first, layouts=count, frames=count*len(POSES)*len(STATES),
                by_pose=summary, errors=errors)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--first', type=int, default=3400000)
    p.add_argument('--count', type=int, default=50)
    p.add_argument('--images', type=Path)
    p.add_argument('--out', type=Path, default=Path('data/rl/lamp_conditions/signal.json'))
    args = p.parse_args()
    if args.first < 0 or args.count < 1:
        p.error('Expected a non-negative first seed and at least one layout')
    result = check(args.first, args.count, args.images)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['frames'], 'frames,', len(result['errors']), 'errors')
