"""Show matching camera poses with and without the indoor surface treatment."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from sim.track.build import START_Y
from .drive import Car
from .optics import Optics
from .road import Road
from .stress import Stress
from .surface import Surface, SurfaceCamera, decorate


def render(seeds, changed, width):
    car = Car(decorate=decorate if changed else None)
    camera = (SurfaceCamera if changed else Optics)(car.model, width)
    images = []
    try:
        for seed in seeds:
            d = (Surface if changed else Stress).sample(seed)
            road = Road(d)
            road.apply(car.model, camera.renderer)
            camera.reset(d)
            car.start(-1.48, road.start_y-START_Y+d.start_m, np.deg2rad(d.start_deg))
            camera.update_scene(car.data)
            images.append(camera.render())
    finally:
        camera.close()
        car.close()
    return np.vstack(images)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, nargs='+', default=[180000, 180001, 180002])
    p.add_argument('--width', type=int, choices=(320, 640), default=640)
    p.add_argument('--out', type=Path, default=Path('data/rl/surface/preview.png'))
    args = p.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    pair = [render(args.seeds, use_surface, args.width) for use_surface in (False, True)]
    Image.fromarray(np.hstack(pair)).save(args.out)
    print(args.out)
