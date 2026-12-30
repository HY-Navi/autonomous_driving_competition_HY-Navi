"""Short first-lap MuJoCo rollouts. Only the referee and reset use track geometry."""
from dataclasses import replace
from math import atan2, cos, pi, sin

import numpy as np

from sim.track.build import BAY_HALF, LINE, PITCH, START_Y
from . import local_mission as env
from .course import EDGES, HALF_AXLE
from .fusion_policy import BASE_POLICY, FusionDriver
from .local_policy import clip
from .mission_path import LOW, rear
from .road import Road

SCENARIOS = ('entry', 'recover', 'exit', 'regular')
HORIZON = 54
# Evaluation only. Keep the original training and validation draws unchanged.
APPROACH_HORIZON = 100


def init_worker():
    env.init_worker(True)


class LaneRoad(Road):
    """Perturb the ends of individual painted dashes without changing mesh topology."""
    def __init__(self, domain):
        super().__init__(domain)
        self.seed = domain.seed

    def _paint(self):
        white, yellow = super()._paint()
        rng = np.random.default_rng([self.seed, 8302])
        for i in range(0, len(yellow.vertices), 4):
            (x0, y0), _, (x1, y1), _ = yellow.vertices[i:i+4]
            a, b = rng.uniform(-.018, .018, 2)
            yellow.vertices[i:i+4] = [(x0+a, y0), (x1+b, y0), (x1+b, y1), (x0+a, y1)]
        return white, yellow


def start(road, scenario, rng):
    """Set the rear axle pose, converting it to the chassis origin for Car.start."""
    u = rng.uniform
    if scenario == 'entry':
        a = 1.5*pi - u(.95, 1.32)
        radius = road.radius + u(-.015, .055)
        x, y = -road.a + radius*cos(a), road.center_y-road.b + radius*sin(a)
        yaw = a + pi/2 + u(-.06, .02)
    elif scenario == 'approach':
        # Same offset and yaw draws as entry, but on the preceding straight.
        y = road.center_y-road.b + u(1.25, 1.45)
        x = -road.a-road.radius - u(-.015, .055)
        yaw = -pi/2 + u(-.06, .02)
    elif scenario == 'recover':
        x, y, yaw = u(-1.65, -.9), LOW-u(.23, .32), 0.
    elif scenario == 'exit':
        x, y, yaw = u(.92, 1.32), LOW-u(.10, .22), u(-.04, .04)
    elif scenario == 'regular':
        x, y, yaw = -road.a+u(.12, .4), road.start_y+u(-.03, .03), pi+u(-.04, .04)
    else:
        raise ValueError(f'Unknown lane scenario {scenario}')
    return env.car.start(x+HALF_AXLE*cos(yaw), y+HALF_AXLE*sin(yaw)-START_Y, yaw-pi)


def reference(road, pose):
    x, y = rear(pose)
    # Nearest point on the rectangle defining the rounded lane centre.
    u = x - clip(x, -road.a, road.a)
    v = y - road.center_y
    v -= clip(v, -road.b, road.b)
    tangent = atan2(u, -v)
    delta = pose[2] - tangent
    return road.distance(x, y), atan2(sin(delta), cos(delta)), tangent


def fully_out(road, pose):
    """A full exit requires all sampled body edges to leave both lanes."""
    x, y, yaw = pose
    c, s = cos(yaw), sin(yaw)
    edge = road.black/2 + LINE
    for u, v in EDGES:
        a, b = x+c*u-s*v, y+s*u+c*v
        extra = PITCH if abs(a) <= BAY_HALF and b < LOW else 0.
        if -edge <= road.distance(a, b) <= edge+extra:
            return False
    return True


def rollout(job):
    """Return segment reward and diagnostics. Call init_worker once per process."""
    lane_policy, seed, scenario, scale = job
    car, camera = env.car, env.camera
    d = env.domain(seed, scale)
    road = LaneRoad(d)
    road.apply(car.model, camera.renderer)
    # Isolate steering from transport failures in this curriculum only.
    # Full mission evaluation still uses its sampled camera drop probability.
    camera.reset(replace(d, drop=0.))
    rng = np.random.default_rng([seed, 8301])
    # Include the pale yellow seen when both red and green saturate in field images.
    blue = rng.uniform(.55, .9) if rng.random() < .5 else rng.uniform(.025, .5)
    yellow = car.model.geom('yellow_dashes').rgba[:3]
    original = yellow.copy()
    yellow[:] = (1., rng.uniform(.91, 1.) if blue > .5 else .8, blue)
    env.scene.set_signal(car.model, 'green', colours=env.scene.lamp_colours(seed))
    pose = start(road, scenario, rng)
    env.fusion_scene.apply(car, seed)
    plant = env.Plant(seed, scale)
    driver = FusionDriver(env.fusion_weights(BASE_POLICY), env.PROFILE['pitch_deg'], env.CRUISE,
                          lane_policy=lane_policy)
    driver.change('lap_1')
    error, heading, tangent = reference(road, pose)
    errors = [error]
    progress = cost = 0.
    status = None
    approach = scenario == 'approach'
    horizon = APPROACH_HORIZON if approach else HORIZON
    if approach:
        straight = rear(pose)[1] - (road.center_y-road.b)
        crossed = False
    for step in range(1, horizon+1):
        camera.update_scene(car.data)
        previous = driver.steer
        driver.steer = clip(driver.lane(camera.render()), -.34, .34)
        if driver.lost:
            status = 'lane_lost'
            break
        x, y = rear(pose)
        pose = plant.advance(car, driver.steer, True)
        if approach:
            crossed |= env.yellow_crossed(pose, road)
        a, b = rear(pose)
        progress += (a-x)*cos(tangent) + (b-y)*sin(tangent)
        error, heading, tangent = reference(road, pose)
        errors.append(error)
        cost += 6*abs(error) + abs(heading) + .45*abs(driver.steer-previous)
        if plant.contact or fully_out(road, pose):
            status = 'obstacle_contact' if plant.contact else 'lane_exit'
            break
    car.data.ctrl[:] = 0.
    yellow[:] = original
    # Penalise early departures and the final offset without rewarding a lucky
    # crossing of the target centreline at a large heading angle.
    reward = (4*progress - 8*cost/horizon + 12*(abs(errors[0])-abs(error))
              - 3*abs(heading) - (12 if status else 0))
    if status is None:
        aligned = abs(error) <= .06 and abs(heading) <= .16 and progress > 1.4
        if approach:
            x, y = rear(pose)
            aligned = aligned and x >= -road.a+.60 and abs(y-LOW) <= .06
        status = 'complete' if aligned else 'off_target'
    # A failed observation consumes a camera tick but advances no physics.
    advanced = len(errors)-1
    mean_error = sum(map(abs, errors[1:]))/advanced if advanced else abs(errors[0])
    result = dict(seed=seed, scenario=scenario, scale=scale, steps=step, status=status,
                reward=reward, progress_m=progress, lost_frames=int(status == 'lane_lost'),
                advanced_steps=advanced, dropped_frames=camera.dropped,
                camera_drop_probability=camera.domain.drop,
                min_error_m=min(errors), max_error_m=max(errors), end_error_m=error,
                start_error_m=errors[0], mean_abs_error_m=mean_error,
                end_heading_rad=heading, yellow_blue=blue)
    if approach:
        result.update(straight_m=straight, end_x_from_tangent_m=rear(pose)[0]+road.a,
                      crossed_yellow=crossed)
    return result
