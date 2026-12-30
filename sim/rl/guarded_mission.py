"""Closed-loop onboard mission controller in MuJoCo. No ROS, UART or SSH."""
from math import isfinite, tau
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from sim import scene
from src.vehicle import mission_adapter
from src.vehicle.lidar_guard import MISSION_WAIT_NS
from .drive import HZ
from .fusion_policy import DEFAULT


class Guarded:
    """Deliver 7.5 Hz scans and 20 Hz frames to the actual 5 Hz mission adapter."""
    def __init__(self, car, camera, weights, seed, scale, room=True, policy=DEFAULT,
                 straight_code=98):
        # Includes the largest simulated motor variation, not a field measurement.
        self.adapter = mission_adapter.MissionAdapter.from_file(
            policy, straight_code=straight_code, speed_bound=.80 if straight_code>98 else None)
        if tuple(weights) != self.adapter.driver.w or HZ != 30:
            raise ValueError('Expected matching mission weights and 30 Hz actuators')
        self.car, self.camera, self.scale = car, camera, scale
        self.room = room
        for i in range(4):
            car.model.geom(f'hall_wall{i}').group[0] = 0 if room else 2
        self.rng = np.random.default_rng([seed, 871])
        self.time = patch.object(mission_adapter, 'time', self)
        self.tick = 0
        self.now = 0
        self.frames = 0
        self.drops = 0
        self.held = (90,False)
        self.failure = None
        self.last_scan = self.last_motor = self.last_frame = None
        self.pending = None
        self.throttle_ticks = {}
        self.fast_phases = set()

    def __enter__(self):
        self.time.start()
        return self

    def __exit__(self,*_):
        self.time.stop()
        for i in range(4):
            self.car.model.geom(f'hall_wall{i}').group[0] = 2

    def monotonic_ns(self):
        return self.now

    def stamp(self, tick):
        return 3_000_000_000 + round(tick*1e9/HZ)

    def rays(self):
        r = scene.lidar_ranges(self.car.model,self.car.data,beams=1080)
        if self.scale:
            r[self.rng.random(len(r)) < .06*self.scale] = np.inf
            r += self.rng.normal(0,.003*self.scale,len(r))
        return SimpleNamespace(ranges=r,angle_min=0.,angle_increment=tau/len(r),
                               range_min=.05,range_max=12.,scan_time=4/HZ)

    def laser(self,tick):
        # One instantaneous raycast at sweep midpoint, delivered after the
        # remaining two motor periods. Header represents the first beam.
        if tick%4 == 2:
            self.pending = self.rays()
        if tick%4 == 0:
            self.now = self.stamp(tick)
            if self.last_scan is not None and self.now-self.last_scan >= MISSION_WAIT_NS:
                raise RuntimeError('Motor watchdog · 라이다 stale')
            captured = self.stamp(tick-4)
            self.adapter.scan(self.pending if self.pending is not None else self.rays(),
                              captured)
            self.last_scan = captured

    def image(self, tick, rgb):
        self.now = self.stamp(tick)
        if self.camera.dropped > self.drops:
            # The simulator renders a black placeholder on transport loss.
            # Do not manufacture a ROS message or refresh its timestamp.
            self.drops = self.camera.dropped
            return
        self.last_frame = self.now-10_000_000
        self.frames += 1
        frame = cv2.resize(rgb,(640,480),interpolation=cv2.INTER_NEAREST)
        self.held = self.adapter.update(frame,self.last_frame)

    def command(self, rgb):
        if self.tick == 0:
            self.laser(-32)
            for i in range(-30,0):
                self.laser(i)
                if i%3 == 0:
                    self.image(i,rgb)
                    self.image(i+1.5,rgb)
            if not self.adapter.ready or self.held != (90,False):
                raise RuntimeError('Preflight rejected')
        self.laser(self.tick)
        self.image(self.tick,rgb)
        return self.held

    def motor_tick(self, index):
        # Sensor data are checked before the next 30 Hz simulated motor command.
        if index:
            if index%3 == 2:
                self.hold(self.tick-.5)
            self.laser(self.tick)
            if index == 3:
                self.hold(self.tick)
        now = self.stamp(self.tick)
        if (self.last_motor is not None and now-self.last_motor > 120_000_000
                or now-self.last_frame > 120_000_000 or now-self.last_scan >= MISSION_WAIT_NS):
            raise RuntimeError('Motor watchdog')
        self.last_motor = now
        speed = self.adapter.speed_code
        self.throttle_ticks[speed] = self.throttle_ticks.get(speed, 0)+1
        if speed > 98:
            self.fast_phases.add(self.adapter.driver.phase)
        self.tick += 1

    def hold(self, tick):
        # Pose of the nearest motor tick, at most 16.7 ms from capture.
        self.camera.update_scene(self.car.data)
        self.image(tick,self.camera.render())

    def report(self):
        g = self.adapter.guard
        return dict(synthetic_room=self.room, scans=g.scans,close_scans=g.close_scans,
                    speed_ticks=self.throttle_ticks, fast_phases=sorted(self.fast_phases),
                    no_front_scans=g.no_front_scans, path_avoidances=self.adapter.avoidances,
                    frames=self.frames, drops=self.drops, motor_ticks=self.tick, checks=g.checks,
                    min_buffer_m=g.minimum if isfinite(g.minimum) else None,
                    failure=self.failure,neutral=self.adapter.finished and self.held==(90,False))
