"""Obstacles in one 360 degree lidar scan, in car coordinates.

Neither MuJoCo nor ROS appears here. The input is a plain sequence of ranges in
metres, so the same code runs on simulator scans now and on the car's /scan
topic later. Lengths are metres, angles radians, + is to the left, exactly as
in lane.py.

What the scan plane actually sees
---------------------------------
The lidar sweeps at 26.0 cm above the mat. Nothing painted on the track is up
there, and neither are the signs or the traffic light: a bare lap of the
simulated track returns zero beams from any pose. The lidar is a pure obstacle
sensor on this track, with no background to subtract.

The obstacle vehicles are the same model car as ours (OT page 57 photographs
them, lidar and camera fitted). Their bodywork tops out at 21.5 cm, so the only
part of one that reaches our scan plane is its own lidar housing: 215 to 270 mm
above the mat, about 7 cm across. Measured in the simulator, an obstacle comes
back as

    3.9 m   1 beam        1.9 m   3 beams
    0.9 m   5 beams       0.5 m   7 beams

and nothing else. So an obstacle is a small cluster, never a vehicle shaped
wall, and the scan says nothing about how wide or how long the thing is. What
it does say, accurately, is where the other car's centreline is: the housing
sits 14.5 cm ahead of that car's rear axle midpoint and dead centre across it.

Because one beam is a real detection here, a single frame cannot be trusted.
Callers should require the same cluster on several frames in a row before
acting on it; count_seen() keeps that count.

Beam order
----------
/scan order, which the real car and sim/scene.py share: index 0 points at the
car's rear and index 180 straight ahead, the laser frame being the base_link
frame turned through pi (sim/vehicle/README.md). So for a 360 beam scan

    bearing, + to the left = index - 180 degrees

and a scan of a different length is scaled to the same rule.
"""
import math


# Half the car's width is 9.5 cm. A cluster centred inside this corridor is in
# the way; outside it the car can hold its line. The margin is deliberately
# small because the corridor is compared against the other car's centreline,
# not against its edge, and that car is 19 cm wide too.
CORRIDOR = 0.22

# Beyond this the puck is a single beam at best and the bearing is coarse.
REACH = 3.5

# Closer than this is the car's own bumper, or a bad return.
NEAREST = 0.12


class Obstacle:
    """One cluster of beams, placed in the car's frame.

    distance: metres straight ahead of the lidar, along the car's heading.
    offset: metres to the left of the car's centreline, negative to the right.
    bearing: radians from straight ahead, + to the left.
    beams: how many beams made the cluster.
    spread: metres between the two outermost points of the cluster.
    """

    __slots__ = ('distance', 'offset', 'bearing', 'beams', 'spread')

    def __init__(self, distance, offset, bearing, beams, spread):
        self.distance, self.offset, self.bearing = distance, offset, bearing
        self.beams, self.spread = beams, spread

    @property
    def range(self):
        """Straight line distance to the cluster centre."""
        return math.hypot(self.distance, self.offset)

    def __repr__(self):
        return (f'Obstacle({self.distance:.2f} m ahead, {self.offset:+.2f} m across, '
                f'{self.beams} beams)')


class ObstacleFinder:
    """Turn a scan into the obstacles in front of the car.

    reach, nearest: the range window to keep, in metres.
    half_angle: how far either side of straight ahead to look. The default 60
        degrees covers the next lane over at the distance the car reacts from
        and still ignores the slalom cones left standing in the infield, which
        sit abeam of the bottom straight.
    gap: two neighbouring beams belong to the same obstacle if their points are
        no further apart than this.
    """

    def __init__(self, *, reach=REACH, nearest=NEAREST,
                 half_angle=math.radians(60), gap=0.12):
        self.reach, self.nearest = reach, nearest
        self.half_angle, self.gap = half_angle, gap

    def points(self, ranges):
        """Keep the usable returns ahead, as (bearing, distance, offset) tuples.

        A bad return is inf, nan, non positive, or outside the range window.
        Real lidars report all of those; so does the simulator.
        """
        count = len(ranges)
        if count < 8:
            raise ValueError(f'a scan needs beams, got {count}')
        step = 2 * math.pi / count
        kept = []
        for index, value in enumerate(ranges):
            if value is None or value != value or value <= 0 or math.isinf(value):
                continue
            if not self.nearest <= value <= self.reach:
                continue
            # Index 0 is the rear, so half a turn puts straight ahead at 0.
            bearing = (index - count / 2) * step
            if abs(bearing) > self.half_angle:
                continue
            kept.append((bearing, value * math.cos(bearing), value * math.sin(bearing)))
        kept.sort()
        return kept

    def find(self, ranges):
        """Every obstacle ahead, nearest first.

        Beams are grouped by how far apart their points fall, not by how far
        apart their indices are, so a wide cluster close up and a one beam
        cluster far away are both found with the same setting.
        """
        groups, run = [], []
        for point in self.points(ranges):
            if run and math.dist(point[1:], run[-1][1:]) > self.gap:
                groups.append(run)
                run = []
            run.append(point)
        if run:
            groups.append(run)
        found = [self._cluster(group) for group in groups]
        found.sort(key=lambda o: o.distance)
        return found

    def blocking(self, ranges, *, corridor=CORRIDOR, reach=None):
        """The nearest obstacle in the car's own path, or None.

        corridor: half width of the path, in metres, measured from the car's
            centreline to the obstacle's centreline.
        reach: look no further than this, overriding the finder's own reach.
            The car wants a short horizon to decide with and a long one to
            watch the next lane with, and both come from the same scan.
        """
        for obstacle in self.find(ranges):
            if reach is not None and obstacle.distance > reach:
                break
            if abs(obstacle.offset) <= corridor:
                return obstacle
        return None

    @staticmethod
    def _cluster(group):
        bearings = [p[0] for p in group]
        ahead = [p[1] for p in group]
        across = [p[2] for p in group]
        spread = max(math.dist(a[1:], b[1:]) for a in group for b in group)
        return Obstacle(sum(ahead) / len(group), sum(across) / len(group),
                        sum(bearings) / len(group), len(group), spread)


def count_seen(previous, obstacle, *, moved=0.35):
    """Count frames in a row that found the same obstacle.

    previous: the (count, distance) this returned last frame, or None.
    obstacle: this frame's obstacle, or None.
    moved: how far the obstacle may travel between frames and still count as
        the same one. At 1.15 m/s and 30 Hz the car closes 4 cm a frame, so
        this is loose enough for a beam or two dropping in and out and tight
        enough to restart on a different object.

    One beam is a real detection at this scan height, so a lone frame is not
    enough to swerve on. Pass the result back in next frame.
    """
    if obstacle is None:
        return None
    if previous is None or abs(obstacle.distance - previous[1]) > moved:
        return 1, obstacle.distance
    return previous[0] + 1, obstacle.distance
