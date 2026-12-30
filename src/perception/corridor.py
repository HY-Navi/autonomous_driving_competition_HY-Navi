"""The way through the cone corridor, read from one lidar scan.

Neither MuJoCo nor ROS appears here. The input is a plain sequence of ranges in
metres, exactly as in obstacle.py, so the same code runs on simulator scans now
and on the car's /scan topic later. Lengths are metres, angles radians, + is to
the left.

What the scan sees of a cone
----------------------------
The laser sweeps at 26.0 cm and the cones are 35 cm tall, so the beam crosses
each one 4.1 cm wide and a cone comes back as a short arc of beams: 34 of them
at 0.4 m, 9 at 3 m (sim/fixtures/build.py). That is the whole reason the cones
were built tall. The clustering is obstacle.py's, unchanged, with a wider
half_angle: the corridor's mouth is abeam of the car while it is still on the
straight, and the beams that find it are the ones the obstacle finder throws
away on purpose.

Why gates and not cones
-----------------------
The course is a corridor, not a row of gates (sim/fixtures/README.md), but the
way through it is still found by pairing a cone on one wall with the cone
opposite: the midpoint of such a pair is on the centreline whatever shape the
walls make, and it needs no knowledge of which wall is which. Two cones are a
pair when they are the right distance apart and nothing stands between them,
which is what keeps two cones of the same wall, 0.35 m apart, from being read
as a gate, and what keeps the red lane cone from pairing with anything.

The midpoints are then chained: a link is allowed between two of them when they
are close enough and the line between them does not pass near a cone, so a
chain cannot leak sideways through a wall. The longest chain is the way
through. Nothing here knows a coordinate on the track, how many cones there
are, or which way the corridor turns.
"""
import math

from .obstacle import ObstacleFinder


# The lidar sits 0.145 m ahead of base_link and base_link midway between the
# axles of a 0.270 m wheelbase, so the laser is this far ahead of the rear
# axle. Pure pursuit measures from the rear axle and so does lane.py, so
# everything this module returns is moved back to that frame.
AXLE_TO_LIDAR = 0.280

# A cluster wider than this is not a cone. At the scan plane a cone is 4.1 cm
# across; an obstacle vehicle's lidar housing is 7 cm. The limit is loose
# because two cones never merge into one cluster at this spacing and because
# the point is to drop walls and people, not to tell cones from cars.
CONE_SPREAD = 0.12

# Cone centres across the corridor. It is built 0.80 m wall to wall and flares
# to 0.88 at the two mouths; a pair found across a diagonal reads a little
# wider still. Below the lower bound is two cones of the same wall.
#
# The width came off the team's photo of the real course and is good to about
# 0.1 m, so the range is wide on purpose: it has to hold whatever the tape
# measure says on the day without being touched.
WIDTH = (0.55, 1.15)

# Two midpoints belong to the same chain if they are no further apart than
# this. Along the corridor they come about 0.35 m apart, one per cone.
LINK = 0.58

# A link that passes closer than this to a cone is crossing a wall.
WALL = 0.22

# A midpoint this close to a cone is not in open space: the pair that made it
# has something standing between them.
BETWEEN = 0.24

# A cone of a wall has the next cone of that wall about CONE_PITCH away, 0.35 m
# as the course is built. Something with nothing else that close to it is not
# part of a wall and may not make a gate with one: the traffic light's post
# stands 0.16 m outside the top straight's outer line and comes back at the
# scan plane, 0.71 m from the corridor's first cone, which is a plausible gate
# width. Measured, that phantom gate sat right in front of the car as it came
# down the straight to the mouth, and because it was the nearest gate it
# anchored the chain and hid the real way through.
NEIGHBOUR = 0.45


class CorridorFinder:
    """Cones, gates and the way through, all in the rear axle frame.

    reach: how far to look. The corridor is 2.4 m end to end and only the next
        couple of gates matter, so a short reach keeps the far wall of a bend
        from pairing with the near one.
    half_angle: how far either side of straight ahead to keep beams. Wide
        enough to hold the mouth in view while the car is still on the lane
        beside it, and wide enough to keep a cone the car has just drawn
        level with. That second one is not a nicety: a cone pairs only when
        both it and its partner have another cone of their own wall nearby,
        and at the last gate of the corridor the partner's own neighbour is
        the cone the car has just passed. At 110 degrees that cone drops out
        of the scan, the last gate with it, and the car turns out of the
        corridor 0.2 m early, which there is no room for. The real lidar
        turns all the way round, so there is nothing to pay for this.
    """

    def __init__(self, *, reach=2.6, half_angle=math.radians(150),
                 spread=CONE_SPREAD, width=WIDTH, link=LINK, wall=WALL,
                 between=BETWEEN, neighbour=NEIGHBOUR, near_weight=0.5,
                 axle=AXLE_TO_LIDAR, finder=None):
        self.reach, self.spread = reach, spread
        self.width, self.link, self.wall, self.between = width, link, wall, between
        self.neighbour, self.near_weight = neighbour, near_weight
        self.axle = axle
        self.finder = finder or ObstacleFinder(reach=reach, half_angle=half_angle)

    def cones(self, ranges):
        """Cone centres as (forward, left) from the rear axle, nearest first.

        The cluster is the near face of the cone, not its centre, but the
        error that leaves is under a centimetre at this size and it is the
        same on both walls, so it cancels in a midpoint.
        """
        return [(o.distance + self.axle, o.offset)
                for o in self.finder.find(ranges) if o.spread <= self.spread]

    def gates(self, cones):
        """Midpoints of every facing pair, as (forward, left, width).

        A pair is two cones of a wall, the right distance apart, with nothing
        between them. Cones of one wall are too close together to pair, and a
        pair straddling a wall has that wall's cones sitting on its midpoint.
        Everything the scan found is still used to judge what is between a
        pair, even the returns that cannot make one.
        """
        low, high = self.width
        walls = [c for c in cones
                 if any(o is not c and math.dist(c, o) <= self.neighbour for o in cones)]
        found = []
        for i, a in enumerate(walls):
            for b in walls[i + 1:]:
                span = math.dist(a, b)
                if not low <= span <= high:
                    continue
                middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                if any(math.dist(middle, c) < self.between for c in cones):
                    continue
                found.append((middle[0], middle[1], span))
        return found

    def look(self, ranges):
        """One scan to (cones, way), both in the rear axle frame.

        The controller wants the cones as well as the way: a corridor is
        cones either side of the car, and that is how it knows it is in one.
        """
        cones = self.cones(ranges)
        gates = [g for g in self.gates(cones) if g[0] > 0.0]
        return cones, self._chain([(g[0], g[1]) for g in gates], cones)

    def way(self, ranges):
        """The way through, as [(forward, left)] from the nearest end.

        Empty when no chain of gates can be made. One gate on its own is a
        way of length one: that is what a mouth looks like from close up, and
        it is enough to aim at.
        """
        return self.look(ranges)[1]

    def _links(self, nodes, cones):
        """Which midpoints may follow which, as a list of neighbour sets."""
        near = [set() for _ in nodes]
        for i, a in enumerate(nodes):
            for j in range(i + 1, len(nodes)):
                b = nodes[j]
                if math.dist(a, b) > self.link:
                    continue
                if self._crosses(a, b, cones):
                    continue
                near[i].add(j)
                near[j].add(i)
        return near

    def _crosses(self, a, b, cones):
        """True if the line from a to b passes near a cone, so through a wall."""
        for step in range(1, 5):
            t = step / 5
            point = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            if any(math.dist(point, c) < self.wall for c in cones):
                return True
        return False

    def _chain(self, nodes, cones):
        """The nearest run of linked midpoints, nearest end first.

        Of the runs that are more than one gate long, the one that starts
        nearest the car is the way the car is on. Two rules that look more
        sensible are worse, and both were tried against the simulator:
        taking the longest run jumps a metre sideways between frames, because
        the gates deep in the corridor chain into something longer than the
        one the car is about to drive into and the two swap places as cones
        come and go; scoring length against distance does the same, more
        rarely and less predictably. Length decides nothing here. A single
        stray pair cannot win either, because one gate is not a run.

        A lone gate is still returned when that is all there is, because that
        is what a mouth looks like from close up.
        """
        if not nodes:
            return []
        near = self._links(nodes, cones)
        runs = [self._furthest(nodes, near, start) for start in range(len(nodes))]
        chains = [r for r in runs if len(r) > 1]
        if not chains:
            return [min(nodes, key=lambda n: math.hypot(*n))]
        best = min(chains, key=lambda r: min(math.hypot(*nodes[i]) for i in r))
        if math.hypot(*nodes[best[0]]) > math.hypot(*nodes[best[-1]]):
            best = best[::-1]
        return [nodes[i] for i in best]

    @staticmethod
    def _furthest(nodes, near, start):
        """Walk the links from `start` and return the route to the far end.

        Dijkstra on the link lengths, then the node whose shortest route is
        the longest one. On a chain that is simply the other end; on the
        tangle a bend sometimes makes, it is the end of the longest way
        through it, which is the behaviour wanted.
        """
        reach, back, todo = {start: 0.0}, {}, {start}
        while todo:
            here = min(todo, key=reach.get)
            todo.discard(here)
            for other in near[here]:
                step = reach[here] + math.dist(nodes[here], nodes[other])
                if step < reach.get(other, math.inf) - 1e-9:
                    reach[other], back[other] = step, here
                    todo.add(other)
        end = max(reach, key=reach.get)
        route = [end]
        while route[-1] in back:
            route.append(back[route[-1]])
        return route[::-1]

    @staticmethod
    def _length(nodes, route):
        return sum(math.dist(nodes[a], nodes[b]) for a, b in zip(route, route[1:]))


def aim_at(way, lookahead):
    """The point on the way to steer at, as (forward, left).

    The way is a handful of gate midpoints, so the aim point is taken along
    the lines between them rather than at a midpoint itself: at 0.35 m
    spacing, jumping from one to the next would step the steering every time
    a gate goes by.

    While the whole way is still further off than the lookahead, which is
    what the mouth looks like from the lane, the aim point is the first gate
    brought in to the lookahead circle on the same bearing. Returning the gate
    itself instead asks pure pursuit for the arc that reaches it, and that arc
    is far too open for a mouth square on to the lane: from the turn in point
    it works out at 0.87 m where the car has to trace 0.56, so the car turned
    in late, crossed the mouth shallow and ran wide into the far wall, 24 mm
    inside its foot. Shrinking the lookahead rather than the bearing is the
    usual way to say "the same way, but now".
    """
    if not way:
        return None
    first = math.hypot(*way[0])
    if first >= lookahead or len(way) == 1:
        if first > lookahead > 0:
            return way[0][0] * lookahead / first, way[0][1] * lookahead / first
        return way[0]
    for a, b in zip(way, way[1:]):
        if math.hypot(*b) >= lookahead:
            return _cross(a, b, lookahead)
    return way[-1]


def _cross(a, b, radius):
    """Where the segment a..b leaves the circle of `radius` about the car."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    span = dx * dx + dy * dy
    if span < 1e-12:
        return b
    # |a + t(b - a)| = radius, taking the root inside the segment.
    along = (a[0] * dx + a[1] * dy) / span
    half = (radius * radius - (a[0] * a[0] + a[1] * a[1])) / span + along * along
    if half <= 0:
        return b
    t = max(0.0, min(1.0, -along + math.sqrt(half)))
    return a[0] + dx * t, a[1] + dy * t
