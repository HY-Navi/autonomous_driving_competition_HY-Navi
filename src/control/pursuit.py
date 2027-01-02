"""Pure pursuit steering from a lane target, with a rate limit and corner slowing.

Takes the result of src.perception.lane.LaneFinder and returns physical units:
steering in radians and rear wheel speed as the byte the car takes, 90 to 119.
Nothing here knows about
MuJoCo, ROS or the 90/98 command bytes, so the simulator and the car can share it.

Reference: Aninnom/ERICAR ericar_driver/lane_driving.py. Dropped from that file
for now: the corner_hold that steers a fixed arc on odometry, the lost-line
search, and the zigzag slow zone. Kept: pure pursuit alone while a target
exists, the per-frame jump guard and the output rate limit.
"""
import math


# The speed byte the car takes: 90 stops the rear wheels, 119 is as fast as it
# can be asked to go. It is an offset scale, not a proportional one, so halving
# the speed means halving `speed - SPEED_STOP`, never halving the byte.
SPEED_STOP, SPEED_MAX = 90, 119


def clip(value, low, high):
    return float(max(low, min(high, value)))


class PurePursuit:
    """One lane result per call to update(); state is only the smoothing."""

    def __init__(self, wheelbase, *, max_steer=0.35, base_speed=SPEED_MAX, corner_speed=SPEED_MAX,
                 slow_curvature=(0.35, 1.10), steering_rate=3.5, steering_jump=0.20,
                 jump_frames=3, lost_speed=97, steer_scale=1.06,
                 corner_hold=True, corner_steer=0.345, corner_angle=math.pi / 2,
                 corner_curvature=1.20, corner_start_steer=0.12, corner_distance=1.9,
                 arm_seconds=9.0, rearm_seconds=2.0, recover_frames=5, turn_sign=1,
                 straight_curvature=0.50, hold_gain=0.6, hold_trim=0.08,
                 entry_bias=0.0, creep_speed=0.05):
        self.wheelbase, self.max_steer = wheelbase, max_steer
        self.base_speed, self.corner_speed = base_speed, corner_speed
        self.slow_curvature, self.steering_rate = slow_curvature, steering_rate
        self.steering_jump, self.jump_frames = steering_jump, jump_frames
        self.lost_speed, self.steer_scale = lost_speed, steer_scale
        self.use_hold, self.corner_steer = corner_hold, corner_steer
        self.hold_exhausted = False
        self.corner_angle, self.corner_curvature = corner_angle, corner_curvature
        self.corner_start_steer, self.corner_distance = corner_start_steer, corner_distance
        self.arm_seconds, self.rearm_seconds = arm_seconds, rearm_seconds
        self.recover_frames = recover_frames
        # Which way the track turns: +1 all left, -1 all right, 0 both ways.
        # The ORDA loop is driven anticlockwise and every one of its four
        # corners is a left turn, so a hold that wants to steer right is reading
        # something that is not a corner. On 2026-12-31 one did: entering the
        # two lane section the finder locked onto the passing bay, a right hand
        # angle went in as the peak, and the car held 0.345 rad of right lock -
        # steering byte 130, which is what the log shows - until it left the mat
        # 5.77 m into the lap. Steering is positive to the left, as the byte
        # conversion in src/control/command.py has it.
        self.turn_sign = turn_sign
        self.straight_curvature = straight_curvature
        self.hold_gain, self.hold_trim = hold_gain, hold_trim
        self.entry_bias, self.creep_speed = entry_bias, creep_speed
        self.steering = 0.0      # accepted target angle, before the rate limit
        self.output = 0.0        # what actually went to the wheels
        self.suspect = 0
        self.clock = 0.0
        self.hold = None         # dict(turn, distance, steer) while holding a corner
        # A corner was seen recently, so a hold may start. The window has to span
        # entry to sight loss, which is 1.5 m of travel, about 5 s at corner speed.
        self.armed_until = -1e9
        self.rearm_at = -1e9     # no new hold before this, to not restart in one corner
        self.peak_steer = 0.0    # strongest angle this corner, see corner_hold

    # corner_speed defaults to base_speed, so the car does not slow for a corner
    # at all. It does not need to. Holding a steady angle at full speed and
    # measuring what the car actually traces, against the same angle at byte 98:
    #
    #     17.6 deg   0.910 m at byte 98   0.875 m at byte 119   1.42 m/s2
    #     18.9 deg   0.813 m              0.802 m               1.50 m/s2
    #     19.8 deg   0.793 m              0.766 m               1.56 m/s2
    #
    # The radius does not grow with speed, so the tyres are nowhere near letting
    # go, and the corner the lane asks for is 0.905 m. What used to make a flat
    # out corner impossible was the lookahead, not grip; see
    # LaneFinder.follow_speed. With that capped, a lap with no slowdown anywhere
    # is both faster and tidier than one with it: 1.135 m/s against 0.863, and
    # 75 mm of worst offset against 172 mm.
    #
    # The curvature ramp is left in place and still shapes `entry_bias`; set
    # corner_speed below base_speed to bring the slowdown back.

    # The car takes steering as a byte, 45 to 135 with 90 straight, at 30 Hz, and
    # the serial bridge clamps each write to 15 units of change (src/vehicle/
    # wasd_receiver.py MAX_STEP). Reading 45 units as the full 0.35 rad lock, one
    # unit is 0.00778 rad, so 15 units a command is 3.5 rad/s. steering_rate is set
    # there so the controller never asks for more than the bridge will pass on: if
    # it did, the bridge would quietly cut the command and the loop would act on an
    # angle the wheels never took. Measured before this, 4.0 rad/s asked for 17.1
    # units. If the car turns out to reach full lock well before 45 units, this can
    # rise, but that has to be measured on the car, not guessed from the simulator.

    def geometric(self, forward, error):
        """Angle that puts the rear axle on an arc through the target point.

        steer_scale corrects the bicycle model for this car's parallel steering:
        both front wheels take one angle, so the measured radius came out 6 %
        larger than atan(wheelbase / radius) predicts at every angle tested.
        """
        return math.atan2(self.steer_scale * 2 * self.wheelbase * error,
                          forward ** 2 + error ** 2)

    def corner_hold(self, lane, dt, yaw_rate, velocity):
        """Steer a fixed arc on odometry once a corner takes the lines out of view.

        Pure pursuit handles corner entry well, because both lines are still in
        frame there. Halfway round a 0.905 m corner they leave a camera that sees
        0.52 m to 1.6 m ahead and the lane result goes invalid for the rest of the
        turn. So the hold does not try to drive the whole corner: it starts only
        when sight is actually lost, holds the angle measured to trace that radius,
        and gives the camera back control the moment it sees the lane again.

        Starting on curvature instead was tried and cut every corner: curvature
        passes any sensible threshold about 0.9 m before the arc begins, so the
        car turned in early. Every corner here is 90 degrees at one radius, so one
        angle serves all four; ERICAR needed two because its corners differed.

        `corner_steer` is deliberately tighter than the 0.307 rad measured to
        trace the 0.905 m lane centre. A pure arc keeps whatever error it started
        with, and the car always starts the hold a little wide, so the nominal
        angle leaves it wide for the rest of the corner. Over 900 frames, worst
        offset and frames with a line touched:

            0.307 rad (17.6 deg)   97 mm   98 frames
            0.330 rad (18.9 deg)   78 mm   56 frames
            0.340 rad (19.5 deg)   70 mm    6 frames
            0.350 rad (20.1 deg)   64 mm    0 frames

        0.350 is the steering joint limit, where hold_gain can only ever trim the
        angle down, so the default leaves a little room to correct either way.
        """
        if not self.use_hold:
            return False
        curvature = lane.get('curvature', 0.0) if lane['valid'] else 0.0
        if self.hold is None:
            # Nothing bends where the divider is painted. It runs the length of
            # the bottom straight and nowhere else, so a curvature reading there
            # is the passing bay being read as a bend, not a corner arriving.
            # Letting it arm cost a run: see turn_sign above. A hold already
            # under way is left to finish on its own terms.
            if lane.get('divider'):
                return False
            armed = self.clock <= self.armed_until
            if curvature >= self.corner_curvature and self.clock >= self.rearm_at:
                if not armed:
                    self.peak_steer = 0.0
                self.armed_until, armed = self.clock + self.arm_seconds, True
            # Keep the strongest angle of this corner, not the latest one. In the
            # last frames before sight goes the finder often returns one line in
            # the wrong place, and that collapses the live angle: measured here,
            # +0.272 rad fell to +0.066 over the four frames before the loss, which
            # is below any sane gate and leaves no direction to hold.
            # Keep the sign the corner started with. No corner on this track
            # reverses, so a steering angle the other way is a misread, and letting
            # it set the peak points the whole hold the wrong way.
            #
            # Only lock once the peak means something. Locking on any non zero value
            # let a stray -0.020 rad freeze the direction for a whole corner, and
            # every real angle of that corner, up to +0.280, was then refused: the
            # hold never armed, the car ran straight on at the top right corner and
            # off the mat. Below the gate the larger magnitude simply wins.
            locked = abs(self.peak_steer) >= self.corner_start_steer
            same_way = not locked or self.steering * self.peak_steer > 0
            # And the way the track turns, which the sign rule above cannot
            # supply: it keeps one corner consistent, but the first reading of
            # a corner sets what it is consistent with, so a misread arriving
            # first takes the whole hold with it. On a loop that only ever
            # turns one way that first reading is checkable.
            on_track = not self.turn_sign or self.steering * self.turn_sign > 0
            if armed and same_way and on_track and abs(self.steering) > abs(self.peak_steer):
                self.peak_steer = self.steering
            if lane['valid'] or not armed or abs(self.peak_steer) < self.corner_start_steer:
                return False
            self.hold = dict(turn=0.0, distance=0.0, seen=0,
                             steer=math.copysign(self.corner_steer, self.peak_steer))
        self.hold['turn'] += abs(yaw_rate) * dt
        self.hold['distance'] += abs(velocity) * dt
        # Wait for a few good frames before trusting the camera again: one stray
        # valid frame mid-corner is usually a single line found in the wrong
        # place. `corner_min_turn` used to be the second half of that guard, and
        # it has been removed: it read the integral of a yaw rate this car cannot
        # measure. There is no encoder and no IMU, so the rate comes from the
        # commanded steering and an ASSUMED speed, and if RAD_PER_SPEED_UNIT is
        # out by two the integral fills at half the true rate and the gate opens
        # after the car has really turned 120 degrees rather than 60. Nothing in
        # the loop would notice.
        #
        # What the gate was actually for is separating a real hand-back from a
        # misread, and the camera already says which is which. Inside one hold,
        # measured: 31 frames, 18 of them valid, their curvature spanning 0.003
        # to 4.614. The 4.6 readings are the bad single lines; the four frames
        # that end the hold read 0.029, 0.023, 0.021, 0.003. Two populations a
        # hundred times apart, so any threshold between them does the same job.
        # Swept from 0.05 to 2.50, every lap came out identical to three decimal
        # places. That is what a robust parameter looks like, and it is the
        # opposite of entry_bias, where 0.02 passed, 0.03 failed and 0.04 passed.
        #
        # The hold is also shorter now, because it ends when the lane really is
        # back rather than when the integral says so: hand-back at 10.5 degrees
        # of turn, where the old gate would have carried it to 60. Lap time is
        # unchanged, 89.1 s against 89.3 s.
        #
        # Kept from the old tuning, which the gate's removal does not touch:
        # base_speed is the fastest the car can be asked to go, not a tuned
        # value. Once curvature_ramp took the car's own yaw rate into account
        # there was no limit left to find, 29.0 laps with 172 mm to spare
        # against the 250 mm that fails, and 119 is the whole range the speed
        # byte has. Past that the car runs off the inside: 75 and 85 both failed
        # at the first corner, and a looser corner_steer of 0.307 or 0.320 did
        # not save them.
        frame_id = lane.get('frame_id')
        if frame_id is None or frame_id != self.hold.get('last_frame'):
            self.hold['last_frame'] = frame_id
            flat = (lane['valid'] and lane.get('boundary_confirmed', True)
                    and lane.get('curvature', 0.0) <= self.straight_curvature)
            self.hold['seen'] = self.hold['seen'] + 1 if flat else 0
        recovered = self.hold['seen'] >= self.recover_frames
        exhausted = (self.hold['turn'] >= self.corner_angle
                     or self.hold['distance'] >= self.corner_distance)
        if exhausted and not recovered and 'boundary_confirmed' in lane:
            self.hold_exhausted = True
            return True
        if recovered or exhausted:
            self.hold = None
            self.armed_until, self.peak_steer = -1e9, 0.0
            self.rearm_at = self.clock + self.rearm_seconds
            if not recovered:
                self.steering = 0.0   # ran out of corner blind: do not re-enter on a stale angle
            return False
        return True

    def driven_curvature(self, yaw_rate, velocity):
        """Curvature the car is on right now, from odometry: kappa = omega / v."""
        return abs(yaw_rate) / max(abs(velocity), self.creep_speed)

    def curvature_ramp(self, lane, yaw_rate=0.0, velocity=0.0):
        """0 on a straight, 1 once the corner is as tight as a corner here gets.

        The lane's own curvature describes the road ahead, and the road ahead
        straightens before the car does. Measured leaving the top left corner at
        19 rad/s: with the car still turning and the camera reporting a +500 mm
        error, the fit had reached up the left straight and read 0.00, so the car
        took the corner exit at full speed. The lookahead grows with speed, so it
        went from 0.78 m to 1.24 m, and that same +500 mm error then asked for
        half the steering, 0.180 rad against 0.282. That is the swing wide onto
        the left straight.

        Odometry already says what the car is doing, so take whichever curvature
        is the larger: the car cannot be on a straight while it is turning.
        """
        low, high = self.slow_curvature
        curvature = max(lane.get('curvature', 0.0),
                        self.driven_curvature(yaw_rate, velocity))
        return clip((curvature - low) / (high - low), 0.0, 1.0)

    def update(self, lane, dt, yaw_rate=0.0, velocity=0.0):
        if self.hold_exhausted:
            return 0.0, SPEED_STOP
        self.clock += dt
        ramp = self.curvature_ramp(lane, yaw_rate, velocity)
        if lane['valid']:
            # Aim `entry_bias` nearer the straight while the lane ahead curves, to
            # put off turn in. Pure pursuit turns in early by construction: the
            # target sits on the arc before the car reaches it, and measured here
            # the car left the straight 0.215 m before the arc began and cut 68 mm
            # inside. The bias only shrinks the error, never flips its sign.
            error = lane['error']
            if self.entry_bias:
                error -= math.copysign(min(abs(error), self.entry_bias * ramp), error)
            desired = clip(self.geometric(lane['forward'], error),
                           -self.max_steer, self.max_steer)
            # Ignore a single frame that jumps: the car moves about 1 cm per frame,
            # so a large step is the line count changing, not the car moving.
            if abs(desired - self.steering) > self.steering_jump and self.suspect < self.jump_frames:
                self.suspect += 1
            else:
                self.suspect, self.steering = 0, desired

        holding = self.corner_hold(lane, dt, yaw_rate, velocity)
        if self.hold_exhausted:
            return 0.0, SPEED_STOP
        # Slow on the curvature that is visible, not on the steering already applied,
        # which only grows once the corner has started.
        speed = self.base_speed - ramp * (self.base_speed - self.corner_speed)
        if holding:
            speed = self.corner_speed
        elif not lane['valid']:
            speed = self.lost_speed

        if holding:
            wanted = self.hold['steer']
            # Trim the fixed arc by what the camera still sees. A pure arc keeps
            # whatever offset and heading error it started with and lets it grow:
            # measured, the car left the hold 113 mm wide. The lane result is only
            # trusted for a small correction here, never for the angle itself,
            # because mid-corner it is often one line found in the wrong place.
            if lane['valid'] and lane.get('boundary_confirmed', True) and self.hold_gain:
                wanted += clip(self.hold_gain * lane['error'],
                               -self.hold_trim, self.hold_trim)
        elif not lane['valid'] and 'boundary_confirmed' in lane:
            # Between observations keep the angle that was actually being sent.
            # The separate blind-frame watchdog still limits this continuation.
            wanted = self.output
        else:
            wanted = self.steering
        step = self.steering_rate * dt
        self.output = clip(self.output + clip(wanted - self.output, -step, step),
                           -self.max_steer, self.max_steer)
        return self.output, speed
