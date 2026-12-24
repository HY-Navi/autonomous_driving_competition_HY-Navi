"""ROS-independent measurements for the APC920W and RPLIDAR A1."""
import math

import cv2
import numpy as np


class Timing:
    """Keep ROS timestamps and monotonic receipt times in separate clock domains."""

    def __init__(self, limit_ms, timeout_s):
        self.limit_ms = limit_ms
        self.timeout_s = timeout_s
        self.received = self.stamp = None
        self.count = 0
        self.timed_out = False

    def sample(self, elapsed, ros_ns, stamp_ns):
        events = []
        fields = dict(received_ns=ros_ns, stamp_ns=stamp_ns)
        if self.received is not None:
            fields['arrival_ms'] = round((elapsed - self.received) * 1e3, 3)
            if fields['arrival_ms'] > self.limit_ms:
                events.append('arrival_gap')
        if stamp_ns <= 0:
            events.append('no_stamp')
        else:
            if stamp_ns > ros_ns:
                events.append('future_stamp')
            else:
                fields['age_ms'] = round((ros_ns - stamp_ns) / 1e6, 3)
                if fields['age_ms'] > self.limit_ms:
                    events.append('old')
            if self.stamp is not None:
                fields['stamp_ms'] = round((stamp_ns - self.stamp) / 1e6, 3)
                if stamp_ns <= self.stamp:
                    events.append('stamp_reset')
                elif fields['stamp_ms'] > self.limit_ms:
                    events.append('source_gap')
        self.stamp = stamp_ns if stamp_ns > 0 else None
        self.received = elapsed
        self.timed_out = False
        self.count += 1
        return fields, events

    def check_silence(self, elapsed):
        """Emit one marker even if the stream never starts or never recovers."""
        gap = elapsed - (self.received or 0)
        if not self.timed_out and gap >= self.timeout_s:
            self.timed_out = True
            return 'missing' if self.received is None else 'stale'
        return None


def camera_metrics(frame, previous):
    """Locate large spatial residuals in a 4 x 3 grid. Edges can also trigger them."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 4:
        raise ValueError('invalid camera frame')
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    residual = cv2.absdiff(gray, cv2.medianBlur(gray, 3))
    cells = cv2.resize((residual > 32).astype(np.float32), (4, 3), interpolation=cv2.INTER_AREA)
    row, col = np.unravel_index(cells.argmax(), cells.shape)
    fields = dict(brightness=round(gray.mean(), 2),
                  sharpness=round(cv2.Laplacian(gray, cv2.CV_32F).var().item(), 2),
                  hot_cell=f'{"ABCD"[col]}{row + 1}', hot_pct=round(100 * float(cells.max()), 2))
    events = []
    if fields['hot_pct'] >= 2:
        events.append('pixel_spikes')
    if previous is not None and previous.shape == gray.shape:
        delta = cv2.absdiff(gray, previous)
        fields['change'] = round(delta.mean(), 3)
        if not delta.any():
            events.append('repeat')
        if abs(fields['brightness'] - previous.mean()) > 35:
            events.append('brightness_jump')
    return fields, events, gray


def lidar_metrics(scan):
    """Match the supplied vehicle's 180° forward mounting. Positive is left."""
    d = np.asarray(scan.ranges, dtype=float)
    if (not d.size or not np.isfinite([scan.angle_min, scan.angle_increment,
                                       scan.range_min, scan.range_max]).all()
            or not scan.angle_increment or not 0 <= scan.range_min < scan.range_max):
        raise ValueError('invalid scan geometry')
    angle = (scan.angle_min + np.arange(d.size) * scan.angle_increment) % math.tau - math.pi
    valid = np.isfinite(d) & (d >= scan.range_min) & (d <= scan.range_max)
    front = valid & (np.abs(angle) <= math.radians(18))

    # Only flag single-beam spikes between two mutually consistent neighbors.
    spikes = np.zeros(d.size, dtype=bool)
    # Full revolutions can put the forward beam at the array seam. Some drivers
    # include both -pi and +pi, others omit the repeated endpoint.
    step = abs(scan.angle_increment)
    middle = np.arange(1, d.size - 1)
    if d.size >= 4 and abs(d.size * step - math.tau) < .25 * step:
        middle = np.arange(d.size)
        before, after = (middle - 1) % d.size, (middle + 1) % d.size
    elif d.size >= 5 and abs((d.size - 1) * step - math.tau) < .25 * step:
        middle = np.arange(d.size)
        before, after = middle - 1, middle + 1
        before[0], after[-1] = d.size - 2, 1
    else:
        before, after = middle - 1, middle + 1
    usable = valid[before] & valid[middle] & valid[after]
    middle = middle[usable]
    left, right = d[after[usable]], d[before[usable]]
    spikes[middle] = ((np.abs(left - right) <= 0.08) &
                      (np.abs(d[middle] - (left + right) / 2) > 0.2))
    sectors = np.floor((np.degrees(angle) + 15) / 30).astype(int) % 12
    fields = dict(points=d.size, invalid_pct=round(100 * (1 - valid.mean()), 2),
                  spikes=int(spikes.sum()))
    events = []
    if front.any():
        fields['front_m'] = round(float(d[front].min()), 3)
    if not valid.all():
        worst = np.bincount(sectors[~valid]).argmax()
        fields['invalid_sector_deg'] = (int(worst) * 30 + 180) % 360 - 180
    if fields['invalid_pct'] >= 75:
        events.append('low_returns')
    if spikes.any():
        fields['spike_deg'] = round(float(np.degrees(angle[spikes][0])), 1)
        events.append('range_spike')
    return fields, events, (d, angle, valid, spikes)
