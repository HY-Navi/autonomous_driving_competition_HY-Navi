"""Offline, descriptive motion estimates from the two archived camera runs."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.measure.motion import read
from .adaptive import HEIGHT

WHEELBASE = .27
LIDAR_X = .28  # metres forward of the rear axle, from the URDF
PITCH = np.deg2rad(26.866)


def register(reference, current, initial=(0., 0., 0.)):
    """Point-to-line ICP of two ordered planar scans, current into reference."""
    tangent = np.roll(reference, 3, axis=0) - np.roll(reference, -3, axis=0)
    length = np.linalg.norm(tangent, axis=1)
    keep = np.isfinite(reference).all(axis=1) & (length > .025) & (length < .29)
    normals = tangent[keep, ::-1] * [1., -1.] / length[keep, None]
    target = reference[keep]
    source = current[np.isfinite(current).all(axis=1)]
    if min(len(target), len(source)) < 100:
        raise ValueError('Insufficient valid scan points')
    index = cv2.flann_Index(target.astype('f'), dict(algorithm=1, trees=1))
    x, y, yaw = initial
    for step in range(15):
        c, s = np.cos(yaw), np.sin(yaw)
        p = source @ np.array([[c, s], [-s, c]]) + [x, y]
        match, dist = index.knnSearch(p.astype('f'), 1, params={'checks': 16})
        j = match[:, 0]
        error = ((target[j]-p)*normals[j]).sum(axis=1)
        keep = (dist[:, 0] < .15**2) & (abs(error) < (.10 if step < 3 else .04))
        n = normals[j[keep]]
        if len(n) < 100:
            raise ValueError('Insufficient matched points')
        jac = np.c_[n, p[keep, 0]*n[:, 1]-p[keep, 1]*n[:, 0]]
        w = 1 / np.sqrt(1+(error[keep]/.016)**2)
        update, _, rank, _ = np.linalg.lstsq(jac*w[:, None], error[keep]*w, rcond=None)
        if rank < 3:
            raise ValueError('Unobservable planar motion')
        x, y, yaw = np.array([x, y, yaw]) + update
        if np.linalg.norm(update) < 1e-5:
            break
    return np.array([x, y, yaw]), len(n), float(np.median(abs(error[keep])))


def serial(folder):
    commands = [row for row in read(folder/'motor.csv') if row['live'] == 'True']
    drive = [r for r in commands if int(r['speed']) != 90]
    if not drive or any(int(r['speed']) != 98 for r in drive):
        raise ValueError('Expected one code-98 drive')
    t0 = int(drive[0]['before_ns'])
    t = np.array([(int(r['before_ns'])-t0)*1e-9 for r in drive])
    if np.any((np.diff(t) <= 0) | (np.diff(t) > .12)):
        raise ValueError('Discontinuous serial timestamps')
    codes = np.array([int(r['steer']) for r in drive])
    delays = {}
    for row in drive:
        stamp = int(row['captured_ns'])
        delays.setdefault(stamp, (int(row['before_ns'])-stamp)/1e6)
    summary = dict(writes=len(t), elapsed_s=t[-1], code_range=[int(codes.min()), int(codes.max())],
                   unique_frames=len(delays),
                   image_to_write_ms_p50_p95=np.percentile(list(delays.values()), [50, 95]).tolist())
    return t0, t, codes, summary


def scan_motion(folder, t0):
    scans = read(folder/'scans.csv')
    ranges = np.load(folder/'ranges.npy', allow_pickle=False)
    points, times = [], []
    for row in scans:
        i, n = int(row['start']), int(row['count'])
        r = ranges[i:i+n].astype(float)
        r[(r < .3) | (r > 8) | ~np.isfinite(r)] = np.nan
        angle = float(row['angle_min']) + np.arange(n)*float(row['angle_increment']) + np.pi
        points.append(r[:, None]*np.c_[np.cos(angle), np.sin(angle)]+[LIDAR_X, 0])
        # ROS header to Jetson monotonic clock, approximate rotation midpoint.
        ns = int(row['rx_ns'])-int(row['ros_ns'])+int(row['header_ns'])
        times.append((ns-t0)*1e-9+.5*float(row['scan_time']))
    pose = (0., 0., 0.)
    rows = []
    for a, b, t, u in zip(points, points[1:], times, times[1:]):
        if not .06 < u-t < .25:
            raise ValueError('Unexpected scan interval')
        pose, count, residual = register(a, b, pose)
        rows.append([.5*(u+t), u-t, *list(pose/(u-t)), count, residual])
    return np.asarray(rows).T


def front_trend(folder, t0):
    """Same-sensor check on an uninterrupted run of front minima in the straight."""
    rows = read(folder/'camera.csv')
    t = np.array([(int(r['frame_ns'])-t0)/1e9 for r in rows])
    d = np.array([float(r['front_m'] or 'nan') for r in rows])
    pick = (t >= 2.) & (t < 6.7)
    # Each scan can be reused across multiple camera frames.
    pick &= np.r_[True, np.diff(d) != 0]
    x, y = t[pick], d[pick]
    if len(x) < 10 or not np.all(np.isfinite(y)) or np.max(abs(np.diff(y))) > .2:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    return dict(samples=len(x), approach_mps=-slope, rms_m=np.std(y-slope*x-intercept))


def fit(t, dt, curvature, writes, codes):
    """Effective lag includes vehicle motion, sensor timing and scan distortion."""
    y = np.arctan(WHEELBASE*curvature)
    rows = []
    for ms in range(0, 401, 10):
        samples = t[:, None] + dt[:, None]*np.linspace(-.5, .5, 11) - ms/1000
        # The last transmitted packet is held until the next one.
        indices = np.searchsorted(writes, samples, side='right') - 1
        if indices.min() < 0 or samples.max() > writes[-1]:
            raise ValueError('Unbracketed scan interval')
        x = 90-codes[indices].mean(axis=1)
        if np.ptp(x) < 10:
            raise ValueError('Insufficient steering variation')
        gain, trim = np.polyfit(x, y, 1)
        rms = float(np.std(y-gain*x-trim))
        rows.append((rms, ms, gain, trim, 90-x))
    rms, ms, gain, trim, equivalent_codes = min(rows, key=lambda row: row[0])
    near = [r[1] for r in rows if r[0] <= 1.1*rms]
    return dict(lag_ms=ms, gain_rad_per_code=gain, intercept_rad=trim, rms_rad=rms,
                within_10pct_rms_ms=[min(near), max(near)]), equivalent_codes


def ground(p):
    """Nominal pinhole projection, used only for camera consistency checks."""
    focal = 240*np.sqrt(3)
    u, v = (320-p[:, 0])/focal, (p[:, 1]-240)/focal
    c, s = np.cos(PITCH), np.sin(PITCH)
    z = HEIGHT/(s+v*c)
    return np.c_[.387245+z*(c-v*s), u*z]


def flow(a, b):
    mask = np.zeros_like(a)
    mask[210:430, 100:540] = 255
    p = cv2.goodFeaturesToTrack(a, 180, .0004, 10, mask=mask, blockSize=5)
    if p is None:
        return None
    q, v, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None)
    r, w, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None)
    good = ((v*w).ravel() > 0) & (np.linalg.norm((r-p)[:, 0], axis=1) < 1.2)
    if good.sum() < 10:
        return None
    start, end = ground(p[good, 0]), ground(q[good, 0])
    centre = .5*(start+end)
    # Small yaw and forward translation only, rear axle reference.
    jac = np.zeros((2*len(centre), 2))
    jac[::2, 0] = 1
    jac[::2, 1] = -centre[:, 1]
    jac[1::2, 1] = centre[:, 0]
    y = (start-end).ravel()
    weight = np.ones(len(y))
    for _ in range(4):
        z = np.linalg.lstsq(jac*weight[:, None], y*weight, rcond=None)[0]
        error = np.linalg.norm((y-jac@z).reshape(-1, 2), axis=1)
        weight = np.repeat(1/np.sqrt(1+(error/.003)**2), 2)
    return z


def optical(folder, t0=None):
    frames = read(folder/'frames.csv')
    decoded, data = 0, []
    previous = [None, None]
    for i, row in enumerate(frames):
        path = (folder/row['file']).resolve()
        if row['status'] != 'saved' or not path.is_file():
            continue
        if path.parent != (folder/'frames').resolve() or path.suffix.lower() != '.png':
            raise ValueError('Invalid archived frame path')
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (480, 640):
            raise ValueError('Invalid archived frame')
        decoded += 1
        ns = int(row['rx_ns'])-int(row['ros_ns'])+int(row['header_ns'])
        if t0 is None:
            t0 = ns
        now = (ns-t0)*1e-9
        item = previous[i % 2]
        if item and .075 < now-item[0] < .125:
            result = flow(item[1], image)
            if result is not None:
                data.append([.5*(now+item[0]), *list(result/(now-item[0]))])
        previous[i % 2] = (now, image)
    t, speed, yaw = np.asarray(data).T
    sections = {}
    for name, pick in [('low_yaw', abs(yaw) < .05), ('left', yaw > .12)]:
        pick &= t >= 2
        if pick.any():
            sections[name] = dict(pairs=int(pick.sum()), median_mps=float(np.median(speed[pick])),
                                  median_yaw_rad_s=float(np.median(yaw[pick])))
    return dict(listed=len(frames), decoded=decoded, pairs=len(t), sections=sections)


def analyze(root):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(11)
    first = root/'drive-20261229-180238-785437'
    second = root/'drive-20261229-180753-446427'
    t0, writes, codes, _ = serial(first)
    t, dt, vx, vy, yaw, matches, err = scan_motion(first, t0)
    still = t < 0
    steady = (t >= 1.25) & (t < 6.7)
    turning = t >= 6.7
    use = steady | turning
    if np.any(vx[use] < .08):
        raise ValueError('No reliable forward motion')
    k = yaw[use]/vx[use]
    model, cmd = fit(t[use], dt[use], k, writes, codes)
    curve, _ = fit(t[turning], dt[turning], yaw[turning]/vx[turning], writes, codes)
    bins = []
    for lo, hi in ((50, 54), (55, 59), (60, 64), (65, 69), (70, 79), (80, 87), (88, 93)):
        pick = (np.rint(cmd) >= lo) & (np.rint(cmd) <= hi)
        if pick.any():
            bins.append(dict(codes=[lo, hi], count=int(pick.sum()), median_k_per_m=np.median(k[pick]),
                             median_deg=np.median(np.degrees(np.arctan(WHEELBASE*k[pick])))))
    stats = dict(scans=len(t)+1, median_period_ms=1000*np.median(dt),
                 min_matches=int(matches.min()), median_error_mm=1000*np.median(err),
                 stationary_abs_mps_p95=np.percentile(abs(vx[still]), 95),
                 lateral_abs_mps_p95=np.percentile(abs(vy[use]), 95),
                 straight_mps_p10_p50_p90=np.percentile(vx[steady], [10, 50, 90]).tolist(),
                 turn_mps_p10_p50_p90=np.percentile(vx[turning], [10, 50, 90]).tolist(),
                 start_above_0_08_s=float(t[(t > 0) & (vx > .08)][0]))
    return dict(speed_code=98, scan_registration=stats, fit=model, turn_only_fit=curve,
                observed_bins=bins, front_trend=front_trend(first, t0),
                flow_250=optical(first, t0), flow_522=optical(second),
                serial_by_run={p.parent.name: serial(p.parent)[3]
                               for p in sorted(root.glob('drive-*/motor.csv'))})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/rl/jetson/measure'))
    parser.add_argument('--out', type=Path, default=Path('data/rl/dynamics/dynamics.json'))
    args = parser.parse_args()
    report = analyze(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report)
