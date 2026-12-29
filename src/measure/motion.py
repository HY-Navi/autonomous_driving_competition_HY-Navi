"""Offline camera-free speed and equivalent steering from one stationary wall."""
import argparse
import csv
from math import atan, degrees, radians
from pathlib import Path

import numpy as np

from .common import json_file, same_boot, write_csv
from .odometry import fit_wall, motion


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def pulse(path):
    rows = [r for r in read(path) if r['event'] == 'write']
    times = [int(r['before_ns']) for r in rows]
    cmds = [(int(r['steer']), int(r['speed'])) for r in rows]
    drive = [i for i, (angle, speed) in enumerate(cmds) if speed > 90]
    if (not drive or drive[0] == 0 or drive[-1]+1 == len(rows)
            or any(b <= a for a, b in zip(times, times[1:]))):
        raise ValueError('중립으로 시작하고 끝나는 전진 로그가 필요합니다.')
    first, end = drive[0], drive[-1]+1
    speed = cmds[first][1]
    if (any(v != speed for _, v in cmds[first:end]) or
            any(t != (90, 90) for t in cmds[:first]+cmds[end:]) or
            any(times[i+1]-times[i] > 120_000_000 for i in drive)):
        raise ValueError('단일 속도 주행이 아니거나 송신 공백이 있습니다.')
    steer = cmds[end-1][0]
    start = next((i for i in drive if cmds[i][0] != 90), end)
    if any(cmds[i][0] != steer for i in range(start, end)) or start == first:
        raise ValueError('직진 후 단일 조향만 지원합니다.')
    return times[first], times[start], times[end], speed, steer


def line(x, y):
    m, b = np.polyfit(x, y, 1)
    rms = float(np.mean((y - (m*x+b))**2)**.5)
    return float(m), float(b), rms


def estimate(samples, timing):
    begin, change, finish, speed, steer = timing
    if len(samples) < 5:
        raise ValueError('유효한 벽 표본이 부족합니다.')
    t = np.array([(rx-begin)/1e9 for rx, _ in samples])
    shift, duration = (change-begin)/1e9, (finish-begin)/1e9
    dt = np.diff(t)
    if min(dt) <= 0 or max(dt) > .35 or t[0] > .3 or duration-t[-1] > .3:
        raise ValueError('스캔 누락 또는 시간 순서 오류')
    travel = np.array([motion(a[1], b[1])[0] for a, b in zip(samples, samples[1:])])
    s = np.r_[0., np.cumsum(travel)]
    yaw = np.array([w.yaw_rad for _, w in samples])
    if (np.abs(np.diff(yaw)) > radians(10)).any() or (abs(travel) > dt*1.6+.04).any():
        raise ValueError('벽 전환 또는 불연속 움직임 의심')
    result = dict(speed=speed, steer=steer, scans=len(samples),
                  scan_period_ms=float(np.median(dt)*1000), max_gap_ms=float(max(dt)*1000),
                  yaw_response_lag_ms=None, warnings=[])

    def segment(lo, hi):
        mask = (t >= lo) & (t <= hi)
        x, z, y = t[mask], s[mask], yaw[mask]
        if len(x) < 4 or x[-1]-x[0] < .4 or z[-1]-z[0] < .08:
            raise ValueError('안정 구간 표본 또는 이동량 부족')
        v, _, err = line(x, z)
        k, b, noise = line(z, y)
        if v <= 0 or err > .018 or noise > radians(1.) or (np.diff(z) < -.025).any():
            raise ValueError('정속·일정 곡률 구간으로 보기 어렵습니다.')
        return dict(mps=v, equivalent_deg=degrees(atan(.270*k)),
                    distance_m=float(z[-1]-z[0]), speed_fit_rms_m=err,
                    yaw_fit_rms_deg=degrees(noise)), k, b

    straight, k0, b0 = segment(.5, shift-.04)
    result['straight'] = straight
    if steer != 90:
        turn, k1, b1 = segment(shift+.5, duration-.04)
        result['turn'] = turn
        result['delta_deg'] = turn['equivalent_deg'] - straight['equivalent_deg']
        # Intersection of two yaw-vs-path regressions estimates the equivalent
        # delay of the entire vehicle + sensor chain, not the servo dead time.
        if abs(result['delta_deg']) < 2 or result['delta_deg']*(90-steer) <= 0:
            result['warnings'].append('weak_or_reversed_turn')
        elif np.any(np.diff(s[t >= .5]) <= 0):
            result['warnings'].append('non_monotone_travel')
        else:
            cross = (b0-b1)/(k1-k0)
            late = t >= .5
            lag = float(np.interp(cross, s[late], t[late])-shift)
            if (0 <= lag <= .5 and cross < s[-1] and
                    max(dt) <= .25 and len(t[(t >= shift-.3) & (t <= shift+.5)]) >= 4):
                result['yaw_response_lag_ms'] = lag*1000
            else:
                result['warnings'].append('unresolved_response')
    return result


def observations(root, begin, end):
    ranges = np.load(root/'ranges.npy', allow_pickle=False, mmap_mode='r')
    samples, audit = [], []
    for row in read(root/'scans.csv'):
        rx = int(row['rx_ns'])
        if not begin <= rx < end:
            continue
        i, n = int(row['start']), int(row['count'])
        record = dict(rx_ns=rx, elapsed_s=(rx-begin)/1e9, rear_m=None, yaw_deg=None,
                      rms_m=None, count=None, rejection='')
        if i < 0 or n <= 0 or i+n > len(ranges):
            raise ValueError('라이다 범위 배열 오류')
        try:
            w = fit_wall(ranges[i:i+n], *(float(row[k]) for k in
                         ('angle_min', 'angle_increment', 'range_min', 'range_max')))
            samples.append((rx, w))
            record.update(rear_m=w.rear_m, yaw_deg=degrees(w.yaw_rad), rms_m=w.rms_m, count=w.count)
        except ValueError as exc:
            record['rejection'] = str(exc)
        audit.append(record)
    return samples, audit


def check(root):
    samples, audit = observations(root, 0, float('inf'))
    if len(samples) < 10 or len(samples) < .8*len(audit):
        raise ValueError('벽 정지 점검 실패 · 유효한 정면 벽 표본이 부족합니다.')
    ts = np.array([rx for rx, _ in samples])
    result = dict(scans=len(audit), valid=len(samples),
                  period_ms=float(np.median(np.diff(ts))/1e6),
                  rear_std_mm=float(np.std([w.rear_m for _, w in samples])*1000),
                  yaw_std_deg=float(np.std([degrees(w.yaw_rad) for _, w in samples])))
    json_file(root/'stationary.json', result)
    return result


def analyze(root, motor, out):
    checked = same_boot(root, motor)
    timing = pulse(motor)
    begin, _, end, _, _ = timing
    samples, audit = observations(root, begin, end)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'motion.json').exists():
        raise ValueError('이미 분석됨 · --out으로 새 경로 지정')
    write_csv(out/'wall.csv', audit)
    if not samples or len(samples) < .8*len(audit):
        raise ValueError('같은 시각에 전방 벽을 관측한 유효 표본 80% 미만')
    result = estimate(samples, timing)
    if not checked:
        result['warnings'].append('boot_id_missing')
    result.update(boot_checked=checked, rejected=len(audit)-len(samples),
                  source=str(root), motor=str(motor))
    json_file(out/'motion.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, help='scans.csv와 ranges.npy가 있는 폴더')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--motor', type=Path)
    mode.add_argument('--check', action='store_true', help='정지 상태의 벽 관측 품질 확인')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    try:
        print(check(args.root) if args.check else analyze(args.root, args.motor, args.out or args.motor.parent))
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))
