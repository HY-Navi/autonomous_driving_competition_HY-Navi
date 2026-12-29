"""Offline estimates from external video. Never sends motor commands."""
import argparse
from collections import defaultdict
import csv
import json
from math import atan2, degrees, hypot, isfinite
from pathlib import Path
from statistics import median


STEERING = ('trial', 'wheel', 'steer', 'command_ms', 'sync_error_ms', 'time_ms', 'angle_deg')
SPEED = ('trial', 'speed', 'distance_m', 'entry_ms', 'exit_ms')


def init(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, columns in [('steering.csv', STEERING), ('speed.csv', SPEED)]:
        path = root / name
        if not path.exists():
            with path.open('x', encoding='utf-8-sig', newline='') as f:
                csv.writer(f).writerow(columns)


def read(path, columns):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError(f'{path} needs {columns}')
        for row in reader:
            if None in row or any(row[c] is None for c in columns):
                raise ValueError(f'{path} line {reader.line_num}: column count')
            yield {c: row[c].strip() for c in columns}


def number(value):
    x = float(value)
    if not isfinite(x):
        raise ValueError('Expected a finite number')
    return x


def wheel_heading(rear, front):
    """Mathematical angle from image right, positive CCW. Use unmirrored video."""
    dx, dy = front[0] - rear[0], rear[1] - front[1]
    if hypot(dx, dy) < 10:
        raise ValueError('Wheel endpoints too close')
    return degrees(atan2(dy, dx))


def step_window(path, steer):
    """Return step and first release in ms, keyed to actual serial write start."""
    rows = [r for r in read(path, ('event', 'before_ns', 'steer', 'speed'))
            if r['event'] == 'write']
    times = [int(r['before_ns']) / 1e6 for r in rows]
    if any(t <= s for s, t in zip(times, times[1:])):
        raise ValueError('Invalid motor clock order')
    commands = [int(r['steer']) for r in rows]
    active = [i for i, value in enumerate(commands) if value != 90]
    if (not active or active[0] == 0 or active[-1] == len(rows)-1 or
            any(int(r['speed']) != 90 for r in rows) or steer not in commands or
            steer == 90 or any((commands[i]-90)*(steer-90) < 0 for i in active)):
        raise ValueError('Need one steering-only pulse between neutral writes')
    first, last = commands.index(steer), len(commands)-1-commands[::-1].index(steer)
    if (any(c != steer for c in commands[first:last+1]) or
            90 in commands[active[0]:active[-1]] or
            any(abs(c-90) > abs(steer-90) for c in commands)):
        raise ValueError('Use one uninterrupted pulse at the selected command')
    return times[active[0]], times[last+1]


def steering_result(rows):
    data = sorted(rows, key=lambda r: number(r['time_ms']))
    first = data[0]
    steer = int(first['steer'])
    if not first['trial'] or first['wheel'] not in ('left', 'right') or not 45 <= steer <= 135 or steer == 90:
        raise ValueError('Expected trial, left/right and a non-neutral steering command')
    if len({(r['steer'], r['command_ms'], r['sync_error_ms']) for r in data}) != 1:
        raise ValueError('Expected a single command and sync per trial/wheel')
    sync = number(first['sync_error_ms']) if first['sync_error_ms'] != '' else None
    if sync is not None and sync < 0:
        raise ValueError('Invalid synchronization uncertainty')
    t0 = number(first['command_ms'])
    times = [number(r['time_ms']) - t0 for r in data]
    if len(set(times)) != len(times):
        raise ValueError('Duplicate time in trial')
    angles = [number(r['angle_deg']) for r in data]
    # Unwrap when the direction crosses the +/-180 degree representation.
    angles = [angles[0] + (x - angles[0] + 180) % 360 - 180 for x in angles]
    pre = [a for t, a in zip(times, angles) if t < 0]
    if len(pre) < 3 or len(data) - len(pre) < 4:
        raise ValueError('Need >=3 pre-command and >=4 post-command samples through plateau')
    neutral = median(pre)
    delta = median(angles[-3:]) - neutral
    warnings = []
    if max(pre)-min(pre) > 2 or max(angles[-3:])-min(angles[-3:]) > 2:
        warnings.append('unstable_baseline_or_plateau')
    if abs(delta) < 2 or delta * (90-steer) <= 0:
        warnings.append('small_or_reversed_response')
    if sync is None:
        warnings.append('no_sync')
    result = dict(trial=first['trial'], wheel=first['wheel'], steer=steer,
                  baseline_deg=neutral, delta_deg=delta, sync_error_ms=sync, warnings=warnings)
    for name, ratio in [('t10', .1), ('t90', .9)]:
        # First of two consecutive samples reaching the threshold. Include
        # sampling interval and specified synchronization uncertainty.
        crossing = None
        if not warnings:
            progress = [(a-neutral)/delta for a in angles]
            for i in range(len(pre), len(progress)-1):
                if min(progress[i:i+2]) >= ratio:
                    crossing = i
                    break
        result[name+'_ms'] = times[crossing] if crossing is not None else None
        result[name+'_interval_ms'] = ([max(0., times[crossing-1]-sync), times[crossing]+sync]
                                      if crossing is not None else None)
    return result


def speed_result(row):
    cmd, distance = int(row['speed']), number(row['distance_m'])
    start, finish = number(row['entry_ms']), number(row['exit_ms'])
    if not row['trial'] or not 91 <= cmd <= 119 or distance <= 0 or finish <= start:
        raise ValueError('Check trial, speed, travel distance and crossing times')
    return dict(trial=row['trial'], speed=cmd, distance_m=distance, elapsed_ms=finish-start,
                mps=1000*distance/(finish-start))


def summaries(rows, keys, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    out = []
    for key, trials in sorted(groups.items()):
        item = dict(zip(keys, key))
        item['trials'] = len(trials)
        for metric in metrics:
            values = [r[metric] for r in trials if r[metric] is not None
                      and set(r.get('warnings', [])) <= {'no_sync'}]
            item[metric] = (dict(count=len(values), median=median(values), min=min(values),
                                 max=max(values)) if values else None)
        out.append(item)
    return out


def analyze(root):
    groups = defaultdict(list)
    for r in read(root/'steering.csv', STEERING):
        groups[r['trial'], r['wheel']].append(r)
    turns = [steering_result(rows) for rows in groups.values()]
    speeds = [speed_result(r) for r in read(root/'speed.csv', SPEED)]
    if not turns and not speeds:
        raise ValueError('No samples')
    if len({r['trial'] for r in speeds}) != len(speeds):
        raise ValueError('Duplicate speed trial ID')
    result = dict(steering=turns, speed=speeds,
                  by_steer=summaries(turns, ('steer', 'wheel'), ('delta_deg', 't10_ms', 't90_ms')),
                  by_speed=summaries(speeds, ('speed',), ('mps',)))
    (root/'physical.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n',
                                     encoding='utf-8')
    return result


def append(root, filename, columns, rows):
    init(root)
    path = root / filename
    with path.open(encoding='utf-8-sig', newline='') as f:
        if next(csv.reader(f), []) != list(columns):
            raise ValueError(f'Unexpected header in {filename}')
    key_size = 2 if columns == STEERING else 1
    if any(tuple(r[c] for c in columns[:key_size]) == tuple(rows[0][:key_size])
           for r in read(path, columns)):
        raise ValueError('Trial already exists, use a new ID')
    with path.open('a', encoding='utf-8', newline='') as f:
        csv.writer(f).writerows(rows)


def speed_window(path, speed):
    rows = [r for r in read(path, ('event', 'before_ns', 'steer', 'speed'))
            if r['event'] == 'write']
    t = [int(row['before_ns'])/1e6 for row in rows]
    v = [int(row['speed']) for row in rows]
    active = [i for i, value in enumerate(v) if value != 90]
    if (not active or not active[0] or active[-1] == len(v)-1
            or any(int(row['steer']) != 90 for row in rows)
            or any(v[i] != speed for i in range(active[0], active[-1]+1))
            or any(b <= a for a, b in zip(t, t[1:]))
            or any(t[i+1]-t[i] > 120 for i in active)):
        raise ValueError('Expected a single continuous forward command and neutral ends')
    return t[active[0]], t[active[-1]+1]


def gates(args):
    if args.fps <= 0 or args.entry_frame < 0:
        raise ValueError('Check frame rate and entry frame')
    row = [args.trial, args.speed, args.distance_m, 1000*args.entry_frame/args.fps,
           1000*args.exit_frame/args.fps]
    measurement = speed_result(dict(zip(SPEED, row)))
    if getattr(args, 'motor', None):
        start, end = speed_window(args.motor, args.speed)
        if measurement['elapsed_ms'] > end-start:
            raise ValueError('Measured interval is longer than the drive command')
        if args.sync_frame is not None:
            origin = args.clock_ms - 1000*args.sync_frame/args.fps
            if origin+row[3]-args.sync_error_ms < start or origin+row[4]+args.sync_error_ms > end:
                raise ValueError('Crossings outside the verified speed command window')
    append(args.root, 'speed.csv', SPEED, [row])
    print(measurement)


def mark(args):
    import cv2
    start, release = step_window(args.motor, args.steer)
    video = cv2.VideoCapture(str(args.video))
    name = 'Wheel | click rear then front | A D +/-1 J L +/-10 | S save | Esc cancel'
    try:
        fps = number(args.fps if args.fps is not None else video.get(cv2.CAP_PROP_FPS))
        if fps <= 0 or args.sync_frame < 0 or (args.sync_error_ms or 0.) < 0:
            raise ValueError('Check video, fps and sync')
        index = max(0, int(args.sync_frame + (start-args.clock_ms-150)*fps/1000))
        if args.clock_ms + 1000*(index-args.sync_frame)/fps >= start:
            raise ValueError('Missing neutral footage. Check sync and capture fps')
        samples, points = {}, []
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)

        def click(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                if len(points) == 2:
                    points.clear()
                points.append((x, y))

        cv2.setMouseCallback(name, click)
        while True:
            now = args.clock_ms + 1000*(index-args.sync_frame)/fps
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, raw = video.read()
            if not ok:
                raise ValueError('Missing frame. Check sync frame, clock and actual capture fps')
            points.clear()
            while True:
                display = raw.copy()
                for point in points:
                    cv2.circle(display, point, 4, (0, 255, 255), 2)
                if len(points) == 2:
                    cv2.line(display, *points, (0, 255, 255), 2)
                text = f'Frame {index} | {now-start:+.1f} ms | {len(samples)} saved | Space: add'
                cv2.putText(display, text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 220, 255), 2)
                cv2.imshow(name, display)
                key = cv2.waitKey(25) & 255
                if key == 27 or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                    return
                if key == ord('s') and samples:
                    rows = [samples[k] for k in sorted(samples)]
                    try:
                        result = steering_result([dict(zip(STEERING, row)) for row in rows])
                    except ValueError as exc:
                        print(exc)
                        continue
                    append(args.root, 'steering.csv', STEERING, rows)
                    print(result)
                    return
                if key == ord(' ') and len(points) == 2:
                    try:
                        angle = wheel_heading(*points)
                    except ValueError as exc:
                        print(exc)
                        continue
                    samples[index] = [args.trial, args.wheel, args.steer, start,
                                      args.sync_error_ms if args.sync_error_ms is not None else '',
                                      now, angle]
                    key = ord('d')
                if key in b'adjl':
                    offset = dict(zip(b'adjl', (-1, 1, -10, 10)))[key]
                    target = max(0, index + offset)
                    if args.clock_ms + 1000*(target-args.sync_frame)/fps < release:
                        index = target
                        break
    finally:
        video.release()
        cv2.destroyAllWindows()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    for name in ('init', 'analyze', 'gates', 'mark'):
        cmd = sub.add_parser(name)
        cmd.add_argument('root', type=Path)
        if name in ('mark', 'gates'):
            cmd.add_argument('--trial', required=True)
            cmd.add_argument('--fps', type=number, required=name == 'gates')
        if name == 'gates':
            cmd.add_argument('--speed', type=int, required=True)
            cmd.add_argument('--distance-m', type=number, required=True)
            cmd.add_argument('--entry-frame', type=int, required=True)
            cmd.add_argument('--exit-frame', type=int, required=True)
            cmd.add_argument('--motor', type=Path)
            cmd.add_argument('--clock-ms', type=number)
            cmd.add_argument('--sync-frame', type=int)
            cmd.add_argument('--sync-error-ms', type=number)
        if name == 'mark':
            cmd.add_argument('video', type=Path)
            cmd.add_argument('--motor', type=Path, required=True)
            cmd.add_argument('--wheel', choices=('left', 'right'), required=True)
            cmd.add_argument('--steer', type=int, required=True)
            cmd.add_argument('--sync-frame', type=int, required=True)
            cmd.add_argument('--clock-ms', type=number, required=True)
            cmd.add_argument('--sync-error-ms', type=number, help='Omit for angle-only results')
    args = p.parse_args(argv)
    if args.action == 'gates':
        sync = (args.clock_ms, args.sync_frame, args.sync_error_ms)
        if any(x is not None for x in sync) and (not args.motor or None in sync or min(sync) < 0):
            p.error('For gate sync provide --motor, --clock-ms, --sync-frame and --sync-error-ms')
    try:
        if args.action == 'init':
            init(args.root)
        elif args.action == 'analyze':
            result = analyze(args.root)
            print(json.dumps({k:v for k, v in result.items() if k.startswith('by_')}, indent=2))
        elif args.action == 'gates':
            gates(args)
        else:
            mark(args)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
