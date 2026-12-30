"""Offline per-frame cue counts for unlabelled field recordings. No motor I/O."""
import argparse
import csv
import json
from math import degrees, isfinite, radians
from pathlib import Path

import cv2

from . import cone_vision, park_vision, signal_vision
from .racing_vision import Arc

PROFILE = Path('results/rl/field/profile.json')
MAX_GAP_NS = 75_000_000  # 1.5 periods at the recording rate of 20 Hz.


def detections(rgb, arc, previous):
    angle = arc.observe(rgb, previous)
    valid = angle is not None and isfinite(angle)
    light = signal_vision.observe(rgb, arc.pitch)
    cones = cone_vision.observe(rgb, arc.pitch)
    field = cone_vision.observe(rgb, arc.pitch, field=True)
    parked = park_vision.observe(rgb, arc.pitch)
    return dict(red_lamp=light['red'], green_lamp=light['green'],
                sign_40=light['sign_40'], sign_80=light['sign_80'],
                transverse_line=light['line_m'] is not None, red_cone=cones['red'],
                green_cone=cones['green'] > 0, green_cone_field=field['green'] > 0,
                multiple_green=cones['green'] > 1, multiple_green_field=field['green'] > 1,
                blue_car=parked is not None,
                lane_arc=valid), angle if valid else 0.


def replay(folder, pitch_deg):
    arc = Arc(radians(pitch_deg), robust=True)
    previous, last = 0., None
    listed = decoded = gaps = 0
    stats, streaks = {}, {}
    frame_dir = (folder/'frames').resolve()
    with (folder/'frames.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            listed += 1
            path = (folder/row['file']).resolve()
            if row['status'] != 'saved' or not path.is_file():
                continue
            if path.parent != frame_dir or path.suffix.lower() != '.png':
                raise ValueError('Expected PNGs inside frames/')
            raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if raw is None or raw.shape[:2] != (480, 640):
                raise ValueError('Expected a readable 640×480 image')
            seq, stamp = int(row['seq']), int(row['header_ns'])
            if last and (seq != last[0]+1 or not 0 < stamp-last[1] <= MAX_GAP_NS):
                gaps += 1
                previous = 0.
                streaks.clear()
            last = seq, stamp
            rgb = cv2.cvtColor(cv2.resize(raw, (320, 240), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2RGB)
            cues, previous = detections(rgb, arc, previous)
            for key, seen in cues.items():
                counts = stats.setdefault(key, dict(frames=0, longest=0))
                streaks[key] = streaks.get(key, 0)+1 if seen else 0
                counts['frames'] += int(seen)
                counts['longest'] = max(counts['longest'], streaks[key])
            decoded += 1
    if not decoded:
        raise ValueError('No local frames')
    return dict(listed=listed, decoded=decoded, missing=listed-decoded, gaps=gaps,
                estimated_pitch_deg=round(degrees(arc.pitch), 3), cues=stats)


def report(folders, pitch_deg):
    runs = [replay(folder, pitch_deg) for folder in folders]
    cues = {key: dict(frames=sum(r['cues'][key]['frames'] for r in runs),
                      longest=max(r['cues'][key]['longest'] for r in runs))
            for key in runs[0]['cues']}
    return dict(scope='Unlabelled frame counts only. No mission control or accuracy estimates.',
                width=320, height=240, pitch_prior_deg=pitch_deg, max_gap_ms=MAX_GAP_NS/1e6,
                green_hue_max=dict(default=cone_vision.SIM_GREEN_MAX, field=cone_vision.FIELD_GREEN_MAX),
                decoded=sum(r['decoded'] for r in runs), cues=cues, runs=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    parser.add_argument('--profile', type=Path, default=PROFILE)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    data = report(args.folders, json.loads(args.profile.read_text())['pitch_deg'])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(data)
