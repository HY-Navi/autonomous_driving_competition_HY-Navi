"""Time camera -> policy -> 30 Hz command slot. Physical output is neutral only."""
import argparse
from collections import Counter, deque
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

from .common import camera_args, json_file, make_run, subscribe, write_csv
from .motor import NEUTRAL, OVERLAYS, serial_session

if __name__ == '__main__' and not {'--help', '-h'}.intersection(sys.argv):
    from src.checks.ros_env import ensure_ros
    ensure_ros(module='src.measure.latency',
               overlays=OVERLAYS if '--neutral-serial' in sys.argv else ())

import cv2
import numpy as np

from sim.rl.adaptive import Calibrated
from sim.rl.policy import command
from src.debug.sensors import decode_image
from .straight import StartingStraight

POLICY = Path(__file__).resolve().parents[2]/'sim/rl/policy_surface.json'


def distribution(values):
    if not values:
        return None
    return dict(n=len(values), p50=float(np.percentile(values, 50)),
                p95=float(np.percentile(values, 95)), p99=float(np.percentile(values, 99)),
                maximum=max(values))


class Timing:
    def __init__(self, motor=None, calibration=None, weights_path=POLICY, *, stationary=False):
        self.motor = motor
        self.stationary = stationary
        self.pending = None
        self.rows = []
        self.history = deque([0.]*6, maxlen=6)
        self.tracker = StartingStraight() if stationary else Calibrated()
        policy = json.loads(weights_path.read_text(encoding='utf-8-sig'))
        weights = policy.get('weights') if isinstance(policy, dict) else None
        if (not isinstance(weights, list) or len(weights) != 5
                or not all(type(w) in (float, int) for w in weights)
                or not np.isfinite(np.asarray(weights, dtype=float)).all()):
            raise ValueError('정책 JSON의 weights에 유한한 숫자 5개가 필요합니다.')
        self.weights = weights
        self.maps = None
        if calibration:
            c = json.loads(calibration.read_text(encoding='utf-8'))
            if c.get('source') == 'straight_edges' or 'K' not in c or 'dist' not in c:
                raise ValueError('직선 추정치는 전체 보정값으로 쓸 수 없습니다. --calibration 없이 측정하세요.')
            self.size = c['width'], c['height']
            # Match the simulation's nominal 60-degree vertical field of view.
            f = 240 / np.tan(np.pi/6)
            target = np.array([[f, 0., 319.5], [0., f, 239.5], [0., 0., 1.]])
            self.maps = cv2.initUndistortRectifyMap(
                np.asarray(c['K'], float), np.asarray(c['dist'], float),
                None, target, (640, 480), cv2.CV_16SC2)

    def receive(self, msg, rx, ros, header):
        if self.pending is not None:
            self.pending['status'] = 'superseded'
            self.pending = None
        frame = decode_image(msg)
        if self.maps is not None:
            if frame.shape[1::-1] != self.size:
                raise ValueError('보정값과 입력 해상도가 다릅니다.')
            frame = cv2.remap(frame, *self.maps, cv2.INTER_LINEAR)
        prepared = time.monotonic_ns()
        pose = self.tracker.observe(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        action = None
        # In the simulator a missed observation can reuse the last pose for four
        # ticks. It is not evidence that the camera saw a lane on this frame.
        if pose is not None and not (self.stationary and self.tracker.missed):
            action = command(self.weights, pose, self.history, self.tracker.speed)
            if not self.stationary:
                self.tracker.predict(action)
            self.history.append(action)
        decided = time.monotonic_ns()
        row = dict(seq=len(self.rows), rx_ns=rx, ros_ns=ros, header_ns=header,
                   width=msg.width, height=msg.height, prepared_ns=prepared, decision_ns=decided,
                   action_rad=action, missed=self.tracker.missed, status='pending',
                   slot_ns=None, motor_seq=None, before_ns=None, after_ns=None)
        self.rows.append(row)
        self.pending = row

    def tick(self):
        slot = time.monotonic_ns()
        row, self.pending = self.pending, None
        # Never route the shadow action to hardware, even for a valid frame.
        if self.motor is not None:
            before, after = self.motor.write(NEUTRAL)
            if row is not None:
                row.update(before_ns=before, after_ns=after, motor_seq=self.motor.rows[-1]['seq'])
        if row is not None:
            row.update(slot_ns=slot, status='scheduled')

    def save(self, root):
        if self.pending is not None:
            self.pending['status'] = 'ended_before_tick'
        rows = self.rows
        valid = [r for r in rows if r['action_rad'] is not None and not r['missed']]
        matched = [r for r in valid if r['status'] == 'scheduled']
        for row in rows:
            for key, start, end in (
                ('decode_ms', 'rx_ns', 'prepared_ns'), ('decision_ms', 'rx_ns', 'decision_ns'),
                ('queue_ms', 'decision_ns', 'slot_ns'), ('slot_ms', 'rx_ns', 'slot_ns'),
                ('tx_start_ms', 'rx_ns', 'before_ns'), ('tx_end_ms', 'rx_ns', 'after_ns'),
                ('write_ms', 'before_ns', 'after_ns')):
                row[key] = None if row[end] is None else (row[end]-row[start])/1e6
        write_csv(root/'latency.csv', rows)
        summary = dict(mode='neutral_serial' if self.motor is not None else 'no_serial',
                       stationary=self.stationary,
                       received=len(rows), valid_actions=len(valid), matched=len(matched),
                       statuses=dict(Counter(r['status'] for r in rows)),
                       unobserved=sum(r['missed'] > 0 for r in rows))
        for key in ('decode_ms', 'decision_ms', 'queue_ms', 'slot_ms',
                    'tx_start_ms', 'tx_end_ms', 'write_ms'):
            samples = valid if key in ('decode_ms', 'decision_ms') else matched
            summary[key] = distribution([r[key] for r in samples if r[key] is not None])
        json_file(root/'latency.json', summary)
        return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    camera_args(p)
    p.add_argument('--policy', type=Path, default=POLICY,
                   help='가중치 5개를 담은 정책 JSON (기본값 sim/rl/policy_surface.json)')
    p.add_argument('--calibration', type=Path)
    p.add_argument('--neutral-serial', action='store_true', help='실제 Arduino 포트에 중립만 전송')
    p.add_argument('--confirmed', action='store_true')
    args = p.parse_args()
    if not 1 <= args.seconds <= 600:
        p.error('seconds 1..600')
    if args.neutral_serial:
        if not (args.confirmed and sys.stdin.isatty() and sys.platform.startswith('linux')):
            p.error('대화형 Jetson 터미널과 --confirmed가 필요합니다.')
        if input('차체 고정, 구동륜 분리, 감시자와 차단 수단 확인 후 NEUTRAL 입력 > ') != 'NEUTRAL':
            p.error('취소')
    try:
        probe = Timing(calibration=args.calibration, weights_path=args.policy)
    except (KeyError, ValueError, OSError, OverflowError, cv2.error) as exc:
        p.error(str(exc))
    root = make_run(args.out, 'latency')
    json_file(root/'source.json', dict(topic=args.topic, domain_id=args.domain_id,
              policy=args.policy.name, weights=probe.weights,
              calibration=str(args.calibration) if args.calibration else None))
    try:
        with serial_session(root) if args.neutral_serial else nullcontext() as log:
            probe.motor = log
            subscribe(args, probe.receive, probe.tick)
    finally:
        summary = probe.save(root)
        print(json.dumps(summary, indent=2))
    if not summary['matched']:
        sys.exit('유효한 명령과 전송 슬롯의 짝이 없습니다. 영상·토픽·차선·실행 시간을 확인하세요.')


if __name__ == '__main__':
    main()
