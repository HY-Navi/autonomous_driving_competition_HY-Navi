"""Photograph the Jetson monotonic clock next to a wheel, locally or via SSH."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import queue
import re
import shlex
import subprocess
import sys
import threading
import time


NS_MS = 1_000_000
VALID_NS = 10_000 * NS_MS


@dataclass(frozen=True)
class Sync:
    reference_ns: int
    offset_ns: int
    rtt_ns: int

    def display_ms(self, now):
        if 0 <= now - self.reference_ns < VALID_NS:
            return (now + self.offset_ns) // NS_MS
        return None


def echo(reader, writer):
    """Run on Jetson. No GUI or vehicle dependency."""
    for line in reader:
        stamp = time.monotonic_ns()
        if not re.fullmatch(rb'[0-9]{1,4}\n', line):
            raise ValueError('잘못된 시각 요청')
        writer.write(b'%d %d\n' % (int(line), stamp))
        writer.flush()


def sample(reader, writer, count=9, clock=time.monotonic_ns):
    """The remote timestamp was taken between these two local timestamps."""
    samples = []
    for seq in range(count):
        packet = b'%d\n' % seq
        before = clock()
        writer.write(packet)
        writer.flush()
        line = reader.readline(80)
        after = clock()
        fields = line.split()
        if len(fields) != 2 or fields[0] != packet.strip() or not fields[1].isdigit():
            raise RuntimeError('Jetson 시각 응답 오류 · SSH 인증과 원격 Conda 경로를 확인하세요.')
        middle = (before + after) // 2
        samples.append(Sync(middle, int(fields[1]) - middle, after - before))
    return min(samples, key=lambda s: s.rtt_ns)


def ssh_command(host, conda):
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.-]*@[A-Za-z0-9][A-Za-z0-9.-]*', host):
        raise ValueError('--ssh USER@HOST 형식으로 지정하세요.')
    if conda != 'conda' and not re.fullmatch(r'/(?:[A-Za-z0-9_.-]+/)*conda', conda):
        raise ValueError('--conda에는 Jetson conda 실행 파일의 절대 경로를 지정하세요.')
    remote = 'cd ~/hy-navi-tools && ' + shlex.join([
        'exec', conda, 'run', '-n', 'mujoco', '--no-capture-output',
        'python', '-m', 'src.measure.clock', 'echo'])
    return ['ssh', '-T', '-oBatchMode=yes', '-oStrictHostKeyChecking=yes',
            '-oUpdateHostKeys=no', '-oClearAllForwardings=yes', '-oConnectTimeout=6',
            '-oServerAliveInterval=3', '-oServerAliveCountMax=2', host, remote]


@contextmanager
def remote_clock(host, conda):
    """Keep the display responsive even if a sync request stalls."""
    events = queue.SimpleQueue()
    stop = threading.Event()
    with subprocess.Popen(ssh_command(host, conda), stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as process:
        def refresh():
            try:
                while not stop.is_set():
                    events.put(sample(process.stdout, process.stdin))
                    stop.wait(5)
            except (OSError, RuntimeError) as error:
                events.put(error)

        thread = threading.Thread(target=refresh, daemon=True)
        thread.start()
        try:
            yield events
        finally:
            stop.set()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
            thread.join(timeout=2)


def display(events=None):
    import cv2
    import numpy as np

    window = 'HY-Navi | Wheel video sync'
    latest = None
    start = time.monotonic_ns()
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1080, 320)
    try:
        while True:
            image = np.full((320, 1080, 3), (28, 27, 20), np.uint8)
            now = time.monotonic_ns()
            if events is None:
                digits = now // NS_MS
                detail = 'LOCAL   /   display lag not included'
            else:
                while not events.empty():
                    latest = events.get()
                    if isinstance(latest, Exception):
                        raise latest
                digits = latest.display_ms(now) if latest else None
                if digits is None:
                    detail = 'Waiting for a fresh SSH reply'
                    if now - (latest.reference_ns if latest else start) > 20_000 * NS_MS:
                        raise RuntimeError('시각 동기화 응답 시간 초과')
                else:
                    bound = latest.rtt_ns / (2 * NS_MS)
                    age = (now - latest.reference_ns) / 1e9
                    detail = f'SSH half RTT {bound:.2f} ms   /   age {age:.1f} s   /   add display lag'
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(image, 'JETSON   /   MONOTONIC   (ms)', (30, 50), font, 1.,
                        (127, 222, 181), 2, cv2.LINE_AA)
            value = str(digits) if digits is not None else 'NO SYNC'
            width = cv2.getTextSize(value, font, 1., 6)[0][0]
            cv2.putText(image, value, (25, 215), font, min(5.5, 1000/width),
                        (250, 250, 250), 6, cv2.LINE_AA)
            cv2.putText(image, detail, (30, 290), font, .8, (127, 222, 181), 2, cv2.LINE_AA)
            cv2.imshow(window, image)
            if cv2.waitKey(5) & 255 in (27, ord('q')):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    commands.add_parser('echo', help='SSH 전용 시각 응답')
    show = commands.add_parser('show', help='조향 촬영용 Jetson 밀리초 시계')
    show.add_argument('--ssh', metavar='USER@HOST')
    show.add_argument('--conda', default='conda', help='Jetson conda 절대 경로')
    args = parser.parse_args()
    if args.mode == 'echo':
        echo(sys.stdin.buffer, sys.stdout.buffer)
    elif args.ssh:
        with remote_clock(args.ssh, args.conda) as events:
            display(events)
    elif args.conda != 'conda':
        parser.error('--conda는 --ssh와 함께 사용하세요.')
    else:
        display()


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
