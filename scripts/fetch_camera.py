"""정지 후 Jetson에서 지정한 회차의 카메라 원본과 영상 기록만 받는다."""
import argparse
import csv
from datetime import datetime
import ipaddress
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

from scripts.jetson import WIRED, ssh_command


REMOTE = 'autonomous_driving_competition_HY-Navi-RL/data/measure'
LOCAL = Path('data/rl/jetson/measure')


def run_id(value):
    if not re.fullmatch(r'(drive|dry)-[0-9]{8}-[0-9]{6}-[0-9]{6}', value):
        raise argparse.ArgumentTypeError('drive-YYYYMMDD-HHMMSS-ffffff 또는 dry-YYYYMMDD-HHMMSS-ffffff 형식이 필요합니다.')
    datetime.strptime(value.split('-', 1)[1], '%Y%m%d-%H%M%S-%f')
    return value


def verify(root):
    meta = json.loads((root / 'capture.json').read_text(encoding='utf-8'))
    if not isinstance(meta, dict) or any(type(meta.get(k)) is not int for k in ('received', 'saved')):
        raise ValueError('capture.json의 received와 saved를 확인하세요.')
    saved = received = 0
    with (root / 'frames.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['status'] == 'saved':
                name = f'frames/{received:07}.png'
                frame = root / name
                if (row['file'] != name or frame.is_symlink() or not frame.is_file()
                        or not frame.stat().st_size):
                    raise ValueError(f'영상 누락 또는 경로 불일치 · {name}')
                saved += 1
            received += 1
    files = sum(1 for _ in (root / 'frames').glob('*.png'))
    if not saved or (received, saved, files) != (meta['received'], meta['saved'], meta['saved']):
        raise ValueError(f'영상 수 불일치 · CSV {saved}/{received}, PNG {files}, '
                         f"기록 {meta['saved']}/{meta['received']}")
    return saved, received


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--host', type=ipaddress.IPv4Address, default=WIRED, help='Jetson IPv4 주소')
    parser.add_argument('run', type=run_id, help='Jetson에 저장된 drive 또는 dry 회차 이름')
    args = parser.parse_args(argv)
    ssh = ssh_command(args.host)
    target = ssh.pop()
    ssh += ['-T', '-oClearAllForwardings=yes', '-oBatchMode=yes', '-oControlPath=~/.ssh/hy-navi-rl-%C']
    source = f'{REMOTE}/{args.run}'
    dest = LOCAL / args.run
    try:
        # Recorder.close writes the summary after the motor and PNG writer have stopped.
        result = subprocess.run([*ssh, target, f'test -s "$HOME/{source}/capture.json"'])
        if result.returncode:
            print('기록 종료 여부와 회차 이름을 확인하세요.' if result.returncode == 1
                  else 'Jetson SSH 연결을 확인하세요.', file=sys.stderr)
            return result.returncode
        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
        if dest.is_symlink() or (dest / 'frames').is_symlink():
            raise ValueError('저장 폴더의 심볼릭 링크를 확인하세요.')
        # rsync interprets a remote path without a leading slash relative to the SSH home.
        subprocess.run(['rsync', '--recursive', '--times', '--checksum', '--partial-dir=.rsync-partial',
                        '--include=/capture.json', '--include=/frames.csv', '--include=/camera_info.json',
                        '--include=/frames/', '--include=/frames/*.png', '--exclude=*',
                        '-e', shlex.join(ssh), f'{target}:{source}/', str(dest) + '/'], check=True)
        saved, received = verify(dest)
    except subprocess.CalledProcessError as error:
        print('전송 중단 · 같은 명령으로 이어받을 수 있습니다.', file=sys.stderr)
        return error.returncode
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print(f'카메라 기록 확인 실패 · {error}', file=sys.stderr)
        return 1
    print(f'카메라 PNG {saved}/{received}장 확인 · {dest}')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
