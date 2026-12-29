"""PC에서 Jetson으로 현재 정책과 계측 도구를 보내 모터 송신 없이 평가한다."""
import argparse
import ipaddress
from pathlib import Path, PurePosixPath
import secrets
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from scripts.jetson import WIRED, ssh_command
from src.measure import bundle


def shadow_command(args, folder):
    # The binary ZIP goes through stdin. Never allocate a terminal for the stream.
    command = ssh_command(args.host)
    command[1:1] = ['-T', '-oClearAllForwardings=yes']
    destination = f'"$HOME/{folder}"'
    steps = ['umask 077', f'mkdir {destination}', f'cd {destination}',
             'cat > hy-measure.zip', 'unzip -q hy-measure.zip']
    if not args.conda:
        # Non-interactive SSH often skips the user's Conda initialization.
        steps.append('export PATH="$PATH:$HOME/miniforge3/bin:$HOME/miniconda3/bin:$HOME/anaconda3/bin"')
    run = [args.conda or 'conda', 'run', '--no-capture-output', '-n', 'mujoco',
           'python', '-m', 'src.measure.shadow', '--seconds', str(args.seconds),
           '--out', 'data/shadow']
    if args.start_sensors:
        run.append('--start-sensors')
    steps.append('exec ' + shlex.join(run))
    return command + [' && '.join(steps)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--host', type=ipaddress.IPv4Address, default=WIRED, help=f'Jetson IPv4 (기본 {WIRED})')
    parser.add_argument('--seconds', type=int, default=30, help='측정 시간 1~600초 (기본 30초)')
    parser.add_argument('--start-sensors', action='store_true', help='센서가 꺼져 있을 때만 드라이버 시작')
    parser.add_argument('--conda', help='Jetson의 conda 실행 파일 절대 경로')
    args = parser.parse_args(argv)
    if not 1 <= args.seconds <= 600:
        parser.error('측정 시간은 1~600초입니다.')
    if args.conda is not None and not PurePosixPath(args.conda).is_absolute():
        parser.error('--conda에는 Jetson의 절대 경로를 지정하세요.')

    folder = 'hy-navi-rl-' + secrets.token_hex(8)
    try:
        with TemporaryDirectory() as temp:
            archive = Path(temp) / 'hy-measure.zip'
            bundle.build(archive)
            print(f'Jetson {args.host} · 기록 위치 ~/{folder}/data/shadow', flush=True)
            result = subprocess.run(shadow_command(args, folder), input=archive.read_bytes())
    except (OSError, BadZipFile) as exc:
        print(f'Sim2Real 준비 실패 · {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    if result.returncode:
        print(f'Jetson 평가 실패 · SSH 종료 코드 {result.returncode}', file=sys.stderr)
    return result.returncode


if __name__ == '__main__':
    sys.exit(main())
