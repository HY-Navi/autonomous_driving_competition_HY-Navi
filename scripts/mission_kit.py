"""Build a local mission ZIP or explicitly install a ZIP or an RL clone over SSH."""
import argparse
from hashlib import sha256
import ipaddress
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
POLICY = 'results/rl/straight/mission.json'
DEFAULT = ROOT/POLICY
TARGET = ROOT/'data/rl/fusion/jetson.zip'
REPOSITORY = 'https://github.com/HY-Navi/autonomous_driving_competition_HY-Navi.git'
CLONE_PREFIX = 'hy-navi-mission-rl-'
# Only the mission inference and its sensor/command runtime. No recursive copies.
GROUPS = {
    'scripts': 'mission_kit',
    'sim': '__init__',
    'sim/track': 'build',
    'sim/rl': ('__init__ adaptive course policy vision reactive shadow_demo racing_vision '
               'local_policy cone_vision park_vision rejoin_vision signal_vision fusion_policy '
               'lane_choice obstacle_path straight'),
    'src/checks': 'ros_env runtime check_vehicle single_sensor.launch vnc_display',
    'src/debug': 'sensor_metrics sensor_view sensors',
    'src/measure': '__init__ common capture scans motor latency straight shadow',
    'src/vehicle': 'guarded_motor reactive lidar_guard path_guard mission_adapter',
}


def policy_id():
    """Name the folder from the current local checkpoint, including metadata."""
    return sha256(DEFAULT.read_bytes()).hexdigest()[:12]


def entries():
    for folder, names in GROUPS.items():
        for name in names.split():
            yield f'{folder}/{name}.py'


def runtime_id():
    """Compare the actual inference and control sources on both machines."""
    digest = sha256()
    for entry in entries():
        digest.update(entry.encode()+b'\0'+sha256((ROOT/entry).read_bytes()).digest())
    return digest.hexdigest()[:12]


def check():
    from sim.rl.fusion_policy import DEFAULT as onboard
    from src.vehicle.mission_adapter import MissionAdapter
    if DEFAULT != onboard:
        raise ValueError('미션 패키지와 차량의 정책 경로가 다릅니다.')
    MissionAdapter.from_file()


def build(target):
    """Snapshot the policy once, so training cannot change the folder ID mid-transfer."""
    policy = DEFAULT.read_bytes()
    check()
    if policy != DEFAULT.read_bytes():
        raise ValueError('패키지 준비 중 미션 정책이 변경됐습니다.')
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with ZipFile(temp, 'w', compression=ZIP_DEFLATED) as archive:
            for entry in entries():
                archive.write(ROOT/entry, entry)
            archive.writestr(POLICY, policy)
        with ZipFile(temp) as archive:
            if archive.testzip() is not None:
                raise BadZipFile('ZIP 검사 실패')
        payload = temp.read_bytes()
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return sha256(policy).hexdigest()[:12], payload


def _ssh(host):
    from scripts.jetson import ssh_command
    command = ssh_command(host)
    command[1:1] = ['-T', '-oClearAllForwardings=yes']
    return command


def install_command(host, identifier, payload):
    # mkdir must fail on any existing destination, even a symlink.
    folder = f'"$HOME/hy-navi-mission-{identifier}"'
    steps = ['umask 077', f'mkdir {folder}', f'cd {folder}', 'cat > jetson.zip',
             f"echo '{sha256(payload).hexdigest()}  jetson.zip' | sha256sum -c -",
             'unzip -nq jetson.zip',
             'exec ~/miniforge3/bin/conda run --no-capture-output -n mujoco python -m scripts.mission_kit --check']
    return _ssh(host) + [' && '.join(steps)]


def _git(*args):
    try:
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True,
                                       stderr=subprocess.PIPE).strip()
    except subprocess.CalledProcessError as exc:
        raise ValueError('RL 저장소와 커밋된 정책 및 실행 파일을 확인하세요.') from exc


def clone_directory():
    """Pin the checkout to the PC's committed RL code, excluding unrelated local work."""
    if _git('branch', '--show-current') != 'RL':
        raise ValueError('RL 브랜치에서 실행하세요.')
    head = _git('rev-parse', '--verify', 'HEAD')
    if not re.fullmatch('[0-9a-f]{40}', head):
        raise ValueError('RL 커밋 식별자 오류')
    paths = [POLICY, *entries()]
    _git('ls-files', '--error-unmatch', '--', *paths)
    if _git('status', '--porcelain', '--', *paths) or _git('rev-parse', 'HEAD') != head:
        raise ValueError('미션 코드와 정책 변경을 먼저 RL에 커밋하고 푸시하세요.')
    return CLONE_PREFIX + head


def clone_preflight(directory):
    """Run after cd, before using any Python modules in a Jetson checkout."""
    if not re.fullmatch(CLONE_PREFIX+'[0-9a-f]{40}', directory):
        raise ValueError('RL 설치 디렉터리 오류')
    revision = directory[len(CLONE_PREFIX):]
    return ' && '.join([
        f'test ! -L "$HOME/{directory}"',
        'test -d .git', 'test ! -L .git',
        f'test "$(git config --get remote.origin.url)" = "{REPOSITORY}"',
        'test "$(git symbolic-ref -q HEAD)" = refs/heads/RL',
        f'test "$(git rev-parse HEAD)" = {revision}',
        f'test "$(git rev-parse refs/remotes/origin/RL)" = {revision}',
        'state=$(git status --porcelain --untracked-files=all)', 'test -z "$state"',
    ])


def clone_command(host, directory):
    """The Jetson downloads sources directly. Existing folders are never modified."""
    verify = clone_preflight(directory)
    folder = f'"$HOME/{directory}"'
    # Clone in a fresh staging folder. A failed download must not obstruct retries.
    download = ' && '.join([
        'stage=$(mktemp -d "$HOME/.hy-navi-rl.XXXXXXXX")',
        'git clone --branch RL --single-branch --depth 1 --filter=blob:none --sparse '
        f'--no-tags {REPOSITORY} "$stage"',
        'cd "$stage"', verify,
        'git sparse-checkout init --cone',
        f'git sparse-checkout set src scripts sim/rl sim/track {Path(POLICY).parent.as_posix()}',
        'cd "$HOME"', f'mv -nT "$stage" {folder}', 'test ! -d "$stage"',
    ])
    steps = ['umask 077', 'export GIT_TERMINAL_PROMPT=0', f'test ! -L {folder}',
             f'if test ! -e {folder}; then {download}; fi', f'cd {folder}', verify,
             'exec ~/miniforge3/bin/conda run --no-capture-output -n mujoco '
             f'python -m scripts.mission_kit --check --policy-id {policy_id()} --runtime-id {runtime_id()}']
    return _ssh(host) + [' && '.join(steps)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--install', action='store_true', help='지정한 Jetson에 새 설치 폴더 생성')
    mode.add_argument('--clone', action='store_true', help='Jetson에서 GitHub RL 브랜치를 직접 복제하고 검증')
    mode.add_argument('--check', action='store_true', help='현재 폴더의 정책과 어댑터만 확인')
    parser.add_argument('--host', type=ipaddress.IPv4Address)
    parser.add_argument('--policy-id', help='검사할 정책 식별자')
    parser.add_argument('--runtime-id', help='검사할 코드 식별자')
    args = parser.parse_args(argv)
    if (args.install or args.clone) != (args.host is not None):
        parser.error('--install 또는 --clone과 --host IPv4를 함께 지정하세요.')
    if (args.policy_id is not None or args.runtime_id is not None) and not (
            args.check and args.policy_id and args.runtime_id):
        parser.error('--check에 --policy-id와 --runtime-id를 함께 지정하세요.')
    try:
        if args.check:
            if args.policy_id and (args.policy_id != policy_id() or args.runtime_id != runtime_id()):
                raise ValueError('PC와 Jetson의 미션 정책 또는 코드가 다릅니다.')
            check()
            print(f'미션 어댑터 검사 통과 · 정책 {policy_id()} · 코드 {runtime_id()}')
            return 0
        if args.clone:
            directory = clone_directory()
            check()
            command = clone_command(args.host, directory)
            print(f'Jetson {args.host} · ~/{directory}', flush=True)
            result = subprocess.run(command, stdin=subprocess.DEVNULL)
            if result.returncode:
                print('RL 복제 실패 · GitHub RL 커밋과 Jetson 폴더 변경 여부를 확인하세요.', file=sys.stderr)
            return result.returncode
        identifier, payload = build(TARGET)
        print(f'{TARGET} · 정책 {identifier} · 코드 {runtime_id()}', flush=True)
        if args.install:
            print(f'Jetson {args.host} · ~/hy-navi-mission-{identifier}', flush=True)
            result = subprocess.run(install_command(args.host, identifier, payload), input=payload)
            return result.returncode
    except (OSError, BadZipFile, ImportError, KeyError, ValueError, TypeError) as exc:
        print(f'미션 패키지 준비 실패 · {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == '__main__':
    sys.exit(main())
