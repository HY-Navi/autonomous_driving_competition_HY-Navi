"""Resolve apt ROS 2 and colcon paths for a matching Conda Python, per process."""
import os
from pathlib import Path
import sys
import sysconfig


def _prefixes(install):
    """Return merged or package-by-package colcon installation prefixes."""
    root = Path(install).expanduser()
    if (root / 'share/ament_index').is_dir():
        return [root]
    found = sorted(p.parents[1] for p in root.glob('*/share/ament_index'))
    if not found:
        raise RuntimeError(f'빌드된 ROS 2 워크스페이스를 찾지 못했습니다 · {root}')
    return found


def _python_paths(prefixes, version):
    """Include colcon --symlink-install builds without sourcing setup scripts."""
    for prefix in prefixes:
        for base in ('local/lib', 'lib'):
            for packages in ('site-packages', 'dist-packages'):
                folder = prefix / base / f'python{version}' / packages
                if not folder.is_dir():
                    continue
                for link in sorted(folder.glob('*.egg-link')):
                    target = link.read_text(encoding='utf-8').partition('\n')[0].strip()
                    if target and (folder / target).is_dir():
                        yield (folder / target).resolve()
                yield folder


def ros_environment(*, overlays=()):
    """Build an environment for subprocesses. Later workspaces take precedence."""
    env = os.environ.copy()
    version = f'{sys.version_info.major}.{sys.version_info.minor}'
    versions = {'jazzy': '3.12', 'humble': '3.10'}
    distro = env.get('ROS_DISTRO') or next(
        (name for name, py in versions.items() if py == version), '')
    if not distro or versions.get(distro) != version:
        raise RuntimeError(f'현재 Python {version} · ROS 2 Jazzy는 3.12, Humble은 3.10이 필요합니다.')
    root = Path('/opt/ros') / distro
    if not root.is_dir():
        raise RuntimeError(f'{root}를 찾지 못했습니다. Jazzy는 Python 3.12, Humble은 3.10을 사용하세요.')
    prefixes = [p for overlay in reversed(overlays) for p in _prefixes(overlay)] + [root]
    arch = sysconfig.get_config_var('MULTIARCH')

    def prepend(key, paths):
        values = [str(p) for p in paths if p.is_dir()]
        values.extend(filter(None, env.get(key, '').split(os.pathsep)))
        env[key] = os.pathsep.join(dict.fromkeys(values))

    prepend('AMENT_PREFIX_PATH', prefixes)
    prepend('PATH', (p / 'bin' for p in prefixes))
    prepend('LD_LIBRARY_PATH', (p / 'lib' / suffix for p in prefixes for suffix in ('', arch or '')))
    prepend('PYTHONPATH', _python_paths(prefixes, version))
    env.update(ROS_DISTRO=distro, ROS_VERSION='2', ROS_PYTHON_VERSION='3')
    if distro == 'jazzy':
        if 'ROS_LOCALHOST_ONLY' not in env:
            env.setdefault('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
    else:
        env.setdefault('ROS_LOCALHOST_ONLY', '1')
    return env


def ensure_ros(*, module, overlays=()):
    """Call before native imports. ld.so must see ROS paths at process startup."""
    env = ros_environment(overlays=overlays)
    if env != dict(os.environ):
        os.execve(sys.executable, [sys.executable, '-m', module, *sys.argv[1:]], env)
