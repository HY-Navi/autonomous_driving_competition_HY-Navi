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


def _follow_dsv(dsv, prefix, seen):
    """PYTHONPATH entries one colcon .dsv asks for, resolved against its prefix.

    Relative paths in a .dsv are relative to the prefix of the package that
    declares it, which is why the prefix is carried down rather than derived
    from the file: a `source` line can point outside the install tree entirely.
    """
    dsv = dsv.resolve()
    if dsv in seen or not dsv.is_file():
        return []
    seen.add(dsv)
    found = []
    for line in dsv.read_text(encoding='utf-8').splitlines():
        parts = line.strip().split(';')
        if parts[0] == 'source' and len(parts) > 1 and parts[1].endswith('.dsv'):
            nested = (prefix / parts[1]).resolve()
            # <prefix>/share/<pkg>/hook/<name>.dsv, or <prefix>/share/<pkg>/<name>.dsv
            up = 3 if nested.parent.name == 'hook' else 2
            if len(nested.parents) > up:
                found += _follow_dsv(nested, nested.parents[up], seen)
        elif (parts[0].startswith('prepend') and len(parts) > 2
                and parts[1] == 'PYTHONPATH'):
            found.append((prefix / parts[2]) if parts[2] else prefix)
    return found


def develop_paths(prefix):
    """PYTHONPATH entries colcon records for a `--symlink-install` package.

    Such a build leaves the importable module in the build tree and says so in a
    hook that lives outside the install prefix:

        install/<pkg>/share/<pkg>/package.dsv
            source;../../build/<pkg>/share/<pkg>/hook/pythonpath_develop.dsv
        build/<pkg>/share/<pkg>/hook/pythonpath_develop.dsv
            prepend-non-duplicate;PYTHONPATH;

    Measured on the car: hanyang_finals.motor is at
    build/hanyang_finals/hanyang_finals/motor.py and nothing under the install
    prefix holds it, so walking the prefix alone found the package in the ament
    index while `from hanyang_finals.motor import ...` still failed. The
    egg-link beside the missing site-packages copy does not help, because
    Python reads .pth and .egg-link files in site directories, not in
    PYTHONPATH entries.
    """
    prefix = Path(prefix).expanduser()
    found = [path for dsv in sorted(prefix.glob('share/*/package.dsv'))
             for path in _follow_dsv(dsv, prefix, set())]
    # Each line is a prepend, so the last one declared ends up first. Reversing
    # reproduces the order sourcing setup.bash gives: on the car that puts
    # build/hanyang_finals ahead of the install prefix's site-packages.
    return found[::-1]


def python_paths(prefixes):
    """PYTHONPATH entries a list of colcon prefixes asks for, in setup.bash order.

    Develop paths first, as sourcing the package's own setup.bash orders them: on
    the car that puts build/hanyang_finals ahead of the install prefix's
    site-packages, which is where `hanyang_finals.motor` actually lives.
    """
    version = f'{sys.version_info.major}.{sys.version_info.minor}'
    return ([p for prefix in prefixes for p in develop_paths(prefix)]
            + [p / base / f'python{version}' / packages for p in prefixes
               for base in ('local/lib', 'lib')
               for packages in ('site-packages', 'dist-packages')])


def _prepend(env, key, paths):
    """Put existing directories at the front of a PATH-like variable, no repeats."""
    values = [str(p) for p in paths if p.is_dir()]
    values.extend(filter(None, env.get(key, '').split(os.pathsep)))
    env[key] = os.pathsep.join(dict.fromkeys(values))


def source_overlays(*overlays):
    """What `source <overlay>/setup.bash` does, for this process and its children.

    A Python launch file cannot source a shell script, and by the time it runs,
    `import hanyang_finals` has to work already. So this does the part that
    matters: it puts the overlays' Python packages on `sys.path` for the import
    happening here, and the same paths plus AMENT_PREFIX_PATH, PATH and
    LD_LIBRARY_PATH into `os.environ`, which every process started afterwards
    inherits. That covers the sensor nodes, which are separate processes.

    LD_LIBRARY_PATH cannot be fixed for THIS process, because ld.so reads it at
    startup; `ensure_ros` re-executes for that reason. Nothing imported here
    needs it, and the children get it from the environment, so re-executing a
    launch file is not worth the surprise.

    `/opt/ros/<distro>` is deliberately not included: without it there is no
    `ros2` command to have started this, so it is already in the environment.

    An overlay that is not on the machine is skipped, so one missing workspace
    does not stop a launch that did not need it. An overlay that is there but
    was never built still raises, because that is a mistake worth seeing.

    Later overlays take precedence, matching the order they would be sourced in.
    Returns the prefixes it added.
    """
    prefixes = [p for overlay in reversed(overlays)
                if Path(overlay).expanduser().is_dir()
                for p in _prefixes(overlay)]
    if not prefixes:
        return prefixes
    arch = sysconfig.get_config_var('MULTIARCH')
    _prepend(os.environ, 'AMENT_PREFIX_PATH', prefixes)
    _prepend(os.environ, 'PATH', (p / 'bin' for p in prefixes))
    _prepend(os.environ, 'LD_LIBRARY_PATH',
             (p / 'lib' / suffix for p in prefixes for suffix in ('', arch or '')))
    found = python_paths(prefixes)
    _prepend(os.environ, 'PYTHONPATH', found)
    for entry in reversed([str(p) for p in found if p.is_dir()]):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    return prefixes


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
    _prepend(env, 'AMENT_PREFIX_PATH', prefixes)
    _prepend(env, 'PATH', (p / 'bin' for p in prefixes))
    _prepend(env, 'LD_LIBRARY_PATH',
             (p / 'lib' / suffix for p in prefixes for suffix in ('', arch or '')))
    _prepend(env, 'PYTHONPATH', python_paths(prefixes))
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
