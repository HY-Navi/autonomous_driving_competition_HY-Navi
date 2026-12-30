"""Drive the whole second lap once per parked car draw, and judge it.

    python -m sim.layouts
    python -m sim.layouts --rejoin 0.45

sim/avoid.py already drives the five draws, but it starts on the bottom
straight and stops at the end of the bay, so it cannot see either the approach
through the cone corridor or what happens once the two lane section is behind
the car. Both of those broke while every avoid.py run passed, which is why
this exists: the same five draws, through the lap the car actually drives.

What counts as a pass
---------------------
MuJoCo contacts, leaving the mat, and finishing inside the time limit. The
clearance figure is printed too but not judged on: it is the gap between the
two cars' centrelines while they overlap along the straight, so it ignores the
car's yaw and disagrees with the physics by a few tens of mm either way. When
the two disagree, the contact set is the one to believe.

Writing the scenes
------------------
Each draw gets its own folder. sim.avoid.layout_file always writes
'vehicles.urdf' into the folder it is given, so building every path up front
in one folder leaves all of them pointing at whichever draw was written last,
and every run after the first drives the wrong scene while being measured
against the right obstacle list. That mistake is quiet: the numbers look
plausible and are all the same.
"""
import argparse
import pathlib
import tempfile

from .avoid import LAYOUTS, WIDTH, vehicles_urdf
from .lap2 import BAY_TUNING, HZ, drive, off_mat

LIMIT = 90.0


def scenes(into):
    """A vehicles URDF per draw, each in its own folder."""
    out = {}
    for name, obstacles in LAYOUTS.items():
        if name == 'drawn':
            out[name] = True            # the default scene, already on disk
            continue
        folder = pathlib.Path(into) / name.replace(' ', '_')
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / 'vehicles.urdf'
        vehicles_urdf(path, obstacles)
        out[name] = str(path)
    return out


def judge(poses, states, hits, gaps, limit=LIMIT):
    """(passed, seconds, off the mat in mm, worst clearance in mm)."""
    seconds = len(states) / HZ
    off = off_mat(poses) * 1000
    clear = [(gap - WIDTH) * 1000 for _, _, _, gap, frames in gaps if frames]
    passed = not hits and off <= 0.0 and seconds < limit - 0.1
    return passed, seconds, off, (min(clear) if clear else None)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='주차 배치 다섯 가지를 전체 2랩으로 돌린다.')
    parser.add_argument('--seconds', type=float, default=LIMIT,
                        help='랩당 제한 시간')
    parser.add_argument('--rejoin', type=float, default=None,
                        help='LaneChange.rejoin 을 바꿔서 돌린다')
    parser.add_argument('--bay-speed', type=int, default=None, metavar='BYTE',
                        help='2차선 구간 속도 상한')
    parser.add_argument('--only', choices=sorted(LAYOUTS), metavar='배치',
                        help=f'한 배치만 돌린다: {", ".join(sorted(LAYOUTS))}')
    parser.add_argument('--watch', action='store_true',
                        help='MuJoCo 창을 열고 실시간으로 보여준다. 다섯을 '
                             '모두 보려면 오래 걸리니 --only 와 함께 쓴다')
    args = parser.parse_args(argv)

    tuning = dict(BAY_TUNING)
    if args.rejoin is not None:
        tuning['rejoin'] = args.rejoin
    from . import lap2
    lap2.BAY_TUNING = tuning
    extra = {} if args.bay_speed is None else dict(bay_speed=args.bay_speed)
    if args.watch:
        extra['watch'] = True
    draws = ({args.only: LAYOUTS[args.only]} if args.only else LAYOUTS)

    print(f'  제한 {args.seconds:.0f}초 · 튜닝 {tuning}')
    print(f'  {"배치":>10} {"랩":>9} {"접촉":>16} {"이탈":>8} {"간격":>9}  판정')
    worst = []
    with tempfile.TemporaryDirectory() as folder:
        where = scenes(folder)
        for name, obstacles in draws.items():
            poses, states, hits, gaps = drive(
                seconds=args.seconds, quiet=True, obstacles=obstacles,
                vehicles=where[name], **extra)
            ok, seconds, off, clear = judge(poses, states, hits, gaps,
                                            args.seconds)
            worst.append(ok)
            print(f'  {name:>10} {seconds:8.2f}s '
                  f'{",".join(sorted(hits)) if hits else "없음":>16} '
                  f'{off:7.0f}mm '
                  f'{f"{clear:+.0f}mm" if clear is not None else "미측정":>9}'
                  f'  {"통과" if ok else "실패"}', flush=True)
    print(f'\n  {sum(worst)}/{len(worst)} 통과')
    return 0 if all(worst) else 1


if __name__ == '__main__':
    raise SystemExit(main())
