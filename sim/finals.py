"""Both laps in the simulator, in order, in a window you can watch.

    python -m sim.finals --watch

The same sequence src/vehicle/finals_drive.py drives on the real car: lap 1
to the stop line, then lap 2, which stands still until the traffic light
turns green. Lap 2 runs only if lap 1 stopped in the zone, for the same
reason as on the car - if lap 1 did not finish where it should, the next
thing lap 2 does is drive away from somewhere nobody chose.

Two windows rather than one, because the two laps are two scenes: lap 1 is
the bare track and lap 2 has the cones and the parked cars on it. The first
closes when lap 1 ends.

Without --watch it runs headless and just prints, which is what a check over
ssh wants.
"""
import argparse

from .lap import drive as lap_one
from .lap2 import HZ, drive as lap_two

# Seconds of red before the lamp turns green, in the sim only. Long enough
# to see the car sitting still and short enough not to wait around.
RED_FOR = 3.0


def run(*, watch=False, lap1_speed=100, lap2_speed=None, red_for=RED_FOR,
        seconds=120.0, quiet=False):
    """Returns (lap 1 stopped in the zone, lap 2 finished)."""
    print('=== 1랩 ===', flush=True)
    finish, wheels, inside = lap_one(seconds=seconds, base_speed=lap1_speed,
                                     quiet=quiet, watch=watch)
    good = bool(inside) and all(inside.values()) and finish.state == 'stopped'
    if not good:
        print('\n1랩이 도착지 구역에 서지 못했습니다. 실차와 같은 규칙으로 '
              '2랩을 잇지 않습니다.', flush=True)
        return False, False

    print('\n=== 2랩 ===', flush=True)
    print(f'빨간불로 시작해 {red_for:.1f}초에 초록으로 바꿉니다.', flush=True)
    tuning = {} if lap2_speed is None else {'speed': lap2_speed}
    poses, states, hits, gaps = lap_two(
        seconds=seconds, quiet=quiet, watch=watch, signal_green_at=red_for,
        **tuning)
    waited = states.count('signal')
    done = bool(states) and states[-1] not in ('signal',)
    print(f'\n신호 대기 {waited / HZ:.2f}초 · 주행 '
          f'{(len(states) - waited) / HZ:.2f}초 · 콘 접촉 '
          f'{sorted(hits) or "없음"}', flush=True)
    return True, done


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='시뮬에서 1랩과 2랩을 차례로 돌린다.')
    parser.add_argument('--watch', action='store_true',
                        help='MuJoCo 창을 열고 실시간 속도로 보여준다')
    parser.add_argument('--lap1-speed', type=int, default=100)
    parser.add_argument('--lap2-speed', type=int, default=None)
    parser.add_argument('--red-for', type=float, default=RED_FOR,
                        metavar='SECONDS', help='초록으로 바뀌기까지')
    parser.add_argument('--seconds', type=float, default=120.0,
                        help='랩당 제한 시간')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args(argv)
    one, two = run(watch=args.watch, lap1_speed=args.lap1_speed,
                   lap2_speed=args.lap2_speed, red_for=args.red_for,
                   seconds=args.seconds, quiet=args.quiet)
    print(f'\n1랩 {"성공" if one else "실패"} · 2랩 '
          f'{"성공" if two else "실패"}')
    return 0 if one and two else 1


if __name__ == '__main__':
    raise SystemExit(main())
