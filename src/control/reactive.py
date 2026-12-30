"""Supervise one Jetson run from a visible Linux PC window."""
import argparse
import ipaddress
import os
import subprocess
import sys
import tkinter as tk

from scripts.jetson import WIRED, ssh_command
from src.vehicle.guarded_motor import validate_speed
from src.vehicle.reactive import parse_speed_options, speed_label


def vehicle_command(host, live=False, *, onboard=False, racing=False, mission=False, clone=False,
                    straight_code=98, verified_speed_bound=None):
    validate_speed(straight_code, verified_speed_bound)
    if not mission and (straight_code != 98 or verified_speed_bound is not None):
        raise ValueError('직선 전진 코드는 미션 전용입니다.')
    command = ssh_command(host)
    command[1:1] = ['-T', '-oClearAllForwardings=yes', '-oControlPath=~/.ssh/hy-navi-rl-%C']
    directory = 'autonomous_driving_competition_HY-Navi-RL' if onboard else 'hy-navi-rl'
    preflight = ''
    if clone and not mission:
        raise ValueError('RL 복제본은 미션 전용입니다.')
    if mission:
        from scripts.mission_kit import policy_id, runtime_id
        if not onboard or racing:
            raise ValueError('미션은 Jetson 자체 제어 전용입니다.')
        identifier = policy_id()
        directory = 'hy-navi-mission-' + identifier
        if clone:
            from scripts.mission_kit import clone_directory, clone_preflight
            directory = clone_directory()
            preflight = clone_preflight(directory)+' && '
    if racing:
        if not onboard:
            raise ValueError('카메라 ARS는 Jetson 자체 제어 전용입니다.')
        directory = 'hy-navi-racing-v3'
    remote = (f'cd ~/{directory} && {preflight}exec ~/miniforge3/bin/conda run --no-capture-output '
              '-n mujoco python -m src.vehicle.reactive')
    if onboard:
        remote += ' --onboard'
    if racing:
        remote += ' --racing'
    if mission:
        remote += ' --mission --policy-id ' + identifier + ' --runtime-id ' + runtime_id()
        if verified_speed_bound is not None:
            remote += f' --straight-code {straight_code} --verified-speed-bound {verified_speed_bound}'
    return command + [remote + (' --live --confirmed' if live else '')]


class Panel:
    def __init__(self, root, host, live, *, onboard=False, racing=False, mission=False, clone=False,
                 straight_code=98, verified_speed_bound=None):
        self.root = root
        self.onboard = onboard
        self.mission = mission
        self.command = vehicle_command(host,live,onboard=onboard,racing=racing,mission=mission,
                                       clone=clone, straight_code=straight_code,
                                       verified_speed_bound=verified_speed_bound)
        self.process = None
        self.stopped = False
        self.failed = False
        root.title(f'HY-Navi · {host}')
        root.attributes('-topmost', True)
        root.configure(bg='#14202e', padx=22, pady=18)
        mode = '실차 구동 요청' if live else '모터 미사용'
        if onboard:
            mode += ' · Jetson 자체 제어'
        if mission:
            mode += '\n' + speed_label(straight_code, verified_speed_bound)
        tk.Label(root, text=f'{mode}   /   {host}', fg='#ffcf73', bg='#14202e',
                 font=('Noto Sans CJK KR', 16, 'bold')).pack()
        self.status = tk.Label(root, text='SSH 연결 준비 중', fg='white', bg='#14202e',
                               font=('Noto Sans CJK KR', 15, 'bold'))
        self.status.pack(pady=10)
        self.launch_button = None
        if (racing or mission) and live:
            label = 'RGB + 라이다 미션' if mission else 'ARS 10회차 · 고정 전진 98'
            self.status.configure(text=label+' · 녹화 꺼짐\n경로가 비었고 현장 구동 차단이 가능할 때만 출발')
            launch = '현장 확인 완료 · 녹색 신호 대기' if mission else '현장 확인 완료 · 출발'
            self.launch_button = tk.Button(root, text=launch, command=self.start,
                                           bg='#12614a', fg='white', takefocus=False,
                                           font=('Noto Sans CJK KR', 19, 'bold'), pady=12)
            self.launch_button.pack(fill='x', pady=8)
        button = tk.Button(root, text='정지  STOP', command=self.stop, bg='#c91c29', fg='white',
                           font=('Noto Sans CJK KR', 34, 'bold'), padx=60, pady=22)
        button.pack(fill='x')
        button.bind('<ButtonPress-1>', self.stop)
        tk.Label(root, text='Space / Esc / 창 닫기 · 정지 요청\n차량 상태는 현장에서 확인하세요.',
                 fg='white', bg='#14202e', font=('Noto Sans CJK KR', 13)).pack(pady=8)
        root.bind('<space>', self.stop)
        root.bind('<Escape>', self.stop)
        root.protocol('WM_DELETE_WINDOW', self.stop)
        root.report_callback_exception = self.error

    def error(self, _type, exc, _trace):
        print(exc, file=sys.stderr, flush=True)
        self.failed = True
        self.stop()
        self.root.quit()

    def stop(self, _event=None):
        if self.stopped:
            return
        self.stopped = True
        if self.process is not None:
            stream = self.process.stdin
            try:
                if stream.write(b'!') != 1:
                    self.failed = True
            except (OSError, ValueError):
                self.failed = True
            finally:
                stream.close()
        self.status.configure(text='정지 요청 · 현장 정지 확인 필요')
        if self.process is None:
            self.root.quit()

    def tick(self):
        if self.process.poll() is not None:
            self.process.stdin.close()
            self.stopped = True
            self.root.quit()
            return
        if not self.stopped and not self.onboard:
            try:
                if self.process.stdin.write(b'.') != 1:
                    self.failed = True
                    self.stop()
            except OSError:
                self.failed = True
                self.stop()
        self.root.after(40, self.tick)

    def start(self):
        if self.stopped or self.process is not None:
            return
        if self.launch_button is not None:
            status = '정렬 후 녹색 신호에 출발' if self.mission else '센서·정렬 확인 후 자동 전진'
            self.launch_button.configure(state='disabled', text=status)
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, bufsize=0)
        os.set_blocking(self.process.stdin.fileno(), False)
        self.status.configure(text='SSH 연결 및 실행 요청 중 · 터미널 로그 확인')
        self.tick()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--host', type=ipaddress.IPv4Address, default=WIRED)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--confirmed', action='store_true')
    parser.add_argument('--record', action='store_true', help='Jetson에 원본 영상 저장')
    parser.add_argument('--onboard', action='store_true', help='Jetson 자체 제어 · PC는 정지할 때만 송신')
    parser.add_argument('--racing', action='store_true', help='ARS 조향, 실차는 현장에서 출발 버튼 사용')
    parser.add_argument('--mission', action='store_true', help='RGB·라이다 미션, 기본 모터 미송신')
    parser.add_argument('--clone', action='store_true', help='동일 RL 커밋의 Jetson 복제본에서 실행')
    args = parse_speed_options(parser, argv)
    if args.live != args.confirmed:
        parser.error('실차 구동은 --live --confirmed 두 옵션이 모두 필요합니다.')
    if args.racing and (not args.onboard or args.record):
        parser.error('ARS는 --onboard와 녹화 없이 사용하세요.')
    if args.clone and not args.mission:
        parser.error('--clone은 --mission과 함께 사용하세요.')
    if args.mission and (not args.onboard or args.racing or args.record):
        parser.error('미션은 --onboard 단독 모드로만 실행합니다.')
    root = tk.Tk()
    panel = Panel(root, args.host, args.live, onboard=args.onboard, racing=args.racing,
                  mission=args.mission, clone=args.clone, straight_code=args.straight_code,
                  verified_speed_bound=args.verified_speed_bound)
    if args.record:
        panel.command[-1] += ' --record'
    try:
        root.wait_visibility()
        root.lift()
        root.focus_force()
        if panel.launch_button is None:
            root.after(0, panel.start)
        root.mainloop()
    finally:
        panel.stop()
        root.destroy()
        print('현장에서 실제 정지를 확인하세요. 이상 시 즉시 구동을 차단하세요.', flush=True)
        if panel.process is not None:
            panel.process.wait()
    return 1 if panel.failed else (panel.process.returncode if panel.process else 0)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, tk.TclError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit(130)
