"""Supervise one Jetson run from a visible Linux PC window."""
import argparse
import ipaddress
import os
import subprocess
import sys
import tkinter as tk

from scripts.jetson import WIRED, ssh_command


def vehicle_command(host, live=False, *, onboard=False):
    command = ssh_command(host)
    command[1:1] = ['-T', '-oClearAllForwardings=yes', '-oControlPath=~/.ssh/hy-navi-rl-%C']
    directory = 'autonomous_driving_competition_HY-Navi-RL' if onboard else 'hy-navi-rl'
    remote = (f'cd ~/{directory} && exec ~/miniforge3/bin/conda run --no-capture-output '
              '-n mujoco python -m src.vehicle.reactive')
    if onboard:
        remote += ' --onboard'
    return command + [remote + (' --live --confirmed' if live else '')]


class Panel:
    def __init__(self, root, host, live, *, onboard=False):
        self.root = root
        self.onboard = onboard
        self.command = vehicle_command(host, live, onboard=onboard)
        self.process = None
        self.stopped = False
        self.failed = False
        root.title(f'HY-Navi · {host}')
        root.attributes('-topmost', True)
        root.configure(bg='#14202e', padx=22, pady=18)
        mode = '실차 구동 요청' if live else '모터 미사용'
        if onboard:
            mode += ' · Jetson 자체 제어'
        tk.Label(root, text=f'{mode}   /   {host}', fg='#ffcf73', bg='#14202e',
                 font=('Noto Sans CJK KR', 16, 'bold')).pack()
        self.status = tk.Label(root, text='SSH 연결 준비 중', fg='white', bg='#14202e',
                               font=('Noto Sans CJK KR', 15, 'bold'))
        self.status.pack(pady=10)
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
            except OSError:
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
    args = parser.parse_args(argv)
    if args.live != args.confirmed:
        parser.error('실차 구동은 --live --confirmed 두 옵션이 모두 필요합니다.')
    root = tk.Tk()
    panel = Panel(root, args.host, args.live, onboard=args.onboard)
    if args.record:
        panel.command[-1] += ' --record'
    try:
        root.wait_visibility()
        root.lift()
        root.focus_force()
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
    except (OSError, tk.TclError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit(130)
