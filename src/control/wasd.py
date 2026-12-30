"""Drive the competition car from the Linux PC over a single SSH connection."""
import argparse
import ipaddress
from pathlib import Path
import shlex
import subprocess
import sys
import time
import tkinter as tk

from scripts.jetson import WIRED, ssh_command
from src.vehicle import wasd_receiver as receiver
from .keyboard import KeyBindings


def vehicle_command(host, speed=receiver.DRIVE_BYTE):
    # Use the vehicle's installed Humble runtime. No git, pip or saved payload on the Jetson.
    setup = ('source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash'
             ' && source ~/hanyang_finals/install/setup.bash')
    code = Path(receiver.__file__).read_text(encoding='utf-8')
    remote = (f'{{ {setup}; }} >&2 && '
              'export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=83 RCUTILS_LOGGING_USE_STDOUT=0 && '
              + shlex.join(['exec', '/usr/bin/python3', '-u', '-c', code,
                            '--wasd-ssh', str(int(speed))]))
    command = ssh_command(host)
    command[1:1] = ['-T', '-oClearAllForwardings=yes']
    return command + [shlex.join(['bash', '-c', remote])]


class Keys:
    def __init__(self):
        self.held = set()
        self.armed = False

    def press(self, key):
        if key in self.held:
            return
        if key in ('s', 'space'):
            self.armed = False
        elif key == 'return' and not self.held:
            self.armed = True
        if key in ('w', 'a', 's', 'd', 'space', 'return'):
            self.held.add(key)

    def release(self, key):
        self.held.discard(key)

    def clear(self):
        self.armed = False
        self.held.clear()

    def token(self):
        if not self.armed:
            return b'.'
        turn = int('d' in self.held) - int('a' in self.held)
        row = (b'l', b'w', b'r') if 'w' in self.held else (b'a', b'.', b'd')
        return row[turn + 1]


class Panel:
    def __init__(self, root, host, speed=receiver.DRIVE_BYTE):
        self.root = root
        self.keys = Keys()
        self.commands = receiver.commands(speed)
        self.drive_byte = speed
        self.bindings = KeyBindings(root, self.keys)
        self.failure = None
        self.last = None
        self.expected = b'.'
        root.title(f'HY-Navi  |  실차 WASD  ·  {host}')
        root.configure(bg='#101a27', padx=28, pady=22)
        root.resizable(False, False)

        def label(text, size, color):
            widget = tk.Label(root, text=text, bg='#101a27', fg=color,
                              font=('Noto Sans CJK KR', size, 'bold'))
            widget.pack(pady=4)
            return widget

        label(f'실차 제어   /   {host}', 12, '#ffb657')
        self.status = label('연결 중', 18, 'white')
        self.status.configure(width=31)
        self.values = label('조향 목표 90     속도 명령 90', 14, '#b5cbe3')
        # The same counter the Jetson writes to stderr, shown here so the 5.00 m
        # of yellow dashes can be timed without looking away from the car. This
        # clock includes the SSH round trip, so it reads a little longer than
        # the wheels were driven; the Jetson's line is the one to write down.
        self.hold = label('전진 기록 없음', 12, '#b5cbe3')
        self.hold.configure(width=34)
        self.log = receiver.DriveLog(
            lambda line: self.hold.configure(text='마지막 ' + line))
        label(f'W  전진 {speed}      A  왼쪽      D  오른쪽      Esc  종료', 11, 'white')
        label('S  또는  Space    정지 및 잠금', 12, '#ff948d')
        root.report_callback_exception = self.callback_error

    def callback_error(self, _type, error, _trace):
        self.failure = error
        self.root.quit()

    def run(self, process):
        if process.stdout.read(1) != b'.':
            raise ConnectionError('Jetson이 준비되지 않았습니다. 위 SSH·모터 오류를 확인하세요.')
        self.last = time.monotonic()
        self.output = process.stdin
        self.output.write(self.expected)
        self.root.deiconify()
        self.root.createfilehandler(process.stdout, tk.READABLE, self.exchange)
        try:
            self.watch()
            self.root.mainloop()
        finally:
            self.root.deletefilehandler(process.stdout)
            self.keys.clear()
        if self.failure is not None:
            raise self.failure

    def watch(self):
        if time.monotonic() - self.last >= receiver.TIMEOUT:
            raise TimeoutError('Jetson 응답 시간 초과')
        self.root.after(30, self.watch)

    def exchange(self, stream, _mask):
        try:
            echo = stream.read(1)
            now = time.monotonic()
            if not echo or now - self.last >= receiver.TIMEOUT:
                raise ConnectionError('Jetson 연결이 끊겼거나 응답이 늦습니다.')
            if echo != self.expected:
                raise ConnectionError('Jetson 응답과 마지막 조작 명령이 다릅니다.')
            self.last = now
            self.expected = self.keys.token()
            self.output.write(self.expected)
            steer, speed = self.commands[echo]
            self.values.configure(text=f'조향 목표 {steer}     속도 명령 {speed}')
            self.log.update(speed, now)
            if self.log.byte is not None:
                self.hold.configure(text=f'전진 {self.log.byte} · '
                                         f'{now - self.log.started:.2f}초 · '
                                         f'{self.log.frames}프레임')
            if self.keys.armed:
                self.status.configure(text='조작 가능' if speed == 90 else '전진 명령', fg='#61ebbc')
            else:
                self.status.configure(text='키를 놓고 Enter로 잠금 해제' if self.bindings.focused else '창을 클릭하세요',
                                      fg='#ffb657')
        except Exception as error:
            self.callback_error(type(error), error, None)


def main(argv=None):
    parser = argparse.ArgumentParser(description='리눅스 PC 키보드로 실차 조향 및 구동', allow_abbrev=False)
    parser.add_argument('--drive', action='store_true', required=True, help='실차 모터 사용')
    parser.add_argument('--host', type=ipaddress.IPv4Address, default=WIRED, help='Jetson IPv4 주소')
    parser.add_argument('--speed', type=int, default=receiver.DRIVE_BYTE,
                        help=f'W가 보낼 구동 바이트 {receiver.SPEED_STOP} 정지 ~ '
                             f'{receiver.SPEED_MAX} 최대 (기본 {receiver.DRIVE_BYTE}). '
                             '주황 점선 5.00 m를 W로 지나는 시간이 그 바이트의 속도다')
    args = parser.parse_args(argv)
    if not receiver.SPEED_STOP <= args.speed <= receiver.SPEED_MAX:
        parser.error(f'--speed는 {receiver.SPEED_STOP}에서 {receiver.SPEED_MAX} '
                     '사이여야 합니다.')
    if not sys.stdin.isatty():
        parser.error('PC의 대화형 터미널에서 직접 실행하세요.')
    print(f'실차 {args.host} · 다른 주행 및 바퀴 점검 프로그램을 종료하세요.\n'
          f'첫 시험은 차체를 고정하고 구동륜을 띄우세요. 속도 명령 {args.speed}의 허용 여부,\n'
          '통신 두절 시 독립 정지와 현장 구동 차단 수단을 확인하세요.\n'
          'Arduino 선이 빠지면 마지막 명령이 유지될 수 있습니다.')
    if input('모두 확인했으면 START 입력, 그 외 취소 > ') != 'START':
        return
    root = tk.Tk()
    root.withdraw()
    try:
        panel = Panel(root, args.host, args.speed)
        print('SSH 연결 중 · 비밀번호는 이 터미널에 입력하세요. 모터가 준비되면 조작 창이 열립니다.')
        with subprocess.Popen(vehicle_command(args.host, args.speed), stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, bufsize=0) as process:
            try:
                panel.run(process)
            finally:
                process.stdin.close()  # EOF requests neutral, including on Ctrl+C.
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    raise ConnectionError('SSH 종료 확인 실패') from None
            if process.returncode:
                raise ConnectionError('Jetson 세션이 비정상 종료됐습니다.')
    finally:
        root.destroy()
        print('차량이 멈췄는지 직접 확인하고, 이상 시 즉시 현장에서 구동을 차단하세요.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, tk.TclError, EOFError) as error:
        sys.exit(f'WASD 종료 · {error}')
    except KeyboardInterrupt:
        sys.exit(130)
