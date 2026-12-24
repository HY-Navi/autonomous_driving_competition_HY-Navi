"""Jetson side of the WASD SSH session. Sent as one self-contained module."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import secrets
import select
import signal
import subprocess
import sys
import time


# These are targets. The serial bridge limits changes on each actual write.
TURN = 21
MAX_STEP = 15
COMMANDS = {
    b'.': (90, 90), b'a': (90 - TURN, 90), b'd': (90 + TURN, 90),
    b'w': (90, 98), b'l': (90 - TURN, 98), b'r': (90 + TURN, 98),
}
PERIOD = 1 / 30
TIMEOUT = 0.18
MOTOR_TIMEOUT = 0.25
STOP_SIGNALS = (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)


def limited_motor(motor):
    """Limit actual packets, including after skipped ROS messages and timeouts."""
    class ManualMotor(motor.MotorSerial):
        last_steer = motor.NEUTRAL[0]

        def write_step(self, target):
            steer, speed = target
            delta = max(-MAX_STEP, min(MAX_STEP, steer - self.last_steer))
            command = (self.last_steer + delta, speed)
            motor.write_motor_command(self.serial, command)
            self.last_steer = command[0]

        def send_command(self):
            # The supplied ROS subscriber also accepts faster autonomous commands.
            fresh = time.monotonic() - self.command_at <= MOTOR_TIMEOUT
            allowed = fresh and self.command in COMMANDS.values()
            self.write_step(self.command if allowed else motor.NEUTRAL)
            self.serial.read(1024)

        def stop(self):
            try:
                while abs(self.last_steer - motor.NEUTRAL[0]) > MAX_STEP:
                    self.write_step(motor.NEUTRAL)
                    time.sleep(motor.MOTOR_PERIOD_S)
            finally:
                super().stop()

    return ManualMotor


def run_bridge(parent, topic):
    import ctypes

    # Linux PR_SET_PDEATHSIG. Also check for a parent lost before prctl.
    if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) or os.getppid() != parent:
        sys.exit('WASD receiver unavailable')
    from hanyang_finals import motor
    motor.spin_node(limited_motor(motor), ['--ros-args', '-r', 'motor_topic:=' + topic])


def session(send, reader=0, writer=1):
    """One outstanding request at a time, so stalled SSH cannot queue a drive."""
    previous = b'.'
    last = time.monotonic()
    try:
        send(COMMANDS[previous])
        while True:
            started = time.monotonic()
            # The echo acknowledges publication, not physical wheel movement.
            os.write(writer, previous)
            remaining = last + TIMEOUT - time.monotonic()
            if remaining <= 0 or not select.select([reader], [], [], remaining)[0]:
                raise TimeoutError('PC 입력 시간 초과')
            token = os.read(reader, 2)
            if not token:
                return
            now = time.monotonic()
            if now - last >= TIMEOUT:
                raise TimeoutError('지연된 입력 폐기')
            if token not in COMMANDS:
                raise ValueError('잘못된 조작 신호')
            send(COMMANDS[token])
            previous, last = token, now
            time.sleep(max(0, started + PERIOD - time.monotonic()))
    finally:
        send(COMMANDS[b'.'])


def ignore_stop_signals():
    """Do not interrupt the final neutral commands with a second signal."""
    for event in STOP_SIGNALS:
        signal.signal(event, signal.SIG_IGN)


@contextmanager
def motor_bridge():
    """Only the supplied motor bridge owns the serial port and its 250 ms watchdog."""
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from std_msgs.msg import Int16MultiArray

    topic = '/hy_navi/manual_' + secrets.token_hex(8)
    # Reuse the same inline Python source delivered by SSH, replacing --wasd-ssh.
    command = [*sys.orig_argv[:-1], '--wasd-bridge', str(os.getpid()), topic]
    bridge = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=sys.stderr,
                              start_new_session=True)
    try:
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        node = rclpy.create_node('hy_navi_wasd')
        publisher = node.create_publisher(Int16MultiArray, topic, 1)
        deadline = time.monotonic() + 12
        while publisher.get_subscription_count() == 0:
            if bridge.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError('모터 브리지 시작 실패 · /dev/arduino 연결과 점유 상태를 확인하세요.')
            time.sleep(PERIOD)

        def send(command):
            if (bridge.poll() is not None or publisher.get_subscription_count() != 1
                    or node.count_publishers(topic) != 1):
                raise RuntimeError('모터 브리지 또는 명령 송신자 상태가 변경됐습니다.')
            publisher.publish(Int16MultiArray(data=list(command)))

        def hold_neutral(cycles):
            for _ in range(cycles):
                send(COMMANDS[b'.'])
                time.sleep(PERIOD)

        hold_neutral(30)
        try:
            yield send
        finally:
            hold_neutral(10)
    finally:
        # spin_node handles SIGTERM by calling ManualMotor.stop() before closing.
        ignore_stop_signals()
        if bridge.poll() is None:
            bridge.terminate()
            bridge.wait(timeout=3)
        if rclpy.ok():
            rclpy.try_shutdown()
        if bridge.returncode:
            raise RuntimeError('모터 브리지 비정상 종료 · 현장에서 즉시 구동을 차단하세요.')


def run():
    def interrupt(_signum, _frame):
        ignore_stop_signals()
        raise KeyboardInterrupt

    for event in STOP_SIGNALS:
        signal.signal(event, interrupt)
    lock_path = Path.home() / 'hy-navi-tools/checks/.motor.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('다른 실차 조작 또는 바퀴 점검이 실행 중입니다.') from error
        with motor_bridge() as send:
            session(send)


if __name__ == '__main__' and sys.argv[:2] == ['-c', '--wasd-bridge']:
    run_bridge(int(sys.argv[2]), sys.argv[3])
elif __name__ == '__main__' and sys.argv == ['-c', '--wasd-ssh']:
    try:
        run()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        sys.exit(f'WASD 종료 · {error}')
