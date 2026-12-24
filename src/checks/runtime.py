"""Exclusive device access and ROS launch lifetime for Jetson checks."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import signal
import subprocess


@contextmanager
def device_lock(path, label):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'{label}이 이미 실행 중입니다. 기존 작업을 먼저 종료하세요.') from error
        yield lock


def motor_lock():
    # The self-contained SSH receiver uses this same lock on the Jetson.
    return device_lock(Path.home() / 'hy-navi-tools/checks/.motor.lock', '실차 조작 또는 바퀴 점검')


@contextmanager
def sensor_launch(*args, env=None, timeout=4):
    launch = subprocess.Popen(['ros2', 'launch', *args], env=env, start_new_session=True)
    try:
        yield launch
    finally:
        if launch.poll() is None:
            launch.send_signal(signal.SIGINT)
            try:
                launch.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(launch.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass  # Exited between wait and killpg.
                launch.wait()
