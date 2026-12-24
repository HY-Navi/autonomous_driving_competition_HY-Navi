"""Locate a working X11 cookie for the vehicle's TigerVNC display."""
import os
from pathlib import Path
import shutil
import subprocess


def setup_vnc_display():
    """Set DISPLAY and XAUTHORITY only after the X server accepts the cookie."""
    if not shutil.which('xdpyinfo'):
        raise RuntimeError('VNC 화면을 확인할 xdpyinfo 명령을 찾지 못했습니다.')
    runtime = os.getenv('XDG_RUNTIME_DIR') or f'/run/user/{os.getuid()}'
    candidates = [os.getenv('XAUTHORITY'), Path(runtime) / 'gdm/Xauthority',
                  Path.home() / '.Xauthority']
    for path in candidates:
        if not path or not os.access(path, os.R_OK):
            continue
        display = {'DISPLAY': ':2', 'XAUTHORITY': str(path)}
        try:
            result = subprocess.run(['xdpyinfo'], env={**os.environ, **display},
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    timeout=3)
        except subprocess.TimeoutExpired:
            continue
        if result.returncode == 0:
            os.environ.update(display)
            return
    raise RuntimeError('VNC 화면 :2 인증 실패 · vncserver -list와 XAUTHORITY를 확인하세요.')
