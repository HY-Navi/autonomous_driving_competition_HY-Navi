"""Use EGL for offscreen MuJoCo rendering on Linux without a display."""
import os
import sys


# MuJoCo chooses a rendering backend at import time. Respect an explicit choice.
if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
    os.environ.setdefault('MUJOCO_GL', 'egl')
