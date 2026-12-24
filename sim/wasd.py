"""Keyboard practice on the MuJoCo track. No SSH, ROS or serial transport."""
from collections import deque
from functools import lru_cache
from math import cos, degrees, dist, hypot, sin
from time import monotonic
import tkinter as tk

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from .manual import PracticeCar, PracticeKeys


WIDTH, HEIGHT = 1240, 720
VIEWS = ('차량 뒤', '전방 카메라', '트랙 전체')
INK, MUTED, MINT = '#f3f6f8', '#a6b1bc', '#61e4be'
PERIOD = 1 / 30


@lru_cache(maxsize=20)
def font(size, bold):
    weight = 'Bold' if bold else 'Regular'
    for face, index in [(f'NotoSansCJK-{weight}.ttc', 1), ('AppleSDGothicNeo.ttc', 0),
                        ('malgun.ttf', 0), ('DejaVuSans.ttf', 0)]:
        try:
            return ImageFont.truetype(face, size, index=index)
        except OSError:
            continue
    return ImageFont.load_default()


def label(draw, x, y, text, size=16, color=INK, *, bold=False, anchor='lm'):
    draw.text((x, y), text, fill=color, font=font(size, bold), anchor=anchor)


class Practice:
    """Keep input, fixed-step physics and all views on the PC."""

    def __init__(self):
        self.car = PracticeCar()
        self.keys = PracticeKeys()
        self.view = 0
        self.trail = deque(maxlen=600)
        self.distance = 0.
        # Leave room for the chassis and stopping distance before the floor ends.
        self.limits = self.car.model.geom('flat_floor').size[:2] - .26
        self.at_edge = False

    def reset(self):
        self.keys.clear()
        self.car.reset()
        self.trail.clear()
        self.distance = 0.
        self.at_edge = False

    def step(self):
        previous = self.car.pose()[:2]
        if self.at_edge:
            self.keys.clear()
        self.car.step(*self.keys.command())
        xy = self.car.pose()[:2]
        if any(abs(pos) >= limit for pos, limit in zip(xy, self.limits)):
            self.at_edge = True
            self.keys.clear()
        self.distance += dist(previous, xy)
        if not self.trail or dist(self.trail[-1], xy) >= .025:
            self.trail.append(xy)


def surround(scene):
    """Add a half-metre reference grid outside the mat for the display only."""
    identity = np.eye(3).ravel()

    def box(size, pos, color):
        mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_BOX,
                        size, pos, identity, color)
        scene.ngeom += 1

    box((15, 15, .005), (0, 0, -.027), (.135, .17, .195, 1))
    for i in range(-14, 15):
        box((.002, 8, .001), (i / 2, 0, -.021), (.21, .25, .28, 1))
        box((8, .002, .001), (0, i / 2, -.021), (.21, .25, .28, 1))
    light = scene.lights[0]
    light.headlight = 0
    light.pos[:] = (1, 1, 5)
    light.dir[:] = (-.4, -.25, -.88)
    light.ambient[:] = .58
    light.diffuse[:] = .46
    light.castshadow = 1


class Display:
    def __init__(self, practice):
        self.practice = practice
        car = practice.car
        self.map = Image.fromarray(car.track_rgb()).resize((328, 226), Image.Resampling.LANCZOS)
        self.renderer = mj.Renderer(car.model, height=540, width=880)
        self.follow = mj.MjvCamera()
        self.follow.elevation = -36
        self.follow.distance = 1.48

    def camera(self):
        p = self.practice
        x, y, yaw = p.car.pose()
        self.follow.azimuth = degrees(yaw)
        self.follow.lookat[:] = (x + .34 * cos(yaw), y + .34 * sin(yaw), .03)
        camera = (self.follow, 'front', 'top')[p.view]
        self.renderer.update_scene(p.car.data, camera=camera)
        surround(self.renderer.scene)
        return Image.fromarray(self.renderer.render())

    def minimap(self):
        p = self.practice
        view = self.map.copy()
        draw = ImageDraw.Draw(view)
        scale = view.width / 8.6

        def point(x, y):
            return (164 + x * scale, 113 - y * scale)

        if len(p.trail) > 1:
            draw.line([point(*pos) for pos in p.trail], fill=MINT, width=2)
        x, y, yaw = p.car.pose()
        cx, cy = point(x, y)
        arrow = [(cx + r * cos(yaw + a), cy - r * sin(yaw + a))
                 for r, a in ((11, 0), (9, 2.35), (4, 3.14), (9, -2.35))]
        draw.polygon(arrow, fill='#ffb454', outline='#17181b')
        return view

    def frame(self, focused=True):
        p = self.practice
        held = p.keys.held
        steer, speed = p.keys.command()
        frame = Image.new('RGB', (WIDTH, HEIGHT), '#11161c')
        draw = ImageDraw.Draw(frame)
        label(draw, 26, 33, 'HY-NAVI', 24, MINT, bold=True)
        label(draw, 158, 33, 'WASD 주행 연습', 20, bold=True)
        label(draw, 1212, 33, 'MuJoCo    /    PC 모의 주행    ·    실차 연결 없음', 16,
              MUTED, anchor='rm')
        frame.paste(self.camera(), (0, 68))
        draw.rounded_rectangle((18, 84, 164, 118), 7, fill='#11161c')
        label(draw, 30, 100, '0' + str(p.view + 1), 14, MINT, bold=True)
        label(draw, 62, 100, VIEWS[p.view], 15, bold=True)
        if p.at_edge or not focused:
            draw.rounded_rectangle((240, 522, 640, 578), 10, fill='#11161c')
            hint = ('매트 끝에서 정지   ·   R 키로 다시 시작' if p.at_edge else
                    '입력 중지   ·   창을 클릭해 다시 조작하세요')
            label(draw, 440, 549, hint, 17, anchor='mm')

        # The command bytes and simulated speed are different quantities.
        velocity = hypot(*p.car.data.qvel[:2])
        values = [('모의 속도', f'{velocity:.2f} m/s'), ('이동 거리', f'{p.distance:.2f} m'),
                  ('조향 명령', f'{steer}   ' + ('좌' if steer < 90 else '우' if steer > 90 else '직진')),
                  ('속도 명령', f'{speed}   ' + ('전진' if speed == 98 else '정지'))]
        for i, (title, value) in enumerate(values):
            x = i * 220
            if i:
                draw.line((x, 634, x, 695), fill='#343e47')
            label(draw, x + 26, 641, title, 15, MUTED)
            label(draw, x + 26, 676, value, 24, MINT if i == 3 else INK, bold=True)

        draw.rectangle((880, 68, WIDTH, HEIGHT), fill='#1b222b')
        frame.paste(self.minimap(), (896, 84))
        label(draw, 906, 342, '키보드 조작', 18, bold=True)
        label(draw, 1214, 343, '키를 누르는 동안 작동', 14, MUTED, anchor='rm')
        for key, name, x, y in [('w', '전진', 1060, 410), ('a', '왼쪽', 958, 484),
                                ('s', '정지', 1060, 484), ('d', '오른쪽', 1162, 484)]:
            active = key in held
            draw.rounded_rectangle((x - 45, y - 33, x + 45, y + 33), 9,
                                   fill=MINT if active else '#303b47')
            label(draw, x, y - 11, key.upper(), 20, '#11161c' if active else INK,
                  bold=True, anchor='mm')
            label(draw, x, y + 13, name, 14, '#11161c' if active else MUTED, anchor='mm')
        for i, (key, action) in enumerate([('Space', '정지'), ('Tab', '시점 변경'),
                                            ('R', '출발 위치로'), ('Esc', '종료')]):
            y = 557 + i * 40
            label(draw, 909, y, key, 16, MINT if key.lower() in held else INK, bold=True)
            label(draw, 1210, y, action, 16, MUTED, anchor='rm')
        return frame


def main():
    root = tk.Tk()
    root.title('HY-Navi  |  WASD 모의 주행')
    root.resizable(False, False)
    scale = min(1., (root.winfo_screenwidth() - 40) / WIDTH,
                (root.winfo_screenheight() - 110) / HEIGHT)
    size = round(WIDTH * scale), round(HEIGHT * scale)
    practice = Practice()
    display = Display(practice)
    image = ImageTk.PhotoImage(Image.new('RGB', size))
    tk.Label(root, image=image, borderwidth=0).pack()
    pending = {}
    focused = True
    next_step = monotonic()
    last_frame = None

    def press(event):
        key = event.keysym.lower()
        if not focused:
            return 'break'
        if key in pending:
            root.after_cancel(pending.pop(key))  # X11 auto-repeat sends release + press.
            return 'break'
        if key == 'escape':
            root.quit()
        elif key == 'tab':
            practice.view = (practice.view + 1) % len(VIEWS)
        elif key == 'r':
            practice.reset()
        else:
            practice.keys.press(key)
        return 'break'

    def release(event):
        key = event.keysym.lower()

        def finish():
            pending.pop(key, None)
            practice.keys.release(key)

        pending[key] = root.after_idle(finish)
        return 'break'

    def focus(event):
        nonlocal focused
        focused = event.type == tk.EventType.FocusIn
        if not focused:
            for action in pending.values():
                root.after_cancel(action)
            pending.clear()
            practice.keys.clear()

    def tick():
        nonlocal next_step, last_frame
        practice.step()
        # Skip GPU readback while parked, but continue stepping until the car stops.
        state = (focused, practice.view, frozenset(practice.keys.held), practice.keys.command(),
                 practice.at_edge, round(practice.distance, 3),
                 round(hypot(*practice.car.data.qvel[:2]), 3),
                 round(float(practice.car.data.joint('front_left_steering_joint').qpos[0]), 3))
        if state != last_frame:
            frame = display.frame(focused)
            image.paste(frame if size == frame.size else frame.resize(size))
            last_frame = state
        now = monotonic()
        next_step = max(next_step + PERIOD, now)
        root.after(max(1, round((next_step - now) * 1000)), tick)

    root.bind('<KeyPress>', press)
    root.bind('<KeyRelease>', release)
    root.bind('<FocusOut>', focus)
    root.bind('<FocusIn>', focus)
    root.protocol('WM_DELETE_WINDOW', root.quit)
    try:
        tick()
        root.mainloop()
    finally:
        display.renderer.close()
        practice.car.close()
        root.destroy()


if __name__ == '__main__':
    main()
