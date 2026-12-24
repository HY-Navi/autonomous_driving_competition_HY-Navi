"""Render the same annotated frame for VNC and offline snapshots."""
import cv2
import numpy as np

WHITE = (240, 240, 240)
ALERT = (50, 140, 255)
OK = (125, 235, 110)
WINDOW = 'HY-Navi | Sensor diagnostics'


def label(image, text, x, y, color=WHITE):
    width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)[0][0]
    scale = .5 * min(1., (image.shape[1] - x - 8) / max(width, 1))
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_scan(image, scan):
    for r in (1, 2, 3):
        cv2.circle(image, (240, 240), r * 70, (76, 76, 76), 1)
        label(image, f'{r}m', 244, 255 - r * 70)
    cv2.arrowedLine(image, (240, 250), (240, 222), WHITE, 2)
    d, angle, valid, spikes = scan
    for i in np.flatnonzero(valid & (d <= 3.3)):
        x = 240 - 70 * np.sin(angle[i]) * d[i]
        y = 240 - 70 * np.cos(angle[i]) * d[i]
        cv2.circle(image, (round(x), round(y)), 4 if spikes[i] else 2, ALERT if spikes[i] else OK, -1)


def render(elapsed, latest, clocks, marker=0):
    view = np.full((580, 1120, 3), 24, np.uint8)
    for sensor, panel in [('camera', view[:, :640]), ('lidar', view[:, 640:])]:
        clock = clocks[sensor]
        if clock.received is None:
            label(panel, f'{sensor}  WAITING | {elapsed:.2f}s', 10, 22, ALERT)
            continue
        info, data = latest[sensor]
        age = elapsed - clock.received
        label(panel, f'{sensor} #{clock.count} at {clock.received:.3f}s   '
              f'gap {info.get("arrival_ms", "-")} ms   age {info.get("age_ms", "-")} ms', 10, 22)
        status = 'STALE' if clock.timed_out else info['events']
        label(panel, f'M{marker}  {elapsed:.2f}s  last {age * 1000:.0f} ms ago   {status or "OK"}',
              10, 46, ALERT if status else OK)
        if data is None or clock.timed_out:
            continue
        image = panel[60:540]
        if sensor == 'camera':
            cv2.resize(data, (640, 480), dst=image)
            if 'pixel_spikes' in status:
                col, row = info['hot_cell']
                left, top = 'ABCD'.index(col) * 160, (int(row) - 1) * 160
                cv2.rectangle(image, (left, top), (left + 159, top + 159), ALERT, 2)
            label(panel, f'light {info["brightness"]}   sharpness {info["sharpness"]}   '
                  f'peak {info["hot_cell"]} {info["hot_pct"]}%', 10, 565)
        else:
            draw_scan(image, data)
            label(panel, f'front {info.get("front_m", "-")} m   invalid {info["invalid_pct"]}%   '
                  f'spikes {info["spikes"]}', 10, 565)
    return view
