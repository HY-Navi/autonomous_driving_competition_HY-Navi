"""Single-frame traffic cues from an RGB pinhole camera, without a map or pose."""
from math import cos, sin, sqrt

import cv2
import numpy as np

from .adaptive import HEIGHT


def transverse(rgb, pitch):
    """Distance from base_link to a continuous transverse stripe on the ground."""
    h, w = rgb.shape[:2]
    f = h * sqrt(3) / 2
    v = (np.arange(h) + .5 - h/2) / f
    depth = HEIGHT / np.maximum(.01, sin(pitch) + v*cos(pitch))
    distance = .252245 + depth*(cos(pitch) - v*sin(pitch))
    # Sample the central 20 cm of pavement. A checker has alternating gaps.
    columns = np.int32(w/2 + np.linspace(-.10, .10, 35)*f / depth[:, None])
    value = np.min(rgb[np.arange(h)[:, None], columns], axis=2).astype(float)
    # Compare with neighbouring asphalt just before and after a 35 mm stripe.
    offset = np.maximum(2, np.rint(.038*f*HEIGHT/depth**2).astype(int))
    rows = np.arange(h)
    background = np.maximum(value[(rows-offset).clip(0, h-1)], value[(rows+offset).clip(0, h-1)])
    votes = ((value > 110) & (value - background > 35)).mean(axis=1)
    candidates = np.flatnonzero((votes > .68) & (distance < 1.65))
    if not candidates.size:
        return None
    peak = candidates[votes[candidates].argmax()]
    near = candidates[np.abs(candidates-peak) <= offset[peak]]
    return float(np.average(distance[near], weights=votes[near]))


def numeral(rgb, x, y, w, h):
    """The left digit of 80 has a lower-left stroke absent on 40."""
    # Estimate the centre from the bottom of the ring when clipped at the top.
    cx, cy = x+w/2, y+h-max(h, w*1.06)/2
    top, bottom = round(cy-.21*w), round(cy+.21*w)
    if top < 0 or w < 23 or x+w == rgb.shape[1]:
        return None
    ink = rgb[top:bottom, round(cx-.29*w):round(cx-.01*w)].max(axis=2)
    if ink.size == 0:
        return None
    # Normalise the glyph bounding box, including narrow slanted numerals.
    yy, xx = np.where(ink < 138)
    if not len(xx) or np.ptp(yy) < 5 or np.ptp(xx) < 3:
        return None
    glyph = ink[yy.min():yy.max()+1, xx.min():xx.max()+1]
    glyph = cv2.resize(glyph, (16, 20))
    return 80 if glyph[16:, :8].mean() < 176 else 40


def observe(rgb, pitch):
    """Return lamp and sign visibility and a relative line distance. Pitch is radians."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Expected uint8 RGB')
    h, w = rgb.shape[:2]
    result = dict(red=False, green=False, line_m=transverse(rgb, pitch),
                  sign_40=False, sign_80=False)
    hsv = cv2.cvtColor(cv2.GaussianBlur(rgb[:h//3], (3, 3), .55), cv2.COLOR_RGB2HSV)
    red = (cv2.inRange(hsv, (0, 110, 110), (10, 255, 255))
           | cv2.inRange(hsv, (170, 110, 110), (179, 255, 255)))
    green = cv2.inRange(hsv, (55, 110, 110), (87, 255, 255))
    for colour, mask in [('red', red), ('green', green)]:
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, dx, dy = cv2.boundingRect(contour)
            if x+dx/2 < .53*w or min(dx, dy) < 3:
                continue
            fill = np.count_nonzero(mask[y:y+dy, x:x+dx])/(dx*dy)
            if colour == 'red' and .18 < fill < .54 and .6 < dx/dy < 1.4:
                speed = numeral(rgb, x, y, dx, dy)
                if speed:
                    result[f'sign_{speed}'] = True
            if fill < .55 or not .55 < dx/dy < 1.65 or dx > .105*w:
                continue
            # Look for the dark housing adjacent to the lit lens. A red cone
            # and a speed-limit ring have no stack of dark lenses.
            i = y+dy if colour == 'red' else max(0, y-dy)
            housing = rgb[i:i+dy, x:x+dx] if colour == 'red' else rgb[i:y, x:x+dx]
            if housing.size and (housing.max(axis=2) < 85).mean() > .45:
                result[colour] = True
    return result
