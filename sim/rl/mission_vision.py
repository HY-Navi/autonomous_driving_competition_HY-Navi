"""Image-only cues for the simulated traffic light and cone detour."""
import cv2
import numpy as np


def blobs(mask):
    # Suppress isolated pixels and join small gaps within the cone silhouette.
    mask = cv2.medianBlur(mask, 3)
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, count):
        x, y, w, h, area = map(int, boxes[i])
        if w >= 3 and h >= 3 and area >= 9:
            yield x, y, w, h, area, labels[y:y+h, x:x+w] == i


def lamp(mask, red):
    height, width = mask.shape
    for x, y, w, h, area, component in blobs(mask):
        # The signal is on the driver's right. Reject the 40/80 red rings by
        # checking both the fill ratio and the centre of the candidate lens.
        cx, cy = (x+w/2)/width, (y+h/2)/height
        if cx < .54 or not (.065 < cy < .39 if red else .25 < cy < .59):
            continue
        clipped = x+w == width
        if not (.35 if clipped else .59) <= w/h <= 1.55 or h > .145*height:
            continue
        if area >= .54*w*h and component[h//2, w//2]:
            return True
    return False


def cones(mask):
    height, width = mask.shape
    total = 0
    for x, y, w, h, area, _ in blobs(mask):
        # A cone extends down to the road, unlike the raised circular signals.
        if y+h < .36*height or h < .058*height or w > .42*width:
            continue
        if x == 0 or x+w == width:
            # Speed-limit rings near the field edge can appear very narrow.
            if h < .20*height:
                continue
        if h >= 1.35*w and area > .20*w*h:
            total += 1
    return total


def detect(rgb):
    """Return single-frame visual cues. The caller handles event order and debounce."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Expected uint8 RGB input')
    image = cv2.GaussianBlur(rgb, (3, 3), .65)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    red = cv2.bitwise_or(cv2.inRange(hsv, (0, 105, 83), (11, 255, 255)),
                         cv2.inRange(hsv, (170, 105, 83), (179, 255, 255)))
    green = cv2.inRange(hsv, (55, 100, 83), (87, 255, 255))
    lime = cv2.inRange(hsv, (32, 88, 63), (54, 255, 255))
    return dict(red_light=lamp(red, True), green_light=lamp(green, False),
                red_cone=cones(red) > 0, green_cones=cones(lime))
