"""Picture point -> floor position, for a level floor and a camera with no roll."""
from math import cos, sin, radians
import cv2
import numpy as np


def floor_position(u, v, K, distortion, height_m, tilt_deg):
    """Returns (metres right, metres ahead) of the camera, or None."""
    p = cv2.undistortPoints(np.array([[[u, v]]], np.float64),
                            np.array(K, np.float64), np.array(distortion, np.float64))
    xn, yn = p[0, 0]
    t = radians(tilt_deg)
    down = sin(t) + yn * cos(t)
    if down < 0.05:              # ray is level or going up
        return None
    k = height_m / down
    ahead = k * (cos(t) - yn * sin(t))
    if not 0 < ahead <= 10:      # too far to trust
        return None
    return float(k * xn), float(ahead)
