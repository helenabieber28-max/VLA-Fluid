from __future__ import annotations

import math
from typing import Tuple


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def deg_to_rad(value: float) -> float:
    return value * math.pi / 180.0


def rad_to_deg(value: float) -> float:
    return value * 180.0 / math.pi


def normalized_angle_features(angle_rad: float) -> Tuple[float, float]:
    return math.sin(angle_rad), math.cos(angle_rad)
