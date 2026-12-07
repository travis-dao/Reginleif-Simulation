from typing import Tuple
import numpy as np

def minjerk(a: float) -> Tuple[float, float, float, float]:
    """min-jerk 0->1 (b), its integral from 0 (I), and first / second da-derivatives."""
    b = a ** 3 * (10.0 - 15.0 * a + 6.0 * a * a)
    I = a ** 4 * (2.5 - 3.0 * a + a * a)
    db = 30.0 * (a * (1.0 - a)) ** 2
    ddb = 60.0 * a * (1.0 - 3.0 * a + 2.0 * a * a)
    return b, I, db, ddb


def bump(s: float) -> Tuple[float, float]:
    """0->1->0 lift profile with zero vel/acc at both ends, and its ds-derivative."""
    u = s * (1.0 - s)
    return 64.0 * u ** 3, 192.0 * u ** 2 * (1.0 - 2.0 * s)


def wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi

def slew(cur, target, rate, dt):
    return cur + np.clip(target - cur, -rate * dt, rate * dt)