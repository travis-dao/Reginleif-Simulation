import numpy as np

STEP_HEIGHT_M = 0.03
STEP_LENGTH_M = 0.10
MAX_STEP_LENGTH_M = 0.15

def speed(duty: float, swing_s):
    return (1 - duty) * STEP_LENGTH_M / (duty * swing_s)

WALK_SWING_S = 0.30
WALK_DUTY = 0.75
RUN_SWING_S = 0.25
RUN_DUTY = 0.67

WALK_SPEED_M = speed(WALK_DUTY, WALK_SWING_S)
RUN_SPEED_M = speed(RUN_DUTY, RUN_SWING_S)

TURN_SWING_S = 0.30                  # was effectively 0.30 (walk)
TURN_DUTY = 0.75                     # keep at >= 0.75, see below
TURN_RATE_RADPS = np.deg2rad(30.0)   # max yaw rate while turning