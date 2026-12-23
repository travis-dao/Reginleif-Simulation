STEP_HEIGHT_M = 0.05
STEP_LENGTH_M = 0.11
MAX_STEP_LENGTH_M = 0.13

def speed(duty: float, swing_s):
    return (1 - duty) * STEP_LENGTH_M / (duty * swing_s)

WALK_SWING_S = 0.25
WALK_DUTY = 0.75
RUN_SWING_S = 0.20
RUN_DUTY = 0.65

WALK_SPEED_M = speed(WALK_DUTY, WALK_SWING_S)
RUN_SPEED_M = speed(RUN_DUTY, RUN_SWING_S)