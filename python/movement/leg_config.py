from dataclasses import dataclass
from typing import Sequence, Tuple


'''
foot_neutral_offset_mag = { 120.0f, 120.0f, -40.0f }
Leg 0 | coxa=135.00, femur=37.03, tibia=112.71
Leg 1 | coxa=45.00, femur=142.97, tibia=67.29
Leg 2 | coxa=135.00, femur=142.97, tibia=67.29
Leg 3 | coxa=45.00, femur=37.03, tibia=112.71

Gait definitions (period / duty / phase offsets / step height / reach) now live in
movement.motion.gait. This module only holds geometry and shared types.
'''

# --------------------------- types ---------------------------

@dataclass
class Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def copy(self) -> "Vec3":
        return Vec3(self.x, self.y, self.z)

    def __add__(self, o: "Vec3") -> "Vec3":
        return Vec3(self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o: "Vec3") -> "Vec3":
        return Vec3(self.x - o.x, self.y - o.y, self.z - o.z)

    def __mul__(self, o):
        """Scalar multiply, or element-wise multiply when o is a Vec3."""
        if isinstance(o, Vec3):
            return Vec3(self.x * o.x, self.y * o.y, self.z * o.z)
        return Vec3(self.x * o, self.y * o, self.z * o)

    __rmul__ = __mul__

    def rotate(self, m: Sequence[Sequence[float]]) -> None:
        """In-place rotation by a 3x3 matrix (row-major), like Vec3::rotate."""
        x, y, z = self.x, self.y, self.z
        self.x = m[0][0] * x + m[0][1] * y + m[0][2] * z
        self.y = m[1][0] * x + m[1][1] * y + m[1][2] * z
        self.z = m[2][0] * x + m[2][1] * y + m[2][2] * z


@dataclass
class Theta3:
    coxa: float = 0.0
    femur: float = 0.0
    tibia: float = 0.0


# --------------------------- leg geometry ---------------------------
FEMUR_LENGTH_MM = 121.0
TIBIA_LENGTH_MM = 195.0
BODY_COXA_X_MM = 75.0

c_max = FEMUR_LENGTH_MM + TIBIA_LENGTH_MM
c_min = abs(FEMUR_LENGTH_MM - TIBIA_LENGTH_MM)


_FOOT_NEUTRAL_MAG = Vec3(101.09696397, 175.10507809, -78.4509872)
_LEG_BASE_MAG = Vec3(46.0, 37.0, 0.0)
_QUADRANT_SIGN = (
    Vec3(+1, +1, +1),  # Front Left
    Vec3(+1, -1, +1),  # Front Right
    Vec3(-1, -1, +1),  # Back Right
    Vec3(-1, +1, +1),  # Back Left
)


class Offset:
    # foot frame, (0,0,0) = hip of leg
    foot_neutral_offset_mag = _FOOT_NEUTRAL_MAG
    # body frame, (0,0,0) = center of body
    leg_base_offset_mag = _LEG_BASE_MAG

    # Per-leg sign for each axis (FL, FR, BR, BL)
    quadrant_sign: Tuple[Vec3, ...] = _QUADRANT_SIGN

    # Leg base position, body frame
    leg_base_pos_bf: Tuple[Vec3, ...] = tuple(s * _LEG_BASE_MAG for s in _QUADRANT_SIGN)

    # Neutral foot position, leg frame
    neutral_foot_pos_lf: Tuple[Vec3, ...] = tuple(s * _FOOT_NEUTRAL_MAG for s in _QUADRANT_SIGN)

    # Neutral foot position, body frame
    neutral_foot_pos_bf: Tuple[Vec3, ...] = tuple(b + n for b, n in zip(leg_base_pos_bf, neutral_foot_pos_lf))