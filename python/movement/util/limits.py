from dataclasses import dataclass


@dataclass(frozen=True)
class JointLimit:
    min_deg: float
    max_deg: float

    def clamp(self, angle: float) -> float:
        return max(self.min_deg, min(angle, self.max_deg))


@dataclass(frozen=True)
class LegJointLimits:
    coxa: JointLimit
    femur: JointLimit
    tibia: JointLimit
    ankle: JointLimit


class JointConfig:
    limits = [
        LegJointLimits(  # Front Left (0)
            coxa=JointLimit(45.0, 180.0),
            femur=JointLimit(0.0, 135.0),
            tibia=JointLimit(0.0, 140.0),
            ankle=JointLimit(0.0, 140.0),
        ),
        LegJointLimits(  # Front Right (1)
            coxa=JointLimit(0.0, 135.0),
            femur=JointLimit(45.0, 180.0),
            tibia=JointLimit(40.0, 180.0),
            ankle=JointLimit(40.0, 180.0),
        ),
        LegJointLimits(  # Back Right (2)
            coxa=JointLimit(45.0, 170.0),
            femur=JointLimit(45.0, 180.0),
            tibia=JointLimit(40.0, 180.0),
            ankle=JointLimit(40.0, 180.0),
        ),
        LegJointLimits(  # Back Left (3)
            coxa=JointLimit(10.0, 135.0),
            femur=JointLimit(0.0, 135.0),
            tibia=JointLimit(0.0, 140.0),
            ankle=JointLimit(0.0, 140.0),
        ),
    ]