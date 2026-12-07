import mujoco
import numpy as np

FOOT_GEOM_NAMES = [f"leg{i}_lower_leg_link_sphere" for i in range(4)]

class FootContactDetector:
    def __init__(self, model: mujoco.MjModel, foot_geom_names=FOOT_GEOM_NAMES, floor_geom_name="floor", force_threshold=2.0):
        self.model = model
        self.force_threshold = force_threshold

        self.floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, floor_geom_name)
        self.foot_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in foot_geom_names]

        if self.floor_id < 0:
            raise ValueError(f"Floor geom '{floor_geom_name}' not found")

        if any(gid < 0 for gid in self.foot_ids):
            raise ValueError("One or more foot geoms were not found")

        self.contact_force = np.zeros(6)
        self.normal_force = np.zeros(len(self.foot_ids))   # N per foot (sum over its floor contacts), last update()

    def update(self, data: mujoco.MjData):
        self.normal_force[:] = 0.0

        for i in range(data.ncon):
            contact = data.contact[i]
            g1, g2 = contact.geom1, contact.geom2

            for leg_idx, foot_id in enumerate(self.foot_ids):
                is_foot_floor_pair = ((g1 == foot_id and g2 == self.floor_id) or (g2 == foot_id and g1 == self.floor_id))

                if not is_foot_floor_pair:
                    continue

                mujoco.mj_contactForce(self.model, data, i, self.contact_force)

                self.normal_force[leg_idx] += max(self.contact_force[0], 0.0)

        return self.normal_force > self.force_threshold