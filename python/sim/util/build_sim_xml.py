import xml.etree.ElementTree as ET
import numpy as np

# Target joint names (and their initial angles, in radians).
INITIAL_JOINT_ANGLES = {
    "leg2_coxa":  2.3562,
    "leg2_femur": 2.7066,
    "leg2_tibia": 0.9200,

    "leg1_coxa":  0.7854,
    "leg1_femur": 2.7066,
    "leg1_tibia": 0.9200,

    "leg3_coxa":  0.7854,
    "leg3_femur": 0.4349,
    "leg3_tibia": 2.2216,

    "leg0_coxa":  2.3562,
    "leg0_femur": 0.4349,
    "leg0_tibia": 2.2216,
}

# draft -> my mappings
LEG_MAP = {
    "fl": "leg0",  # front left
    "fr": "leg1",  # front right
    "rr": "leg2",  # back right
    "rl": "leg3",  # back left
}
JOINT_MAP = {
    "hip_yaw":   "coxa",
    "hip_pitch": "femur",
    "knee":      "tibia",
}


def new_joint_name(old: str) -> str:
    leg, joint = old.split("_", 1)
    return f"{LEG_MAP[leg]}_{JOINT_MAP[joint]}"


def build_sim_xml(src: str, dst: str, damping: float = 0.5, start_height: float | None = None):
    """Rename spider joints, add floor/light, replace/add torque motors (ctrlrange taken from each
    joint's actuatorfrcrange in the source)."""
    tree = ET.parse(src)
    root = tree.getroot()
    wb = root.find("worldbody")

    if start_height is not None:
        wb.find("body[@name='torso_link']").set("pos", f"0 0 {start_height}")

    # Rename the 12 actuated joints (skip the free joint).
    renamed = []
    force_ranges = {}  # new joint name -> actuatorfrcrange string from spider.xml
    for j in wb.iter("joint"):
        old = j.get("name")
        if j.get("type") == "free":
            continue
        new = new_joint_name(old)
        j.set("name", new)
        j.set("damping", str(damping))
        renamed.append(new)
        frc = j.get("actuatorfrcrange")
        if frc is None:
            raise ValueError(f"Joint {old} has no actuatorfrcrange in {src}")
        force_ranges[new] = frc

    missing = set(INITIAL_JOINT_ANGLES) - set(renamed)
    extra = set(renamed) - set(INITIAL_JOINT_ANGLES)
    if missing or extra:
        raise ValueError(f"Joint mismatch. missing={sorted(missing)} extra={sorted(extra)}")

    # Floor and light
    ET.SubElement(wb, "geom", name="floor", type="plane", size="10 10 0.1", pos="0 0 0", rgba="0.8 0.8 0.8 1", contype="1", conaffinity="1")
    ET.SubElement(wb, "light", name="top_light", pos="0 0 5", dir="0 0 -1", diffuse="0.6 0.6 0.6")

    # Torque (motor) actuators, one per joint, in the order of INITIAL_JOINT_ANGLES.
    old_act = root.find("actuator")
    if old_act is not None:
        root.remove(old_act)
    act = ET.SubElement(root, "actuator")
    for name in INITIAL_JOINT_ANGLES:
        ET.SubElement(act, "motor", name=name + "_act", joint=name, gear="1", ctrllimited="true", ctrlrange=force_ranges[name])

    # Update the velocity-limit numerics to the new joint names.
    custom = root.find("custom")
    if custom is not None:
        for n in custom.findall("numeric"):
            old_name = n.get("name")
            if old_name.endswith("_velocity_limit"):
                n.set("name", new_joint_name(old_name[: -len("_velocity_limit")]) + "_velocity_limit")

    ET.indent(tree, space="  ")
    tree.write(dst, encoding="utf-8", xml_declaration=True)


def subtree_inertia(model, data, root):
    com = data.subtree_com[root]
    I = np.zeros((3, 3))
    for b in range(model.nbody):
        if model.body_rootid[b] != model.body_rootid[root] or b == 0:
            continue
        R = data.ximat[b].reshape(3, 3)
        d = data.xipos[b] - com
        I += R @ np.diag(model.body_inertia[b]) @ R.T + model.body_mass[b] * (d @ d * np.eye(3) - np.outer(d, d))
    return I