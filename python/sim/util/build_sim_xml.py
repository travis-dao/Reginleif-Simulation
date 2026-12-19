
import xml.etree.ElementTree as ET
import numpy as np
import math

from movement.util.limits import JointConfig

REF_JOINT_ANGLES_DEG = {
    "leg0_coxa": 90.0, "leg0_femur": 90.0, "leg0_tibia": 90.0, "leg0_ankle": 0,
    "leg1_coxa": 90.0, "leg1_femur": 90.0, "leg1_tibia": 90.0, "leg1_ankle": 180,
    "leg2_coxa": 90.0, "leg2_femur": 90.0, "leg2_tibia": 90.0, "leg2_ankle": 180,
    "leg3_coxa": 90.0, "leg3_femur": 90.0, "leg3_tibia": 90.0, "leg3_ankle": 0,
}
REF_JOINT_ANGLES = {
    k: math.radians(v) for k, v in REF_JOINT_ANGLES_DEG.items()
}

INITIAL_JOINT_ANGLES_DEG = {
    "leg0_coxa": 120, "leg0_femur": 30,  "leg0_tibia": 120, "leg0_ankle": 0,
    "leg1_coxa": 60,  "leg1_femur": 150, "leg1_tibia": 60, "leg1_ankle": 180,
    "leg2_coxa": 120, "leg2_femur": 150, "leg2_tibia": 60, "leg2_ankle": 180,
    "leg3_coxa": 60,  "leg3_femur": 30,  "leg3_tibia": 120, "leg3_ankle": 0,
}
INITIAL_JOINT_ANGLES = {
    k: math.radians(v) for k, v in INITIAL_JOINT_ANGLES_DEG.items()
}

LEG_MAP = {
    "fl": "leg0",
    "fr": "leg1",
    "rr": "leg2",
    "rl": "leg3",
}
JOINT_MAP = {
    "hip_yaw": "coxa",
    "hip_pitch": "femur",
    "knee": "tibia",
}


def new_name(old: str) -> str:
    """Remap leg, joint, and torso names throughout the XML."""

    # Remap torso wherever it appears.
    old = old.replace("torso", "base")

    # Contact exclusion names combine multiple names with "__".
    if "__" in old:
        return "__".join(new_name(part) for part in old.split("__"))

    # Remap the leg prefix while preserving the rest of the name.
    for old_leg, new_leg in LEG_MAP.items():
        prefix = old_leg + "_"
        if old.startswith(prefix):
            remainder = old[len(prefix):]

            # Match compound joint names before splitting on underscores.
            for old_joint, new_joint in JOINT_MAP.items():
                joint_prefix = old_joint + "_"
                if remainder == old_joint:
                    remainder = new_joint
                    break
                if remainder.startswith(joint_prefix):
                    remainder = new_joint + remainder[len(old_joint):]
                    break

            return f"{new_leg}_{remainder}"

    return old


def remap_xml_names(root):
    """
    Rename XML definitions and references consistently.

    First rename all name definitions, then update common MuJoCo
    reference attributes and name-based lists.
    """
    # Attributes that commonly reference named MuJoCo objects.
    reference_attrs = {
        "joint", "joint1", "joint2",
        "body", "body1", "body2",
        "geom", "geom1", "geom2",
        "site", "site1", "site2",
        "mesh",
        "tendon", "actuator",
        "objname", "refname",
        "target", "name",
    }

    # Build a map for every named element, including bodies, joints,
    # geoms, sites, tendons, sensors, actuators, and equality objects.
    name_map = {}
    for elem in root.iter():
        old = elem.get("name")
        if old:
            new = new_name(old)
            if old != new:
                name_map[old] = new

    # Rename all name definitions.
    for elem in root.iter():
        old = elem.get("name")
        if old in name_map:
            elem.set("name", name_map[old])

    # Update references to renamed objects.
    for elem in root.iter():
        for attr in reference_attrs:
            value = elem.get(attr)
            if value in name_map:
                elem.set(attr, name_map[value])

        # MuJoCo custom numeric names often encode a joint name
        # followed by a suffix, e.g. fl_hip_yaw_velocity_limit.
        for attr in ("name",):
            value = elem.get(attr)
            if value:
                for suffix in ("_velocity_limit", "_position_limit", "_effort_limit"):
                    if value.endswith(suffix):
                        base = value[:-len(suffix)]
                        mapped_base = new_name(base)
                        if mapped_base != base:
                            elem.set(attr, mapped_base + suffix)
                        break


def _limit_for(joint_name: str):
    """'leg2_femur' -> JointLimit from ServoConfig (servo degrees, same convention as qpos)."""
    leg, jn = joint_name.split("_", 1)
    return getattr(JointConfig.limits[int(leg[3:])], jn)


def add_blue_skybox(root):
    """Add a procedural blue skybox texture to the MuJoCo XML."""
    asset = root.find("asset")

    if asset is None:
        asset = ET.Element("asset")
        root.insert(0, asset)

    # Remove an existing skybox texture so this is safe to call repeatedly.
    for texture in list(asset.findall("texture")):
        if texture.get("type") == "skybox":
            asset.remove(texture)

    ET.SubElement(asset,"texture",
        name="blue_skybox", type="skybox", builtin="gradient",
        rgb1="0.18 0.48 0.85", rgb2="0.65 0.82 1.0",
        width="512", height="3072",
    )


def add_grid_floor_material(root):
    """Add a procedural grid texture + material for the floor."""
    asset = root.find("asset")

    if asset is None:
        asset = ET.Element("asset")
        root.insert(0, asset)

    # Remove existing versions so this is safe to call repeatedly.
    for tag, name in (("texture", "grid_tex"), ("material", "grid_mat")):
        for elem in list(asset.findall(tag)):
            if elem.get("name") == name:
                asset.remove(elem)

    ET.SubElement(asset, "texture",
        name="grid_tex", type="2d", builtin="checker", mark="edge",
        rgb1="0.82 0.82 0.82", rgb2="0.82 0.82 0.82",
        markrgb="0.35 0.35 0.35",
        width="300", height="300",
    )
    ET.SubElement(asset, "material",
        name="grid_mat", texture="grid_tex",
        texuniform="true", texrepeat="1 1",
        reflectance="0.0",
    )


def build_sim_xml(src: str, dst: str, damping: float = 0.0, start_height: float | None = None):
    """Remap the full XML model and configure the simulation."""
    tree = ET.parse(src)
    root = tree.getroot()
    wb = root.find("worldbody")

    if wb is None:
        raise ValueError(f"No <worldbody> found in {src}")

    # Remap all named elements and references before configuring joints.
    remap_xml_names(root)
    add_blue_skybox(root)
    add_grid_floor_material(root)

    # Increase friction on all foot sphere geoms.
    foot_geoms = []

    for geom in wb.iter("geom"):
        name = geom.get("name", "")

        if name.endswith("_foot_link_geom"):
            geom.set("contype", "1")
            geom.set("conaffinity", "1")
            geom.set("friction", "2.0 0.1 0.1")
            foot_geoms.append(name)

    if not foot_geoms:
        raise ValueError("No foot geoms ending in '_foot_link_geom' found")

    # print(f"Configured foot friction for: {foot_geoms}")

    if start_height is not None:
        torso = wb.find(".//body[@name='base_link']")
        if torso is None:
            raise ValueError("Could not find body 'base'")
        torso.set("pos", f"0 0 {start_height}")

    # Configure actuated joints and collect their force limits.
    renamed = []
    force_ranges = {}

    for joint in wb.iter("joint"):
        name = joint.get("name")

        # Do not configure free joints.
        if joint.get("type") == "free":
            continue

        if name not in INITIAL_JOINT_ANGLES:
            continue

        joint.set("damping", str(damping))

        ref = REF_JOINT_ANGLES[name]
        joint.set("ref", f"{ref:.6f}")

        # limits.py is per-leg, already in the servo/qpos convention -> absolute radians
        lim = _limit_for(name)
        joint.set("limited", "true")
        joint.set("range", f"{math.radians(lim.min_deg):.6f} {math.radians(lim.max_deg):.6f}")

        q0 = INITIAL_JOINT_ANGLES_DEG[name]
        if not (lim.min_deg <= q0 <= lim.max_deg):
            raise ValueError(f"{name}: initial angle {q0} deg outside limits [{lim.min_deg}, {lim.max_deg}]")

        renamed.append(name)

        frc = joint.get("actuatorfrcrange")
        if frc is None:
            raise ValueError(f"Joint {name} has no actuatorfrcrange in {src}")
        force_ranges[name] = frc

    missing = set(INITIAL_JOINT_ANGLES) - set(renamed)
    extra = set(renamed) - set(INITIAL_JOINT_ANGLES)
    if missing or extra:
        raise ValueError(f"Joint mismatch. missing={sorted(missing)}, extra={sorted(extra)}")

    # Build initial keyframe in the same order as the model's joint qpos.
    torso = wb.find(".//body[@name='base_link']")
    if torso is None:
        raise ValueError("Could not find body 'base_link'")

    root_pos = [float(v) for v in torso.get("pos", "0 0 0").split()]
    qpos = [root_pos[0], root_pos[1], root_pos[2], 1.0, 0.0, 0.0, 0.0]
    qpos.extend(INITIAL_JOINT_ANGLES[name] for name in renamed)

    old_keyframe = root.find("keyframe")
    if old_keyframe is not None:
        root.remove(old_keyframe)

    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(keyframe, "key", name="initial", qpos=" ".join(f"{value:.6f}" for value in qpos))

    # Add floor and lighting.
    ET.SubElement(wb, "geom", name="floor", type="plane",
                  size="10 10 0.1", pos="0 0 0", material="grid_mat",
                  contype="1", conaffinity="1", friction="2.0 0.1 0.1")
    ET.SubElement(wb, "light", name="top_light", pos="0 0 5", dir="0 0 -1", diffuse="0.6 0.6 0.6")

    # Replace actuators with one motor per mapped joint.
    old_act = root.find("actuator")
    if old_act is not None:
        root.remove(old_act)

    act = ET.SubElement(root, "actuator")
    for name in INITIAL_JOINT_ANGLES:
        if name not in force_ranges:
            raise ValueError(f"No force range found for {name}")

        ET.SubElement(act, "motor", name=name + "_act", joint=name, gear="1", ctrllimited="true", ctrlrange=force_ranges[name])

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

        I += (R @ np.diag(model.body_inertia[b]) @ R.T + model.body_mass[b] * (d @ d * np.eye(3) - np.outer(d, d)))

    return I
