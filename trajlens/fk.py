"""Optional tip-space metrics through MuJoCo forward kinematics."""
import os
from pathlib import Path

import numpy as np

from trajlens.io import TrajError

DEFAULT_XML = "~/UR3_ROS2_PICK_AND_PLACE/ur_rl_training/models/ur3/ur3.xml"


def find_model(xml=None):
    """Model path from the argument, TRAJLENS_UR3_XML, a TRAJLENS_MODELS directory, or the default location."""
    cands = [xml, os.environ.get("TRAJLENS_UR3_XML")]
    if os.environ.get("TRAJLENS_MODELS"):
        cands.append(str(Path(os.environ["TRAJLENS_MODELS"]) / "ur3" / "ur3.xml"))
    cands.append(DEFAULT_XML)
    for c in cands:
        if c and Path(c).expanduser().is_file():
            return str(Path(c).expanduser())
    raise TrajError("MuJoCo model not found; pass --xml or set TRAJLENS_UR3_XML")


def tip_positions(tr, xml=None, site="attachment_site", tool_length=0.0):
    """(N,3) positions of the tool tip for every sample; joints are matched to the model by name."""
    try:
        import mujoco
    except ImportError:
        raise TrajError("tip-space metrics need mujoco (pip install \"trajlens[fk] @ git+https://github.com/darshmenon/trajlens\")")
    model = mujoco.MjModel.from_xml_path(find_model(xml))
    data = mujoco.MjData(model)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
    if sid < 0:
        raise TrajError(f"site {site!r} not in the model")
    adr = []
    for n in tr.names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        if jid < 0:
            raise TrajError(f"joint {n!r} not in the model")
        adr.append(model.jnt_qposadr[jid])
    out = np.zeros((len(tr.t), 3))
    for i, row in enumerate(tr.q):
        data.qpos[adr] = row
        mujoco.mj_kinematics(model, data)
        out[i] = data.site_xpos[sid] + data.site_xmat[sid].reshape(3, 3)[:, 2] * tool_length
    return out


# ---------------------------------------------------------------- URDF forward kinematics (numpy only)

def _rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_rotation(axis, angle):
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) or 1.0)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def parse_urdf_chain(urdf_text, tip_link=None):
    """Joint chain from the root link to tip_link (default: the deepest link) as a list of dicts:
    name, type, origin (4x4), axis. Handles revolute, continuous, prismatic and fixed joints."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(urdf_text)
    by_child, parents = {}, set()
    for j in root.iter("joint"):
        o = j.find("origin")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = _rpy_matrix(*rpy), xyz
        ax = j.find("axis")
        axis = [float(v) for v in ax.get("xyz", "1 0 0").split()] if ax is not None else [1.0, 0.0, 0.0]
        d = dict(name=j.get("name"), type=j.get("type"), origin=T, axis=axis,
                 parent=j.find("parent").get("link"), child=j.find("child").get("link"))
        by_child[d["child"]] = d
        parents.add(d["parent"])
    if not by_child:
        raise TrajError("no joints in the URDF")
    if tip_link is None:                                    # a link that is nobody's parent; deepest chain wins
        leaves = [c for c in by_child if c not in parents]
        def depth(c):
            n = 0
            while c in by_child:
                c, n = by_child[c]["parent"], n + 1
            return n
        tip_link = max(leaves, key=depth)
    if tip_link not in by_child:
        raise TrajError(f"link {tip_link!r} is not a child link in the URDF")
    chain, c = [], tip_link
    while c in by_child:
        chain.append(by_child[c])
        c = by_child[c]["parent"]
    return chain[::-1]


def tip_positions_urdf(tr, urdf_path, tip_link=None, tool_length=0.0):
    """(N,3) tip positions from a URDF with a pure numpy chain; joints are matched to the file by name.
    Works for any serial arm; the tool points along the tip link's z axis."""
    try:
        text = Path(urdf_path).expanduser().read_text()
    except OSError as e:
        raise TrajError(f"cannot read URDF: {e}")
    chain = parse_urdf_chain(text, tip_link)
    moving = [j for j in chain if j["type"] in ("revolute", "continuous", "prismatic")]
    missing = [j["name"] for j in moving if j["name"] not in tr.names]
    if missing:
        raise TrajError(f"joint(s) {missing} of the URDF chain are not in the trajectory; columns: {tr.names}")
    out = np.zeros((len(tr.t), 3))
    for i, row in enumerate(tr.q):
        T = np.eye(4)
        for j in chain:
            T = T @ j["origin"]
            if j["type"] in ("revolute", "continuous"):
                M = np.eye(4)
                M[:3, :3] = _axis_rotation(j["axis"], row[tr.names.index(j["name"])])
                T = T @ M
            elif j["type"] == "prismatic":
                M = np.eye(4)
                M[:3, 3] = np.asarray(j["axis"], float) * row[tr.names.index(j["name"])]
                T = T @ M
        out[i] = T[:3, 3] + T[:3, 2] * tool_length
    return out
