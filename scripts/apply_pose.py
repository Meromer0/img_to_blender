"""Pose the finished character like its reference image. Saves the copy; the rest pose stays the T-pose.

Usage (close the copy in Blender first):
  blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/apply_pose.py -- refs/<name>_ref.jpg

The directions of the arms, hands, legs and torso come from pose_fixed.json (or pose.json) in temp/<name>/. What a flat
image doesn't tell is read by eye, in degrees, from temp/<name>/stance.json. All rows are optional:
  hips, chest, head    {"turn", "tilt", "nod"}, measured from facing the viewer, not from the part below
  foot.l, foot.r       {"turn"}
  depth                {bone: degrees}: how much an arm or leg bone points to the viewer (-: away from the viewer).
                       For a finger ("index.r"), it adds up at each of its three joints
  roll                 {bone: degrees}: twist of a forearm or hand. + brings the thumb to the body
  fingers              "l", "r" or "lr": hands whose fingers follow the pose points. Check those points in the image first
"turn" and "tilt": + goes to the viewer's right. "nod": + looks down. Without a "tilt", the chest leans like the image.

It starts from the standing pose (see apply_clothes.py), bends the longer leg until both feet are level, and puts the lowest
point on the floor. Running it again starts over. Run it again after apply_clothes.py, which goes back to the T-pose.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clip_test import posed, set_pose
from measure_model import ROOT

# Bone -> (pose points at its start and end), parents first
LIMBS = {"upperarm.r": (2, 3), "forearm.r": (3, 4), "upperarm.l": (5, 6), "forearm.l": (6, 7),
         "thigh.r": (8, 9), "shin.r": (9, 10), "thigh.l": (11, 12), "shin.l": (12, 13)}
FINGERS = {"thumb": 1, "index": 5, "middle": 9, "ring": 13, "pinky": 17}  # hand point where each one starts
NEXT = {"upperarm": "forearm", "forearm": "hand", "thigh": "shin", "shin": "foot"}


def points(folder):
    """Pose points as (x, up) in pixels, and those of each hand."""
    path = next(p for p in (folder / "pose_fixed.json", folder / "pose.json") if p.is_file())
    person = json.loads(path.read_text(encoding="utf-8"))[0]["people"][0]
    read = lambda k: np.array(person[k]).reshape(-1, 3)[:, :2] * [1, -1]
    hands = {s: read(f"hand_{side}_keypoints_2d") for s, side in (("r", "right"), ("l", "left"))}
    return read("pose_keypoints_2d"), hands


def pose(arm, stance, p, hands, bend):
    """Set every bone's rotation. `bend`: extra knee bend in degrees, per side."""
    set_pose(arm, {})
    world = arm.matrix_world.to_quaternion()
    rest = {b.name: world @ b.matrix_local.to_quaternion() for b in arm.data.bones}
    standing = {b.name: world @ b.matrix.to_quaternion() @ rest[b.name].inverted() for b in arm.pose.bones}
    place = {b.name: arm.matrix_world @ b.head_local for b in arm.data.bones}
    turned = {}  # rotation of each bone from its rest pose, in world space

    def put(name, turn):
        b = arm.pose.bones[name]
        turned[name] = turn
        b.matrix = Matrix.LocRotScale(b.matrix.translation, world.inverted() @ turn @ rest[name], b.matrix.to_scale())
        bpy.context.view_layer.update()

    def about(row, tilt=0):
        v = stance.get(row, {})
        turn = lambda axis, degrees: Matrix.Rotation(math.radians(degrees), 4, axis).to_quaternion()
        return turn("Z", v.get("turn", 0)) @ turn("Y", v.get("tilt", tilt)) @ turn("X", v.get("nod", 0))

    def aim(name, start, flat, depth=0):
        """Swing the bone from the rotation `start` to the image direction `flat`."""
        kind, side = name.split(".")
        now = place[f"{NEXT[kind]}.{side}"] - place[name] if kind in NEXT else rest[name] @ Vector((0, 1, 0))
        flat, depth = flat / np.linalg.norm(flat), math.radians(depth)
        goal = Vector((flat[0] * math.cos(depth), -math.sin(depth), flat[1] * math.cos(depth)))
        roll = math.radians(stance.get("roll", {}).get(name, 0)) * (1 if side == "l" else -1)
        put(name, Quaternion(goal, roll) @ (start @ now).rotation_difference(goal) @ start)

    up = (p[2] + p[5]) / 2 - (p[8] + p[11]) / 2
    hips, chest, head = about("hips"), about("chest", math.degrees(math.atan2(*up))), about("head")
    put("spine", hips)
    put("spine.1", hips.slerp(chest, 0.5))
    for b in ("spine.2", "spine.3", "spine.4"):
        put(b, chest)
    put("kneck", chest.slerp(head, 0.5))
    put("head", head)
    depth = stance.get("depth", {})
    for name, (a, b) in LIMBS.items():
        kind, side = name.split(".")
        foot = about(f"foot.{side}")
        start = {"upperarm": chest, "forearm": turned.get(f"upperarm.{side}"), "thigh": hips.slerp(foot, 0.5), "shin": foot}[kind]
        aim(name, start, p[b] - p[a], depth.get(name, 0) + {"thigh": 1, "shin": -1}.get(kind, 0) * bend[side])
    for side in "rl":
        h = hands[side]
        aim(f"hand.{side}", turned[f"forearm.{side}"], h[9] - h[0], depth.get(f"hand.{side}", 0))
        for finger, first in FINGERS.items() if side in stance.get("fingers", "") else ():
            start = turned[f"hand.{side}"]
            for i in range(3):
                bone = f"{finger}{i + 1}.{side}"
                aim(bone, start, h[first + i + 1] - h[first + i], depth.get(f"{finger}.{side}", 0) * (i + 1))
                start = turned[bone]
        for b in ("foot", "toe"):
            put(f"{b}.{side}", about(f"foot.{side}") @ standing[f"{b}.{side}"])


def main():
    if not bpy.app.background or "--" not in sys.argv:
        raise SystemExit(__doc__)
    name = Path(sys.argv[sys.argv.index("--") + 1]).stem.removesuffix("_ref")
    path, folder = Path(bpy.data.filepath), ROOT / "temp" / name
    if path.name != f"{name}.blend" or path.parent.name != "models":
        raise SystemExit(f"Open assets/models/{name}.blend, not {path}")
    stance = json.loads((folder / "stance.json").read_text(encoding="utf-8")) if (folder / "stance.json").is_file() else {}
    arm, (p, hands) = bpy.data.objects["armature"], points(folder)
    arm.data.pose_position = "POSE"
    joint = lambda b: np.array(arm.matrix_world @ arm.pose.bones[b].head)
    gap = lambda: joint("toe.l")[2] - joint("toe.r")[2]

    # The lower foot belongs to the longer leg: bend that one until both are level
    pose(arm, stance, p, hands, {"l": 0, "r": 0})
    longer, sign = ("r", 1) if gap() > 0 else ("l", -1)
    low, high = 0, 40
    for _ in range(12):
        middle = (low + high) / 2
        pose(arm, stance, p, hands, {"l": 0, "r": 0, longer: middle})
        low, high = (middle, high) if gap() * sign > 0 else (low, middle)
    if abs(gap()) > 0.002:
        raise SystemExit(f"The feet can't be leveled: {gap() * 100:.1f} cm apart")
    meshes = [o for o in arm.children_recursive if o.type == "MESH"]
    floor = min(posed(o)[:, 2].min() for o in meshes)
    root = arm.pose.bones["spine"]
    root.matrix = arm.matrix_world.inverted() @ Matrix.Translation((0, 0, -floor)) @ arm.matrix_world @ root.matrix
    bpy.context.view_layer.update()
    print(f"Leg .{longer} bent {2 * middle:.1f} degrees at the knee, feet {abs(gap()) * 1000:.1f} mm from level, "
          f"lowest point {min(posed(o)[:, 2].min() for o in meshes) * 1000:.1f} mm")

    # Joints against the image, after matching size and position
    bones = {2: "upperarm.r", 3: "forearm.r", 4: "hand.r", 5: "upperarm.l", 6: "forearm.l", 7: "hand.l",
             8: "thigh.r", 9: "shin.r", 10: "foot.r", 11: "thigh.l", 12: "shin.l", 13: "foot.l"}
    want, got = p[list(bones)], np.array([joint(b)[[0, 2]] for b in bones.values()])
    a, b = want - want.mean(axis=0), got - got.mean(axis=0)
    a *= (a * b).sum() / (a * a).sum()
    for bone, off in zip(bones.values(), b - a):
        print(f"{bone:12} {off[0] * 100:+6.1f} cm sideways {off[1] * 100:+6.1f} cm up from the image")
    bpy.ops.wm.save_mainfile()
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
