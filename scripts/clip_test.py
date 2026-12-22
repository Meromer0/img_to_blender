"""Pose a model and count the places where the body goes through itself. Never saves the .blend.

Usage:
  blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/clip_test.py -- refs/<name>_ref.jpg
  blender --background female_model.blend --python-exit-code 1 --python scripts/clip_test.py
With an image it also writes temp/<name>/clip_<pose>.png, with the body covered (see render_check.py).

If the file was saved in a pose (see apply_pose.py), it's tested too, as final_pose.
Run it on the base model too: some contact is normal (e.g. behind a bent knee), so what matters is what the changes added.
Only faces that are more than FAR apart in the T-pose count, to leave out the folds of the skin at the joints.
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_model import Model
from render_check import render

FAR = 0.05  # meters
# Bone -> (world axis, degrees), parents first. Signs are for the right side; the left side mirrors the Y axis
POSES = {
    "t_pose": {},
    "arms_down": {"upperarm": ("Y", -75)},
    "legs_bent": {"thigh": ("X", -80), "shin": ("X", 90)},
}


def set_pose(arm, pose):
    """Pose the armature, starting from the T-pose or, if the shoes change how it stands, from its "standing" pose."""
    standing = json.loads(arm.get("standing", "{}"))
    for b in arm.pose.bones:
        b.matrix_basis = Matrix(standing.get(b.name, Matrix()))
    bpy.context.view_layer.update()
    to_arm = arm.matrix_world.to_3x3().normalized().inverted().to_4x4()
    for bone, (axis, degrees) in pose.items():
        for side in "rl":
            b = arm.pose.bones[f"{bone}.{side}"]
            sign = -1 if side == "l" and axis == "Y" else 1
            turn = to_arm @ Matrix.Rotation(math.radians(sign * degrees), 4, axis) @ to_arm.inverted()
            before = b.matrix.copy()
            b.matrix = Matrix.Translation(before.translation) @ turn @ Matrix.Translation(-before.translation) @ before
            bpy.context.view_layer.update()
            if (b.matrix.to_quaternion().rotation_difference(before.to_quaternion())).angle < math.radians(abs(degrees)) / 2:
                raise SystemExit(f"{b.name} didn't turn: locked or constrained?")


def posed(ob):
    me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    m = np.array(ob.matrix_world)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def main():
    ob, arm = bpy.data.objects["BaseMesh"], bpy.data.objects["armature"]
    if not bpy.app.background:
        raise SystemExit(__doc__)
    image = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else None
    name = Path(image).stem.removesuffix("_ref") if image else None
    if image and Path(bpy.data.filepath).name != f"{name}.blend":
        raise SystemExit(f"Open assets/models/{name}.blend, not {bpy.data.filepath}")
    arm.data.pose_position = "POSE"
    group = Model().group
    skin = ob.material_slots.find("Skin")
    faces = [tuple(p.vertices) for p in ob.data.polygons if p.material_index == skin]
    part = [group[f[0]] for f in faces]

    saved = {b.name: b.matrix_basis.copy() for b in arm.pose.bones}
    set_pose(arm, {})
    rest = posed(ob)
    center = np.array([rest[list(f)].mean(axis=0) for f in faces])
    poses = dict(POSES)
    if any(abs(x) > 1e-4 for b in arm.pose.bones for row in saved[b.name] - b.matrix_basis for x in row):
        poses["final_pose"] = saved
    for pose, turns in poses.items():
        if pose == "final_pose":
            for b in arm.pose.bones:
                b.matrix_basis = saved[b.name]
            bpy.context.view_layer.update()
        else:
            set_pose(arm, turns)
        co = posed(ob)
        tree = BVHTree.FromPolygons(co.tolist(), faces)
        hits = defaultdict(set)
        for a, b in tree.overlap(tree):
            if a < b and np.linalg.norm(center[a] - center[b]) > FAR:
                hits[tuple(sorted((part[a], part[b])))].update((a, b))
        print(f"CLIP {pose}: {sum(map(len, hits.values()))} faces")
        for pair, found in sorted(hits.items(), key=lambda h: -len(h[1])):
            size = np.ptp(np.array([co[list(faces[i])].mean(axis=0) for i in found]), axis=0).max()
            print(f"CLIP   {pair[0]} / {pair[1]}: {len(found)} faces, over {size * 100:.1f} cm")
        # Hair and clothes: against the skin, and against each other
        others = [o for o in arm.children_recursive if o.type == "MESH" and o != ob]
        trees = {o.name: BVHTree.FromPolygons(posed(o).tolist(), [tuple(p.vertices) for p in o.data.polygons]) for o in others}
        for i, (piece, t) in enumerate(trees.items()):
            found = {"skin": len(tree.overlap(t))} | {n: len(t.overlap(u)) for n, u in list(trees.items())[i + 1:]}
            if any(found.values()):
                print(f"CLIP   {piece}: " + ", ".join(f"{k} {v}" for k, v in found.items() if v))
        if image and turns:
            render(image, name, f"clip_{pose}")


if __name__ == "__main__":
    main()
