"""Compare the model's outline with the reference image, as fractions of the total height. Never saves the .blend.

Usage (in steps 1 and 5, before asking for approval):
  blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/compare_outline.py -- refs/<name>_ref.jpg <step>

Reads temp/<name>/outline.json, read by eye from the image, in its pixels:
  {"top": 30, "sole": 848, "scale": "sole", "heel": 0.05,
   "pose": {"hips": {"turn": 20}, "chest": {"turn": 40, "tilt": -5}},
   "rows": {"waist": {"y": 305, "x": [205, 297], "part": "torso"}}}
  top, sole   top of the skull (not of the hair) and lowest point of the shoes
  scale       optional, for compare_measures.py: "leg" (hip-knee-ankle, the default) or "sole" (hip to sole)
  heel        how much the shoes raise the model, in meters (0 without heels). Until the shoes are built, the floor goes down by it
  limits      optional {"width": 0.05, "height": 0.02, "breast": 0.1, "scale": 0.05}: how far a row can be off, the last one in
              compare_measures.py
  pose        optional, for step 1: how the character stands in the image, with the rows of stance.json (see
              apply_pose.py; {} is enough if she faces the viewer). The model is turned like that only for this check, and its arms and
              legs follow the pose points. Read the angles from the image (collar, navel, feet), never adjust them to make a row pass.
              Arms raised over the head pull the skin at the armpits: give them "reach" too, or the bust reads too wide
  rows        left and right edge at one height. "part": body (all but the head), torso, hair, leg.r, leg.l, arm.r or arm.l (the character's sides).
              Leave out what can't be seen: it isn't checked.
              "clothes": true if the edge is loose or folded cloth, not the body: it isn't checked until the model is dressed
  breasts     optional {"l": {"at": [272, 300], "r": 45}}: the circle that fits each breast that can be seen, without the cloth. One is
              enough, since the body is symmetric. It's read as a sphere with its middle on the ribs, so at half its depth it's 1.73 times its
              radius wide and tall, like breast_w and breast_h. How far it stands out is only a guess from that sphere: it's printed,
              but it can't fail. Judge it from the side

It never reads measures.json, so a mistake there shows up here. Widths fail when they're off by more than the
"width" limit, and joint heights by more than "height", a fraction of the total height. A model saved in a pose is compared as it is. Before that,
it takes the "pose" of outline.json, a rough one, or only lowers its arms if there isn't any: elbows and wrists aren't checked yet.
Writes temp/<name>/<step>_outline.png: the image, the image with the model's outline, and the model's silhouette. The arms (blue) and the
legs (green) are drawn on top of the rest (magenta), which goes on below them. Breasts: the image's circle is white, the model's is red.
Exits with an error if a row fails.
"""
import json
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_pose import points as pose_points, pose as pose_like
from clip_test import POSES, posed, set_pose
from measure_model import ARM, ROOT, X, Y, Z, Model, measure

LIMITS = {"width": 0.05, "height": 0.02, "breast": 0.1}  # defaults, not facts: tune them in outline.json
LEG = ("thigh", "shin", "foot", "toe")
JOINTS = {"shoulder": (2, 5, "upperarm"), "hip": (8, 11, "thigh"), "knee": (9, 12, "shin"),
          "elbow": (3, 6, "forearm"), "wrist": (4, 7, "hand")}
LIMBS = {"leg.r": (0, 0.8, 0), "leg.l": (0, 0.8, 0), "arm.r": (0, 0.2, 1), "arm.l": (0, 0.2, 1)}  # drawn in this order, over the rest
REST = (1, 0, 1)
HALF = 3 ** 0.5  # width of a sphere halfway between its middle and its front, in radii


def in_part(groups, part, body):
    """Which vertices belong to a part, from the bone with the highest weight."""
    base = np.array([g.rsplit(".", 1)[0] if g.endswith((".l", ".r")) else g for g in groups])
    if part == "torso":
        return ~np.isin(base, list(ARM | {"head"}))
    if part == "body":
        return base != "head"
    if part == "hair":
        return (base == "head") & (not body)
    kind, side = part.split(".")
    return np.isin(base, LEG if kind == "leg" else list(ARM)) & np.char.endswith(groups, "." + side)


def pieces(arm):
    """[(is the body, posed positions, main bone of every vertex, edges, faces)] of every mesh on the armature."""
    out = []
    for ob in arm.children_recursive:
        if ob.type != "MESH":
            continue
        names = [g.name for g in ob.vertex_groups]
        groups = np.array([names[max(v.groups, key=lambda g: g.weight).group] if v.groups else "" for v in ob.data.vertices])
        out.append((ob.name == "BaseMesh", posed(ob), groups, np.array([e.vertices[:] for e in ob.data.edges]),
                    [tuple(p.vertices) for p in ob.data.polygons]))
    return out


def take_pose(arm, sheet, folder):
    """Leave the model as it was saved if it has a pose (True), or give it the rough one of outline.json (False)."""
    saved = {b.name: b.matrix_basis.copy() for b in arm.pose.bones}
    set_pose(arm, {})
    if any(abs(x) > 1e-4 for b in arm.pose.bones for row in saved[b.name] - b.matrix_basis for x in row):
        for b in arm.pose.bones:
            b.matrix_basis = saved[b.name]
        bpy.context.view_layer.update()
        return True
    if "pose" in sheet:
        pose_like(arm, sheet["pose"], *pose_points(folder), {"l": 0, "r": 0})
    else:
        set_pose(arm, POSES["arms_down"])
    return False


def width(parts, part, z):
    """Width of a part at a height, clothes included, or None if it isn't there."""
    xs = []
    for body, co, groups, edges, _ in parts:
        e = edges[in_part(groups, part, body)[edges].all(axis=1)]
        a, b = co[e[:, 0]], co[e[:, 1]]
        cut = (a[:, Z] - z) * (b[:, Z] - z) < 0
        a, b = a[cut], b[cut]
        xs.append(a[:, X] + (b[:, X] - a[:, X]) * (z - a[:, Z]) / (b[:, Z] - a[:, Z]))
    xs = np.concatenate(xs)
    return np.ptp(xs) if len(xs) else None


def breast(arm, side):
    """Middle of a breast in the current pose, on the ribs, and its depth, width and height at half depth, in meters."""
    m = Model()
    r = measure(m)  # it also finds the heights
    leg = np.linalg.norm(m.joint("thigh.r") - m.joint("shin.r")) + np.linalg.norm(m.joint("shin.r") - m.joint("foot.r"))
    out, wide, high = (r[k] * leg for k in ("breast_out", "breast_w", "breast_h"))
    chest = ~np.isin(np.char.partition(m.group, ".")[:, 0], list(ARM | {"head"}))
    cut = m.section(np.array([0, 0, m.marks["bust"]]), np.array([0, 0, 1.0]), chest)
    cut = cut[cut[:, X] * (1 if side == "l" else -1) > 0]
    middle = cut[cut[:, Y].argmin()] + [0, out, 0]
    bone, world = arm.pose.bones[f"breast.{side}"], arm.matrix_world
    turn = np.array(world @ bone.matrix @ bone.bone.matrix_local.inverted() @ world.inverted())
    return turn[:3, :3] @ middle + turn[:3, 3], out, wide, high


def silhouettes(parts, size, per_meter, at, floor_px, path):
    """Mask of each limb, of the "rest" and of the "seam" between them, at the image's scale. `at`: (meters, pixels) of the same vertical line in both."""
    from render_check import flat
    scene, white, shapes = bpy.data.scenes.new("outline"), flat("outline", (1, 1, 1, 1)), {}
    for body, co, groups, _, faces in parts:
        left, seam = np.ones(len(faces), bool), np.zeros(len(faces), bool)
        for part in (*LIMBS, "rest", "seam"):
            if part in LIMBS:
                inside = in_part(groups, part, body)
                share = np.array([inside[list(f)].mean() for f in faces])
                mine = share == 1
                left &= ~mine
                seam |= (share > 0) & (share < 1)
            else:
                mine = left if part == "rest" else seam
            if mine.any():
                me = bpy.data.meshes.new("outline")
                me.from_pydata(co.tolist(), [], [f for f, keep in zip(faces, mine) if keep])
                me.materials.append(white)
                ob = bpy.data.objects.new("outline", me)
                scene.collection.objects.link(ob)
                shapes.setdefault(part, []).append(ob)
    w, h = size
    cam = bpy.data.objects.new("outline", bpy.data.cameras.new("outline"))
    cam.data.type, cam.data.ortho_scale = "ORTHO", max(w, h) / per_meter
    cam.location = (at[0] + (w / 2 - at[1]) / per_meter, -5, (floor_px - h / 2) / per_meter)
    cam.rotation_euler = (np.pi / 2, 0, 0)
    scene.collection.objects.link(cam)
    scene.camera, r = cam, scene.render
    r.engine, r.film_transparent = "BLENDER_EEVEE", True
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.image_settings.file_format, r.image_settings.color_mode, r.filepath = "PNG", "RGBA", str(path)
    masks = {}
    for part in shapes:
        for other, obs in shapes.items():
            for ob in obs:
                ob.hide_render = other != part
        bpy.ops.render.render(write_still=True, scene=scene.name)
        masks[part] = pixels(bpy.data.images.load(str(path)))[..., 3] > 0.5
    return masks


def pixels(image):
    """Rows from the bottom up."""
    px = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(px)
    return px.reshape(image.size[1], image.size[0], -1)


def grow(mask):
    out = mask.copy()
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not bpy.app.background or len(args) != 2:
        raise SystemExit(__doc__)
    image, step = args
    name = Path(image).stem.removesuffix("_ref")
    if Path(bpy.data.filepath).name != f"{name}.blend":
        raise SystemExit(f"Open assets/models/{name}.blend, not {bpy.data.filepath}")
    folder = ROOT / "temp" / name
    sheet = json.loads((folder / "outline.json").read_text(encoding="utf-8"))
    ref = bpy.data.images.load(str((ROOT / image).resolve()))
    (w, h), tall = ref.size, sheet["sole"] - sheet["top"]
    path = next(p for p in (folder / "pose_fixed.json", folder / "pose.json") if p.is_file())
    frame = json.loads(path.read_text(encoding="utf-8"))[0]
    points = np.array(frame["people"][0]["pose_keypoints_2d"]).reshape(-1, 3)[:, :2] * [w / frame["canvas_width"], h / frame["canvas_height"]]

    arm = bpy.data.objects["armature"]
    arm.data.pose_position = "POSE"
    bpy.context.view_layer.update()
    joint = lambda b: np.array(arm.matrix_world @ arm.pose.bones[b].head)
    final, rough = take_pose(arm, sheet, folder), "pose" in sheet
    print("Compared in", "its own pose" if final else "the rough pose of outline.json" if rough else "the T-pose with its arms lowered")
    parts = pieces(arm)
    body = next(p for p in parts if p[0])
    floor = min(p[1][:, Z].min() for p in parts) - (0 if "standing" in arm else sheet.get("heel", 0))
    limits = LIMITS | sheet.get("limits", {})
    height = body[1][body[2] == "head"][:, Z].max() - floor

    bad = []
    print(f"{'row':18}{'image':>8}{'model':>8}{'off':>8}   (fractions of the total height)")

    def row(label, want, got, off, limit):
        failed = abs(off) > limit
        if failed:
            bad.append(label)
        print(f"{label:18}{want:8.3f}{got:8.3f}{off:+8.1%}{'  <-- FAILS' if failed else ''}")

    for label, r in sheet["rows"].items():
        if r.get("clothes") and not arm.get("dressed"):
            print(f"{label:18}  not checked: the image shows clothes there, and the model isn't dressed")
            continue
        got = None if r["part"].startswith("arm") and not (final or rough) else \
            width(parts, r["part"], floor + (sheet["sole"] - r["y"]) / tall * height)
        if got is None:
            print(f"{label:18}  not checked: no {r['part']} at that height in this step")
            continue
        want, got = (r["x"][1] - r["x"][0]) / tall, got / height
        row(label, want, got, got / want - 1, limits["width"])
    for label, (a, b, bone) in JOINTS.items():
        if label in ("elbow", "wrist") and not final:
            continue
        want = (sheet["sole"] - (points[a][1] + points[b][1]) / 2) / tall
        got = ((joint(f"{bone}.r")[Z] + joint(f"{bone}.l")[Z]) / 2 - floor) / height
        row(f"{label} height", want, got, got - want, limits["height"])
    circles = []  # x, y and radius in the image's pixels, and the color
    per_meter = tall / height
    middle = (joint("upperarm.r")[X] + joint("upperarm.l")[X]) / 2, (points[2][0] + points[5][0]) / 2
    for side, c in sheet.get("breasts", {}).items():
        at, out, wide, high = breast(arm, side)
        for label, got in (("width", wide), ("tallness", high)):
            row(f"breast.{side} {label}", HALF * c["r"] / tall, got / height, got * per_meter / (HALF * c["r"]) - 1, limits["breast"])
        want, got = (sheet["sole"] - c["at"][1]) / tall, (at[Z] - floor) / height
        row(f"breast.{side} height", want, got, got - want, limits["height"])
        print(f"{f'breast.{side} depth':18}{c['r'] / tall:8.3f}{out / height:8.3f}{out * per_meter / c['r'] - 1:+8.1%}  a guess from the sphere: judge it from the side")
        circles += [(*c["at"], c["r"], (1, 1, 1)),
                    (middle[1] + (at[X] - middle[0]) * per_meter, sheet["sole"] - (at[Z] - floor) * per_meter, (wide + high) / 2 / HALF * per_meter, (1, 0, 0))]

    # The model's outline over the image, matched by height and by the middle of the shoulders
    out = folder / f"{step}_outline.png"
    # The floor is at `sole`: shift the camera by the model's lowest point
    with tempfile.TemporaryDirectory() as scratch:  # not `out`: an image viewer would show the unfinished one
        masks = silhouettes(parts, (w, h), per_meter, middle, sheet["sole"] + floor * per_meter, Path(scratch) / "mask.png")
    base = pixels(ref)[..., :3]
    over, shape = base.copy(), np.full((h, w, 3), 0.8)
    # Where a limb joins the body there's no outline to draw, only on the outside
    seam, whole = masks.pop("seam", np.zeros((h, w), bool)), np.any(list(masks.values()), axis=0)
    for _ in range(4):
        seam = grow(seam)
    for part, color in {"rest": REST, **LIMBS}.items():
        if part in masks:
            line = grow(grow(masks[part]) & ~masks[part] & ~(seam & whole))
            over[line] = color
            shape[masks[part]] = 0.1 if part == "rest" else 0.35
            shape[line & (shape[..., 0] < 0.8)] = 0.6  # so a limb shows over the body
    gy, gx = np.mgrid[h - 0.5:0:-1, 0.5:w]
    for x, y, r, color in circles:
        over[abs(np.hypot(gx - x, gy - y) - r) < 1.2] = color
    sheet_px = np.ones((h, 3 * w, 4), np.float32)
    sheet_px[..., :3] = np.concatenate([base, over, shape], axis=1)
    result = bpy.data.images.new("result", 3 * w, h)
    result.pixels.foreach_set(sheet_px.ravel())
    result.filepath_raw, result.file_format = str(out), "PNG"
    result.save()
    print(f"Wrote {out}")
    if bad:
        raise SystemExit(f"FAILED against the image: {', '.join(bad)}")
    print("Every checked row matches the image")


if __name__ == "__main__":
    main()
