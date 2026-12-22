"""Shape and color a character's face, after its proportions are final. Saves the copy.

Usage (close the copy in Blender first):
  blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/apply_face.py -- refs/<name>_ref.jpg

Reads temp/<name>/face.json. Every row is optional:
  nose_to_chin, mouth_w, lips_h, nose_size, chin_w: change relative to the base face (-0.2 = 20% smaller). The chin height stays;
                                            the nose, mouth and eyes move with nose_to_chin.
  lips, iris, mole_color: "#RRGGBB"
  mole: [x, z] from the middle of the mouth, as fractions of the head height. +x is the character's left.

The shape goes into a shape key called "face", so it can be run again or switched off. It's a smooth warp of the space
around the face: eyes, teeth and skin move together. Lips and mole are painted by the Skin material, from the position
of each point in the base model ("base_shape", stored by apply_measures.py).
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_model import ROOT, X, Y, Z, Model

# Landmarks of the base model, in meters
MOUTH_AT = 0.40        # mouth line, as a fraction of the way from the nose tip to the chin
MOUTH_HALF = 0.0256
LIPS_UP, LIPS_DOWN = 0.009, 0.0075
IRIS_OPENING = 0.0085  # radius of the clear part of the cornea; the iris is slightly bigger
PUPIL = 0.0040
MOLE_RADIUS = 0.0012


def fade(x, full, zero):
    """1 at `full`, 0 at `zero`, smooth in between."""
    t = np.clip((x - zero) / (full - zero), 0, 1)
    return t * t * (3 - 2 * t)


def linear(color):
    c = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c] + [1]


class Face:
    def __init__(self, base, group, iris, p):
        head = base[group == "head"]
        self.p = p
        self.top, self.nose = head[:, Z].max(), head[head[:, Y].argmin()]
        near = head[head[:, Y] < head[:, Y].min() + 0.04]
        self.chin = near[near[:, Z].argmin()]
        self.eye_top = base[iris][:, Z].max() + 0.016
        self.mouth_z = self.nose[Z] + (self.chin[Z] - self.nose[Z]) * MOUTH_AT

    def drop(self, z):
        """How far the vertical change moves a height."""
        size = self.p.get("nose_to_chin", 0) * (self.nose[Z] - self.chin[Z])
        return size * np.where(z < self.nose[Z], np.clip((z - self.chin[Z]) / (self.nose[Z] - self.chin[Z]), 0, 1),
                               fade(z, self.eye_top, self.top))

    def warp(self, v):
        v, p = v.copy(), self.p
        v[:, Z] += self.drop(v[:, Z])
        nose_z, mouth_z = (z + self.drop(np.array([z]))[0] for z in (self.nose[Z], self.mouth_z))
        front = lambda full, zero: fade(v[:, Y], self.nose[Y] + full, self.nose[Y] + zero)
        ax, dz = abs(v[:, X]), abs(v[:, Z] - mouth_z)
        v[:, Z] += (v[:, Z] - mouth_z) * p.get("lips_h", 0) * fade(dz, LIPS_UP, 0.020) * fade(ax, 0.035, 0.065) * front(0.045, 0.075)
        v[:, X] *= 1 + p.get("mouth_w", 0) * fade(ax, MOUTH_HALF, 0.065) * fade(dz, 0.006, 0.022) * front(0.045, 0.075)
        ax = abs(v[:, X])
        v[:, X] *= 1 + p.get("chin_w", 0) * fade(v[:, Z], self.chin[Z] + 0.008, self.chin[Z] + 0.030) * front(0.045, 0.08) \
            * fade(ax, 0.02, 0.07) * fade(v[:, Z], self.chin[Z] - 0.004, self.chin[Z] - 0.015)
        near = fade(abs(v[:, X]), 0.010, 0.026) * fade(abs(v[:, Z] - nose_z), 0.007, 0.022) * front(0.03, 0.05)
        root = self.nose[Y] + 0.018  # where the nose meets the face
        v[:, X] *= 1 + p.get("nose_size", 0) * near
        v[:, Y] += (np.minimum(v[:, Y], root) - root) * p.get("nose_size", 0) * near
        return v


def soften(v, base, edges, skin, nose, rounds=12):
    """Smooth the nostrils."""
    w = fade(np.linalg.norm(base - (nose + [0, 0.008, -0.003]), axis=1), 0.007, 0.014) * skin * 0.5
    count = np.bincount(edges.ravel(), minlength=len(v))[:, None]
    for _ in range(rounds):
        mean = np.zeros_like(v)
        np.add.at(mean, edges[:, 0], v[edges[:, 1]])
        np.add.at(mean, edges[:, 1], v[edges[:, 0]])
        v = v + (mean / np.maximum(count, 1) - v) * w[:, None]
    return v


def material(ob, name):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    if mat.name not in ob.data.materials:
        ob.data.materials.append(mat)
    mat.use_nodes = True
    return mat, next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), ob.data.materials.find(name)


def paint_eyes(ob, base, p):
    if "iris" not in p:
        return
    me = ob.data
    mats = me.materials
    _, iris, iris_i = material(ob, "Iris")
    iris.inputs["Base Color"].default_value = linear(p["iris"])
    iris.inputs["Metallic"].default_value = 0
    _, pupil, pupil_i = material(ob, "Pupil")
    pupil.inputs["Base Color"].default_value = (0.005, 0.005, 0.007, 1)
    clear, cornea, cornea_i = material(ob, "Cornea")
    cornea.inputs["Alpha"].default_value = 0.04
    cornea.inputs["Roughness"].default_value = 0.05
    clear.surface_render_method = "BLENDED"
    white_i = mats.find("Sclera_Cornea")
    discs = {side: np.array([base[i] for f in me.polygons if f.material_index in (iris_i, pupil_i) for i in f.vertices
                             if base[i][X] * side > 0]) for side in (-1, 1)}
    centers = {s: (d.min(0) + d.max(0)) / 2 for s, d in discs.items()}
    for f in me.polygons:
        if f.material_index in (iris_i, pupil_i, white_i, cornea_i):
            v = base[list(f.vertices)]
            c = centers[1 if v[:, X].mean() > 0 else -1]
            r = np.hypot(v[:, X] - c[X], v[:, Z] - c[Z]).max()
            if f.material_index in (iris_i, pupil_i):
                f.material_index = pupil_i if r < PUPIL else iris_i
            else:
                f.material_index = cornea_i if r < IRIS_OPENING and v[:, Y].max() < c[Y] else white_i


def paint_skin(ob, face, scale, p):
    """Mix the lips and the mole into the Skin color."""
    tree = ob.data.materials["Skin"].node_tree
    nodes, links = tree.nodes, tree.links
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    for n in [n for n in nodes if n.name.startswith("face_")]:
        nodes.remove(n)

    def node(kind, **settings):
        n = nodes.new(kind)
        n.name = "face_" + n.name
        for k, v in settings.items():
            setattr(n, k, v)
        return n

    def calc(op, *args):
        n = node("ShaderNodeMath", operation=op)
        for i, a in enumerate(args):
            if isinstance(a, (int, float, np.floating)):
                n.inputs[i].default_value = float(a)
            else:
                links.new(a, n.inputs[i])
        return n.outputs[0]

    split = node("ShaderNodeSeparateXYZ")
    links.new(node("ShaderNodeAttribute", attribute_name="base_shape").outputs["Vector"], split.inputs[0])
    x, y, z = split.outputs
    front = calc("LESS_THAN", y, face.nose[Y] + 0.045)
    color = None

    def mix(mask, value):
        nonlocal color
        n = node("ShaderNodeMix", data_type="RGBA")
        links.new(calc("MULTIPLY", mask, front), n.inputs["Factor"])
        a, b = [i for i in n.inputs if i.type == "RGBA"]
        a.default_value = bsdf.inputs["Base Color"].default_value
        if color:
            links.new(color, a)
        b.default_value = linear(value)
        color = next(o for o in n.outputs if o.type == "RGBA")

    if "lips" in p:
        half, middle = (LIPS_UP + LIPS_DOWN) / 2, face.mouth_z + (LIPS_UP - LIPS_DOWN) / 2
        curve = calc("SUBTRACT", 1, calc("POWER", calc("ABSOLUTE", calc("DIVIDE", x, MOUTH_HALF)), 2))
        inside = calc("SUBTRACT", calc("MULTIPLY", curve, half), calc("ABSOLUTE", calc("SUBTRACT", z, middle)))
        n = calc("DIVIDE", inside, 0.0015)
        mix(calc("MINIMUM", calc("MAXIMUM", n, 0), 1), p["lips"])
    if "mole" in p:
        size = face.top - face.chin[Z]
        mouth = np.array([[0, face.nose[Y] + 0.01, face.mouth_z]])
        goal = face.warp(mouth)[0] + [p["mole"][0] * size * scale[Z] / scale[X], 0, p["mole"][1] * size]
        at = goal.copy()
        for _ in range(30):  # the point of the base face that ends up at the goal
            at += (goal - face.warp(at[None])[0]) * [1, 0, 1]
        far = calc("SQRT", calc("ADD", calc("POWER", calc("SUBTRACT", x, at[X]), 2), calc("POWER", calc("SUBTRACT", z, at[Z]), 2)))
        mix(calc("LESS_THAN", far, MOLE_RADIUS), p.get("mole_color", "#7A5F54"))
    if color:
        links.new(color, bsdf.inputs["Base Color"])


def main():
    if not bpy.app.background or "--" not in sys.argv:
        raise SystemExit(__doc__)
    name = Path(sys.argv[sys.argv.index("--") + 1]).stem.removesuffix("_ref")
    path = Path(bpy.data.filepath)
    if path.name != f"{name}.blend" or path.parent.name != "models":
        raise SystemExit(f"Open assets/models/{name}.blend, not {path}")
    p = json.loads((ROOT / "temp" / name / "face.json").read_text(encoding="utf-8"))
    unknown = set(p) - {"nose_to_chin", "mouth_w", "lips_h", "nose_size", "chin_w", "lips", "mole", "mole_color", "iris"}
    if unknown:
        raise SystemExit(f"Unknown rows in face.json: {unknown}")
    ob = bpy.data.objects["BaseMesh"]
    me = ob.data
    if "base_shape" not in me.attributes:
        raise SystemExit("Run apply_measures.py first")
    if me.shape_keys:
        if [k.name for k in me.shape_keys.key_blocks] != ["Basis", "face"]:
            raise SystemExit("There are other shape keys: not touching them")
        ob.shape_key_clear()

    base = np.empty(len(me.vertices) * 3, np.float32)
    me.attributes["base_shape"].data.foreach_get("vector", base)
    base = base.reshape(-1, 3).astype(float)
    m = Model()
    names = me.materials
    verts = lambda *which: np.array(sorted({i for f in me.polygons if names[f.material_index].name in which for i in f.vertices}))
    teeth = verts("Teeth")
    scale = np.array([np.polyfit(base[teeth][:, a], m.co[teeth][:, a], 1)[0] for a in (X, Y, Z)])
    face = Face(base, m.group, verts("Iris", "Pupil"), p)
    skin = np.zeros(len(base))
    skin[verts("Skin")] = 1
    new = face.warp(base)
    if p.get("nose_size"):
        new = soften(new, base, m.edges, skin, face.nose)

    current = np.array([v.co for v in me.vertices])
    ob.shape_key_add(name="Basis")
    key = ob.shape_key_add(name="face")
    key.data.foreach_set("co", (current + (new - base) * scale).astype(np.float32).ravel())
    key.value = 1
    paint_eyes(ob, base, p)
    paint_skin(ob, face, scale, p)

    # Result, as fractions of the head height
    size = face.top - face.chin[Z]
    edge = np.array([[0, face.nose[Y] + 0.01, face.mouth_z + h] for h in (LIPS_UP, -LIPS_DOWN)])
    lips = np.where((skin > 0) & (abs(base[:, Z] - face.mouth_z) < 0.002) & (base[:, Y] < face.nose[Y] + 0.045))[0]
    corner = lips[abs(abs(base[lips][:, X]) - MOUTH_HALF).argmin()]
    tip = np.where((base == face.nose).all(1))[0][0]
    ratio = scale[X] / scale[Z]
    print(f"\n{'row':16}{'before':>8}{'after':>8}")
    for row, f in (("nose_to_chin", lambda v: v[tip][Z] - face.chin[Z]), ("mouth_w", lambda v: 2 * abs(v[corner][X]) * ratio)):
        print(f"{row:16}{f(base) / size:8.3f}{f(new) / size:8.3f}")
    print(f"{'lips_h':16}{np.ptp(edge[:, Z]) / size:8.3f}{np.ptp(face.warp(edge)[:, Z]) / size:8.3f}")
    moved = np.linalg.norm(new - base, axis=1) > 1e-6
    print(f"Moved {moved.sum()} vertices, lowest at {base[moved][:, Z].min() - face.chin[Z]:+.3f} m from the chin")
    outside = (moved & ~np.isin(m.group, ["head", "kneck", "spine.4"])).sum()
    if outside:
        raise SystemExit(f"{outside} vertices of the body would move: not saved")
    bpy.ops.wm.save_mainfile()
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
