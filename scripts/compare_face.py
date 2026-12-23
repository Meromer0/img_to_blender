"""Compare the model's face with the reference image, feature by feature. Never saves the .blend.

Usage (step 2, after apply_face.py):
  blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/compare_face.py -- refs/<name>_ref.jpg <step>

Reads temp/<name>/face_outline.json, read by eye from a close-up of the image, in the pixels of the whole image. Sides are the
character's. Leave out what hair, hands or the turn of the head hide: the face is symmetric, so one side is enough.
  top, chin    height of the top of the skull (not of the hair) and of the lowest point of the chin: they set the scale
  pose         {"turn", "tilt", "nod"} of the head, in degrees, as in stance.json. Read it from the image (one eye looks narrower than
               the other, the nose leaves the middle), never adjust it to make a row pass
  eye.r, eye.l       outline of the opening, inside the line of the lashes: [[x, y], ...]
  iris.r, iris.l     {"at": [x, y], "r": radius}
  brow.r, brow.l     [[x, y], [x, y], [x, y]]: inner end, middle and outer end
  nose               [x, y] of the tip
  mouth              line of the mouth, from one corner to the other: [[x, y], ...]
  lip                [x, y] of the lower edge of the lower lip
  ear.r, ear.l       outline of the ear. Only its top, its bottom and its outer edge are compared
  jaw                edge of the face from one cheek, down around the chin, up to the other one: [[x, y], ...]. It's compared at up to three
                     heights: the nose, the mouth and halfway from the mouth to the chin
  limits             optional {"place": 0.02, "size": 0.1}: how far a point can be off, as a fraction of the head height, and a size

The head of the model is turned like that only for this check, with the T-pose's head, so it works in any step. Both are matched by the chin and
the head height, and sideways as well as they can be, because the picture has no middle line to measure from. A front view can't show
the depth of the nose, the cheeks or the chin: judge it from the side.
It measures the model's mesh and where apply_face.py paints the iris and the brows, not whether the values were right.
Writes temp/<name>/<step>_face_outline.png: the image, the image with the model's lines, and the model with the image's lines (white).
Eyes and irises are red, brows orange, the nose and the mouth blue, the ears green and the edge of the face magenta.
Exits with an error if a row fails.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_face import IRIS, LIPS_DOWN, LOOK, MOUTH_AT, MOUTH_HALF
from compare_outline import grow, pixels
from measure_model import ROOT, X, Y, Z, Model

LIMITS = {"place": 0.02, "size": 0.1}  # defaults, not facts: tune them in face_outline.json
ZOOM = 6  # pixels drawn for each pixel of the image
# Base model, in meters: where the ear is (x from, y from, y to, z from, z to), and how far back the face goes.
# The skull gets wider toward the top of the ear, so x starts further out there: EAR_SLOPE meters per meter above EAR_WIDENS
EAR, EAR_WIDENS, EAR_SLOPE = (0.070, -0.025, 0.045, 1.632, 1.708), 1.67, 0.45
FACE_BACK = 0.0
EYES = ("Sclera_Cornea", "Iris", "Pupil", "Cornea")
COLORS = {"eye": (1, 0, 0), "iris": (1, 0, 0), "brow": (1, 0.45, 0), "nose": (0, 0.2, 1), "mouth": (0, 0.2, 1), "lip": (0, 0.2, 1),
          "ear": (0, 0.7, 0), "jaw": (1, 0, 1)}


class Head:
    """The model's head turned like the image. Points are (across, up) in meters from the chin."""
    def __init__(self, p, turn):
        ob = bpy.data.objects["BaseMesh"]
        me, self.p, self.m = ob.data, p, Model()
        if "base_shape" not in me.attributes:
            raise SystemExit("Run apply_measures.py first")
        base = np.empty(len(me.vertices) * 3, np.float32)
        me.attributes["base_shape"].data.foreach_get("vector", base)
        self.base, self.rest = base.reshape(-1, 3).astype(float), self.m.co
        self.polys = [tuple(f.vertices) for f in me.polygons]
        self.mat = np.array([me.materials[f.material_index].name for f in me.polygons])
        head = self.m.group == "head"
        self.inside = np.array([head[list(f)].all() for f in self.polys])
        skin, x, y, z = self.mat == "Skin", *self.base.T
        ear = (abs(x) > EAR[0] + EAR_SLOPE * np.maximum(z - EAR_WIDENS, 0)) & (y > EAR[1]) & (y < EAR[2]) & (z > EAR[3]) & (z < EAR[4])
        self.kinds = {"eye": self.inside & np.isin(self.mat, EYES), "skin": self.inside & skin,
                      "ear": self.inside & skin & np.array([ear[list(f)].all() for f in self.polys]),
                      "jaw": self.inside & skin & np.array([(y[list(f)] < FACE_BACK).all() for f in self.polys])}
        self.turned = self.rest @ np.array(turn.to_3x3()).T
        face = np.unique(np.concatenate([self.polys[i] for i in np.flatnonzero(self.kinds["jaw"])]))
        self.chin = self.turned[face][:, Z].min()
        self.size = self.turned[head][:, Z].max() - self.chin
        self.turned = self.turned - [0, 0, self.chin]
        self.trees = {(k, name): (BVHTree.FromPolygons(co.tolist(), [self.polys[i] for i in np.flatnonzero(self.kinds[k])]), co, np.flatnonzero(self.kinds[k]))
                      for k in ("skin", "eye") for name, co in (("base", self.base), ("rest", self.rest))}

    def follow(self, x, z, kind="skin", shape="base"):
        """Where the point of the front of the face at (x, z) of the base model (or of the finished one) ends up."""
        tree, co, index = self.trees[kind, shape]
        hit = tree.ray_cast(Vector((x, -1, z)), Vector((0, 1, 0)))
        if hit[0] is None:
            raise SystemExit(f"Nothing at ({x:.3f}, {z:.3f}) of the {kind}")
        poly = list(self.polys[index[hit[2]]])
        return (np.array(poly_3d_calc([Vector(co[i]) for i in poly], hit[0])) @ self.turned[poly])[[X, Z]]

    def features(self):
        """Lines and points that aren't edges of the mesh."""
        p, out = self.p, {}
        nose, chin = self.base[self.m.nose], self.base[self.m.chin]
        mouth_z = nose[Z] + (chin[Z] - nose[Z]) * MOUTH_AT
        out["nose"] = self.turned[self.m.nose][[X, Z]]
        out["mouth"] = np.array([self.follow(x, mouth_z) for x in np.linspace(-MOUTH_HALF, MOUTH_HALF, 21)])
        out["lip"] = self.follow(0, mouth_z - LIPS_DOWN)
        head = self.rest[self.m.group == "head"]
        low, tall = self.rest[self.m.chin][Z], head[:, Z].max() - self.rest[self.m.chin][Z]
        for side, s in (("r", -1), ("l", 1)):
            if "brow_line" in p:
                # The same curve that apply_face.py paints through the three points
                (x0, _), _, (x1, _) = line = np.array(p["brow_line"], float)
                curve = np.polyfit((line[:, 0] - x0) / (x1 - x0), line[:, 1], 2)
                t = np.linspace(0, 1, 15)
                out[f"brow.{side}"] = np.array([self.follow(s * a * tall, low + b * tall, shape="rest") for a, b in zip(x0 + t * (x1 - x0), np.polyval(curve, t))])
            if "iris_size" in p:
                (right, up), wide, high = p.get("gaze", (0, 0)), 1 + p.get("eye_w", 0), 1 + p.get("eye_h", 0)
                at = s * LOOK[0] + right / wide, LOOK[1] + up / high
                reach = p["iris_size"] / high
            else:
                at, reach = (s * IRIS[0], IRIS[1]), 0.0095
            # The lids can hide its top and its bottom, but not from a ray that only looks at the eye
            ends = [self.follow(at[0], at[1] + k * reach * 0.6, "eye") for k in (-1, 1)]
            out[f"iris.{side}"] = self.follow(*at, "eye"), np.linalg.norm(ends[1] - ends[0]) / 1.2
        return out


def draw(canvas, points, color, w):
    """A line through the points, or a dot, in the canvas' own pixels (rows from the top)."""
    points = np.atleast_2d(np.array(points, float))
    for a, b in zip(points, points[1:] if len(points) > 1 else points):
        (l, t), (r, o) = np.maximum(np.minimum(a, b) - w - 1, 0).astype(int), np.maximum(np.maximum(a, b) + w + 2, 0).astype(int)
        spot = canvas[t:o, l:r]
        gy, gx = np.mgrid[t:t + spot.shape[0], l:l + spot.shape[1]] + 0.5
        d = b - a
        k = np.clip(((gx - a[0]) * d[0] + (gy - a[1]) * d[1]) / max(d @ d, 1e-9), 0, 1)
        spot[np.hypot(gx - a[0] - k * d[0], gy - a[1] - k * d[1]) <= w / 2] = color


def ring(at, r):
    a = np.linspace(0, 2 * math.pi, 49)
    return np.stack([at[0] + r * np.cos(a), at[1] + r * np.sin(a)], axis=1)


def shots(head, box, size, path):
    """The head as it looks, and the mask of each kind of feature. `box`: left, right, bottom and top in meters; `size` in pixels."""
    source, scene = bpy.data.objects["BaseMesh"], bpy.data.scenes.new("face")
    ob = bpy.data.objects.new("face", source.data.copy())
    if ob.data.shape_keys:
        ob.shape_key_clear()
    ob.data.vertices.foreach_set("co", head.turned.astype(np.float32).ravel())
    black, white = (bpy.data.materials.new(n) for n in ("face black", "face white"))
    for mat, color in ((black, (0, 0, 0, 1)), (white, (1, 1, 1, 1))):
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        nodes.clear()
        emit, out = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
        emit.inputs["Color"].default_value = color
        mat.node_tree.links.new(emit.outputs[0], out.inputs["Surface"])
    import bmesh
    objects = {}
    for kind in ("look", "eye", "ear", "jaw"):
        # For the edge of the face only the front of the head is there: the neck and the back would fill the outline
        keep = head.kinds["jaw"] if kind == "jaw" else head.inside
        me = ob.data.copy()
        if kind != "look":
            me.materials.clear()
            for mat in (black, white):
                me.materials.append(mat)
            me.polygons.foreach_set("material_index", head.kinds[kind].astype(np.int32))
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.flatnonzero(~keep)], context="FACES")
        bm.to_mesh(me)
        bm.free()
        objects[kind] = bpy.data.objects.new(kind, me)
        scene.collection.objects.link(objects[kind])
    left, right, bottom, top = box
    cam = bpy.data.objects.new("face cam", bpy.data.cameras.new("face cam"))
    cam.data.type, cam.data.ortho_scale = "ORTHO", max(right - left, top - bottom)
    cam.location, cam.rotation_euler = ((left + right) / 2, -5, (bottom + top) / 2), (math.pi / 2, 0, 0)
    sun = bpy.data.objects.new("face sun", bpy.data.lights.new("face sun", "SUN"))
    sun.data.energy, sun.rotation_euler = 2, (math.radians(60), 0, math.radians(-20))
    for o in (cam, sun):
        scene.collection.objects.link(o)
    scene.world = bpy.data.worlds.new("face")
    scene.world.use_nodes = True
    light = scene.world.node_tree.nodes.get("Background") or scene.world.node_tree.nodes.new("ShaderNodeBackground")
    light.inputs["Color"].default_value = (0.4, 0.4, 0.4, 1)
    scene.camera, r = cam, scene.render
    r.engine, r.film_transparent, scene.view_settings.view_transform = "BLENDER_EEVEE", True, "Standard"
    r.resolution_x, r.resolution_y, r.resolution_percentage = *size, 100
    r.image_settings.file_format, r.image_settings.color_mode, r.filepath = "PNG", "RGBA", str(path)
    out = {}
    for kind in objects:
        for other, o in objects.items():
            o.hide_render = other != kind
        bpy.ops.render.render(write_still=True, scene=scene.name)
        px = pixels(bpy.data.images.load(str(path)))[::-1]
        out[kind] = px[..., :3] * px[..., 3:] + 0.67 * (1 - px[..., 3:]) if kind == "look" else (px[..., 0] > 0.5) & (px[..., 3] > 0.5)
    return out


def enlarged(image, box):
    """Part of the image as (left, top, right, bottom) pixels, ZOOM times bigger, white outside."""
    px = pixels(image)[::-1, :, :3]
    left, top, right, bottom = box
    xs, ys = (np.arange((right - left) * ZOOM) + 0.5) / ZOOM - 0.5 + left, (np.arange((bottom - top) * ZOOM) + 0.5) / ZOOM - 0.5 + top
    h, w = px.shape[:2]
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = (xs - x0)[None, :, None], (ys - y0)[:, None, None]
    at = lambda yy, xx: px[np.clip(yy, 0, h - 1)][:, np.clip(xx, 0, w - 1)]
    out = (at(y0, x0) * (1 - fx) + at(y0, x0 + 1) * fx) * (1 - fy) + (at(y0 + 1, x0) * (1 - fx) + at(y0 + 1, x0 + 1) * fx) * fy
    out[(ys < 0) | (ys > h - 1)] = 1
    out[:, (xs < 0) | (xs > w - 1)] = 1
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
    sheet = json.loads((folder / "face_outline.json").read_text(encoding="utf-8"))
    parts = {k: sheet[k] for k in sheet if k.split(".")[0] in COLORS}
    unknown = set(sheet) - set(parts) - {"top", "chin", "pose", "limits"}
    if unknown:
        raise SystemExit(f"Unknown rows in face_outline.json: {unknown}")
    values = json.loads((folder / "face.json").read_text(encoding="utf-8")) if (folder / "face.json").is_file() else {}
    limits, tall = LIMITS | sheet.get("limits", {}), sheet["chin"] - sheet["top"]
    pose = {"turn": 0, "tilt": 0, "nod": 0} | sheet.get("pose", {})
    turn = Matrix.Identity(4)
    for axis, k in (("Z", "turn"), ("Y", "tilt"), ("X", "nod")):
        turn = turn @ Matrix.Rotation(math.radians(pose[k]), 4, axis)
    head = Head(values, turn)
    scale = tall / head.size  # pixels per meter
    lines = head.features()

    # Everything from here on is in the image's pixels. First without the sideways shift, which needs the features
    spread = [q for k, v in parts.items() for q in ([v["at"]] if "iris" in k else np.atleast_2d(v))]
    middle = round(float(np.mean([q[0] for q in spread])))
    half, up, down = round(0.68 * tall), round(0.12 * tall), round(0.14 * tall)
    box = (middle - half, sheet["top"] - up, middle + half, round(sheet["chin"]) + down)
    size = (box[2] - box[0]) * ZOOM, (box[3] - box[1]) * ZOOM
    to_px = lambda q, shift: np.atleast_2d(q) * [scale, -scale] + [shift, sheet["chin"]]
    first = [np.mean(to_px(lines[k][0] if "iris" in k else lines[k], 0)[:, 0]) - np.mean([q[0] for q in ([v["at"]] if "iris" in k else np.atleast_2d(v))])
             for k, v in parts.items() if k.split(".")[0] in ("iris", "nose", "mouth") and k in lines]
    shift = -float(np.mean(first)) if first else middle
    with tempfile.TemporaryDirectory() as scratch:
        seen = shots(head, ((box[0] - shift) / scale, (box[2] - shift) / scale, (sheet["chin"] - box[3]) / scale, (sheet["chin"] - box[1]) / scale), size, Path(scratch) / "face.png")

    def extent(mask):
        """Left, right, top and bottom of a mask in the image's pixels, or None."""
        ys, xs = np.nonzero(mask)
        return None if not len(xs) else (xs.min() / ZOOM + box[0], (xs.max() + 1) / ZOOM + box[0], ys.min() / ZOOM + box[1], (ys.max() + 1) / ZOOM + box[1])

    # The character's right is on the left of the picture: split the eyes by the nose, and the ears by the middle of the eyes
    cut = int((float(to_px(lines["nose"], shift)[0, 0]) - box[0]) * ZOOM)
    side = {"r": np.s_[:, :cut], "l": np.s_[:, cut:]}

    def one(kind, s):
        out = np.zeros_like(seen[kind])
        out[side[s]] = seen[kind][side[s]]
        return out

    bad = []
    print(f"Head turned {pose['turn']}, tilted {pose['tilt']}, nodding {pose['nod']} degrees. 1% of the head height is {tall / 100:.1f} pixels")
    print(f"{'row':22}{'image':>9}{'model':>9}{'off':>9}   (pixels of the image; off: % of the head height, or of the size)")

    def row(label, want, got, size=False):
        off = got / want - 1 if size else (got - want) / tall
        failed = abs(off) > limits["size" if size else "place"]
        if failed:
            bad.append(label)
        print(f"{label:22}{want:9.1f}{got:9.1f}{off:+9.1%}{' size' if size else ''}{'  <-- FAILS' if failed else ''}")

    def place(label, want, got):
        row(f"{label} across", want[0], got[0])
        row(f"{label} height", want[1], got[1])

    for k, v in parts.items():
        kind, _, s = k.partition(".")
        if kind in ("eye", "ear"):
            got = extent(one(kind, s))
            if got is None:
                print(f"{k:22}  not checked: it can't be seen from this angle")
                continue
            q = np.array(v, float)
            want = q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()
        if kind == "eye":
            row(f"{k} width", want[1] - want[0], got[1] - got[0], True)
            row(f"{k} tallness", want[3] - want[2], got[3] - got[2], True)
            place(k, ((want[0] + want[1]) / 2, (want[2] + want[3]) / 2), ((got[0] + got[1]) / 2, (got[2] + got[3]) / 2))
        elif kind == "ear":
            row(f"{k} top", want[2], got[2])
            row(f"{k} bottom", want[3], got[3])
            row(f"{k} outer edge", *((want[1], got[1]) if s == "l" else (want[0], got[0])))
        elif kind == "iris":
            at, r = lines[k]
            row(f"{k} radius", v["r"], r * scale, True)
            place(k, v["at"], to_px(at, shift)[0])
        elif kind == "brow":
            if k not in lines:
                print(f"{k:22}  not checked: no brow_line in face.json")
                continue
            got = to_px(lines[k], shift)
            for label, want, at in zip(("inner", "middle", "outer"), v, (got[0], got[len(got) // 2], got[-1])):
                row(f"{k} {label} height" if label == "middle" else f"{k} {label} across", *((want[1], np.interp(want[0], *got[np.argsort(got[:, 0])].T)) if label == "middle" else (want[0], at[0])))
                if label != "middle":
                    row(f"{k} {label} height", want[1], at[1])
        elif kind in ("nose", "lip"):
            place(k, v, to_px(lines[k], shift)[0])
        elif kind == "mouth":
            q, got = np.array(v, float), to_px(lines[k], shift)
            q = q[np.argsort(q[:, 0])]
            row("mouth width", np.ptp(q[:, 0]), np.ptp(got[:, 0]), True)
            place("mouth corner.r", q[0], got[0])
            place("mouth corner.l", q[-1], got[-1])
            row("mouth middle height", q[:, 1].max(), got[:, 1].max())
        elif kind == "jaw":
            q = np.array(v, float)
            low = q[:, 1].argmax()
            nose_y, mouth_y = (float(np.max(np.atleast_2d(parts[n])[:, 1])) if n in parts else sheet["chin"] - f * tall for n, f in (("nose", 0.22), ("mouth", 0.13)))
            for at, y in (("nose", nose_y), ("mouth", mouth_y), ("chin", (mouth_y + sheet["chin"]) / 2)):
                xs = np.flatnonzero(seen["jaw"][min(max(int((y - box[1]) * ZOOM), 0), len(seen["jaw"]) - 1)])
                for s, half, edge in (("r", q[:low + 1], 0), ("l", q[low:], -1)):
                    half = half[np.argsort(half[:, 1])]
                    if len(xs) and half[0, 1] <= y <= half[-1, 1]:
                        row(f"cheek.{s} by the {at}", float(np.interp(y, half[:, 1], half[:, 0])), (xs[edge] + (edge != 0)) / ZOOM + box[0])

    # The three pictures
    ref = bpy.data.images.load(str((ROOT / image).resolve()))
    plain = enlarged(ref, box)
    over, look = plain.copy(), seen["look"].copy()
    canvas = lambda q: (np.atleast_2d(np.array(q, float)) - [box[0], box[1]]) * ZOOM
    for kind in ("jaw", "ear", "eye"):
        if not any(k.startswith(kind) for k in parts):
            continue
        mask = seen[kind]
        line = grow(mask) & ~mask
        if kind == "jaw":  # only from the tip of the nose down: the rest is the cut of the mesh
            line[:max(int((sheet["chin"] - 0.22 * tall - box[1]) * ZOOM), 0)] = False
        over[grow(line)] = COLORS[kind]
    for k in parts:
        kind = k.split(".")[0]
        if k in lines:
            q = ring(*[to_px(lines[k][0], shift)[0], lines[k][1] * scale]) if kind == "iris" else to_px(lines[k], shift)
            draw(over, canvas(q), COLORS[kind], 3 if len(q) > 1 else 11)
        v = parts[k]
        q = ring(v["at"], v["r"]) if kind == "iris" else np.atleast_2d(v)
        if kind == "eye":
            q = np.concatenate([q, q[:1]])
        for color, w in (((0, 0, 0), 5), ((1, 1, 1), 2.6)) if len(q) > 1 else (((0, 0, 0), 13), ((1, 1, 1), 9)):
            draw(look, canvas(q), color, w)
    out = folder / f"{step}_face_outline.png"
    h, w = plain.shape[:2]
    result = bpy.data.images.new("result", 3 * w, h)
    px = np.ones((h, 3 * w, 4), np.float32)
    px[..., :3] = np.concatenate([plain, over, look], axis=1)[::-1]
    result.pixels.foreach_set(px.ravel())
    result.filepath_raw, result.file_format = str(out), "PNG"
    result.save()
    print(f"Wrote {out}")
    if bad:
        raise SystemExit(f"FAILED against the image: {', '.join(bad)}")
    print("Every checked row matches the image")


if __name__ == "__main__":
    main()
