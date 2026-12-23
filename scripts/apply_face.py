"""Shape and color a character's face, after its proportions are final. Saves the copy.

Usage (close the copy in Blender first):
  blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/apply_face.py -- refs/<name>_ref.jpg

Reads temp/<name>/face.json. Every row is optional:
  nose_to_chin, mouth_w, lips_h, nose_size, chin_w: change relative to the base face (-0.2 = 20% smaller). The chin height stays;
                                            the nose, mouth and eyes move with nose_to_chin.
  nose_w, nose_out: the two halves of nose_size, which they override: width, and how far the tip stands out
  nose_bridge: change of how far the bridge stands out, from above the tip to the eyes
  nose_tip: moves the tip up, in meters (0.002 = slightly turned up)
  nostrils: 0 to 1: fills the nostrils. The nose keeps its wings
  nose_marks: "#RRGGBB": paints a small mark where each nostril is
  eye_w, eye_h: change of the eye's width and height, iris included. eye_h goes up to about 0.5
  eye_out: moves each eye away from the nose, in meters (up to about 0.008)
  smile: how much the corners of the mouth rise, as a fraction of half its width (0.2 = slight smile)
  lips, iris, mole_color, brows, lashes: "#RRGGBB"
  jaw_w: change of the width of the lower face, from the nose down. It narrows the mouth too: make up for it with mouth_w
  cheeks: fills the hollow beside the mouth, in meters (0.004 = a little fuller)
  lash_flicks: [[[x, z, width], ...], ...]: thin strokes in the color of the lashes, on both eyes: flicks at the corners, the crease of
             the lid. From the middle of the eye, in halves of its width; +x is away from the nose
  brow_line: [[x, z], [x, z], [x, z]]: inner end, middle and outer end of the brow, from the middle of the face and from the chin, as
             fractions of the head height. Both sides get the same one
  brows_h: change of the brows' thickness (-0.3 = 30% thinner)
  iris_dark: color of the top of the iris and of the ring around it; adds highlights too
  iris_size: radius of the iris in meters (the base one is 0.0095). Paints the whole eye on the front of the eyeball, at the
             same place on both sides (the base's right iris is 4 mm too close to the nose); needs iris_dark
  iris_light: color of the light at the bottom of the iris (light blue by default); needs iris_size
  gaze: [x, z] in meters: moves both irises, to look at the viewer when the head is turned. +x is the character's left
  soft: 0 to 1: smooths the skin below the eyes, the bridge of the nose and the cheeks. The eyelids and the lips stay
  navel: {"z": height in the T-pose, "color", "lines": optional color of the soft lines of the abdomen}
  mole: [x, z] from the middle of the mouth, as fractions of the head height. +x is the character's left.

The shape goes into a shape key called "face", so it can be run again or switched off. It's a smooth warp of the space
around the face: eyes, teeth and skin move together. Lips, mole, brows and lashes are painted by the Skin material, from the position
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
CHEEK = (0.047, 0.018, 0.022)   # middle of the hollow beside the mouth (x), and how far the filling reaches (across, up)
EYE = (0.0355, 1.6893)          # middle of the left eye's opening (x, z)
EYE_BACK = 0.7                  # how far back the face curves for each meter outwards, at the eye
LASHES = (0.0190, 0.0118)       # half width and half height of the dark rim around the opening
IRIS = (0.0347, 1.6901)         # middle of the left iris
LOOK = (0.0337, 1.6903)         # middle of a painted iris that looks straight ahead, a bit under the upper lid
BROW = (0.0165, 0.054, 1.7005)  # x of the inner and outer ends, z of the inner one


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
        # How the cheeks curve back beside the mouth: y = curve * x^2 + c, on the outer skin
        x, y = abs(head[:, X]), head[:, Y]
        beside = abs(head[:, Z] - self.mouth_z) < 0.006
        steps = np.linspace(MOUTH_HALF, 0.055, 9)
        outer = [y[beside & (x >= a) & (x < b)].min() for a, b in zip(steps, steps[1:])]
        self.curve = np.polyfit(((steps[1:] + steps[:-1]) / 2) ** 2, outer, 1)[0]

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
        eye_z = EYE[1] + self.drop(np.array([EYE[1]]))[0]
        dx, dz = abs(v[:, X]) - EYE[0], v[:, Z] - eye_z
        near = fade(np.hypot(np.maximum(abs(dx) - 0.012, 0), dz), 0.010, 0.030) * fade(abs(v[:, X]), 0.018, 0.004) * front(0.06, 0.09)
        v[:, X] += np.sign(v[:, X]) * (dx * p.get("eye_w", 0) + p.get("eye_out", 0)) * near
        v[:, Y] += EYE_BACK * p.get("eye_out", 0) * near
        v[:, Z] += dz * p.get("eye_h", 0) * near
        ax, dz = abs(v[:, X]), abs(v[:, Z] - mouth_z)
        v[:, Z] += (v[:, Z] - mouth_z) * p.get("lips_h", 0) * fade(dz, LIPS_UP, 0.020) * fade(ax, MOUTH_HALF, MOUTH_HALF + 0.014) * front(0.045, 0.075)
        size = 1 + p.get("mouth_w", 0) * fade(ax, MOUTH_HALF, 0.065) * fade(dz, 0.006, 0.022) * front(0.045, 0.075)
        v[:, Y] += self.curve * ax ** 2 * (size ** 2 - 1)  # slide along the cheek, or it leaves a hollow
        v[:, X] *= size
        ax, dz = abs(v[:, X]), abs(v[:, Z] - mouth_z)
        half = MOUTH_HALF * (1 + p.get("mouth_w", 0))
        v[:, Z] += p.get("smile", 0) * half * np.minimum(ax / half, 1.2) ** 2 * fade(ax, 1.2 * half, 0.055) * fade(dz, 0.008, 0.028) * front(0.045, 0.075)
        full = p.get("cheeks", 0) * np.exp(-((abs(v[:, X]) - CHEEK[0]) / CHEEK[1]) ** 2 - ((v[:, Z] - (mouth_z + nose_z) / 2) / CHEEK[2]) ** 2) * front(0.07, 0.11)
        v[:, X] += np.sign(v[:, X]) * full * 0.7
        v[:, Y] -= full * 0.7
        v[:, X] *= 1 + p.get("chin_w", 0) * fade(v[:, Z], self.chin[Z] + 0.008, self.chin[Z] + 0.030) * front(0.045, 0.08) \
            * fade(ax, 0.02, 0.07) * fade(v[:, Z], self.chin[Z] - 0.004, self.chin[Z] - 0.015)
        v[:, X] *= 1 + p.get("jaw_w", 0) * fade(v[:, Z], mouth_z, nose_z + 0.015) * front(0.085, 0.13) \
            * fade(v[:, Z], self.chin[Z] - 0.004, self.chin[Z] - 0.015)
        near = fade(abs(v[:, X]), 0.010, 0.026) * fade(abs(v[:, Z] - nose_z), 0.007, 0.022) * front(0.03, 0.05)
        root = self.nose[Y] + 0.018  # where the nose meets the face
        out = np.minimum(v[:, Y], root) - root
        bridge = fade(abs(v[:, X]), 0.012, 0.022) * fade(v[:, Z], nose_z + 0.016, nose_z + 0.004) * fade(v[:, Z], nose_z + 0.034, nose_z + 0.052)
        v[:, Z] += p.get("nose_tip", 0) * np.clip(-out / 0.018, 0, 1) * near
        v[:, X] *= 1 + p.get("nose_w", p.get("nose_size", 0)) * near
        v[:, Y] += out * p.get("nose_out", p.get("nose_size", 0)) * near
        v[:, Y] += (np.minimum(v[:, Y], root + 0.002) - root - 0.002) * p.get("nose_bridge", 0) * bridge
        return v


def nostrils(base, nose):
    return fade(np.linalg.norm(base - (nose + [0, 0.008, -0.003]), axis=1), 0.007, 0.014)


def cavities(base, nose):
    """The nostrils and what's between them, without the wings and the tip."""
    return fade(np.linalg.norm((base - (nose * [0, 1, 1] + [0, 0.0095, -0.0035])) / [0.0085, 0.0075, 0.0060], axis=1), 0.8, 1.1)


def tired(base, face):
    """Where the lines that make a face look older are: below the eyes, along the nose and on the cheeks.
    Not below the mouth: the teeth are right behind the skin there."""
    x, z = abs(base[:, X]), base[:, Z]
    lids = fade(np.hypot((x - EYE[0]) / LASHES[0], (z - EYE[1]) / LASHES[1]), 1.2, 0.95)
    lips = fade(np.hypot(x / MOUTH_HALF, (z - face.mouth_z) / 0.012), 1.7, 1.1)
    tip = 1 - fade(np.linalg.norm(base - (face.nose + [0, 0.008, 0]), axis=1), 0.012, 0.022)
    return lids * lips * tip * fade(z, EYE[1] - 0.002, EYE[1] + 0.012) * fade(z, face.mouth_z + 0.008, face.mouth_z - 0.008) \
        * fade(base[:, Y], face.nose[Y] + 0.06, face.nose[Y] + 0.09)


def soften(v, w, edges, rounds=12):
    """Smooth the skin where `w` isn't 0."""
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
    opening = 0 if "iris_size" in p else IRIS_OPENING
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
                f.material_index = cornea_i if r < opening and v[:, Y].max() < c[Y] else white_i


def painter(mat):
    """Tools to paint a material from the position of each point in the base model. Removes what they painted before."""
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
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

    def read(attribute):
        split = node("ShaderNodeSeparateXYZ")
        links.new(node("ShaderNodeAttribute", attribute_name=attribute).outputs["Vector"], split.inputs[0])
        return split.outputs

    def layer(mask, value):
        """Mix a color over what's already painted."""
        n = node("ShaderNodeMix", data_type="RGBA")
        links.new(mask, n.inputs["Factor"])
        a, b = [i for i in n.inputs if i.type == "RGBA"]
        a.default_value = bsdf.inputs["Base Color"].default_value
        for link in list(bsdf.inputs["Base Color"].links):
            links.new(link.from_socket, a)
        b.default_value = linear(value)
        links.new(next(o for o in n.outputs if o.type == "RGBA"), bsdf.inputs["Base Color"])

    return calc, layer, read


def detail_eyes(ob, p):
    """Gradient, dark ring and highlights. The highlights are on the same side of both eyes."""
    for name in ("Iris", "Pupil"):
        calc, layer, read = painter(ob.data.materials[name])
        x, _, z = read("base_shape")
        if "iris_dark" not in p:
            continue
        clamp = lambda v: calc("MINIMUM", calc("MAXIMUM", v, 0), 1)
        dx = calc("MULTIPLY", calc("SUBTRACT", calc("ABSOLUTE", x), IRIS[0]), calc("SIGN", x))
        dz = calc("SUBTRACT", z, IRIS[1])
        spot = lambda a, b, r: clamp(calc("DIVIDE", calc("SUBTRACT", r, calc("SQRT", calc(
            "ADD", calc("POWER", calc("SUBTRACT", dx, a), 2), calc("POWER", calc("SUBTRACT", dz, b), 2)))), 0.0004))
        if name == "Iris":
            layer(clamp(calc("ADD", calc("DIVIDE", dz, 0.009), 0.35)), p["iris_dark"])
            layer(calc("SUBTRACT", 1, spot(0, 0, 0.0078)), p["iris_dark"])
        layer(spot(-0.0030, 0.0032, 0.0019), "#FFFFFF")
        layer(calc("MULTIPLY", spot(0.0030, -0.0036, 0.0011), 0.8), "#FFFFFF")


def flat_eyes(ob, p):
    """Shadow of the lid, iris, pupil and highlights, on the front of the eyeball. They stay round however wide the eye is."""
    calc, layer, read = painter(ob.data.materials["Sclera_Cornea"])
    x, _, z = read("base_shape")
    if "iris_size" not in p:
        return
    size, (right, up) = p["iris_size"], p.get("gaze", (0, 0))
    clamp = lambda v: calc("MINIMUM", calc("MAXIMUM", v, 0), 1)
    # Meters from the middle of the iris, once the eye is widened
    dx = calc("SUBTRACT", calc("MULTIPLY", calc("SUBTRACT", x, calc("MULTIPLY", calc("SIGN", x), LOOK[0])), 1 + p.get("eye_w", 0)), right)
    dz = calc("SUBTRACT", calc("MULTIPLY", calc("SUBTRACT", z, LOOK[1]), 1 + p.get("eye_h", 0)), up)

    def spot(a, b, wide, high=None, blur=0.0004):
        far = calc("SQRT", calc("ADD", calc("POWER", calc("SUBTRACT", dx, a * size), 2),
                                calc("POWER", calc("MULTIPLY", calc("SUBTRACT", dz, b * size), wide / (high or wide)), 2)))
        return clamp(calc("DIVIDE", calc("SUBTRACT", wide * size, far), blur))

    iris = spot(0, 0, 1)
    inside = lambda mask: calc("MULTIPLY", mask, iris)
    layer(iris, p["iris"])
    layer(calc("MULTIPLY", inside(spot(0, -0.62, 0.62, 0.36, 0.004)), 0.55), p.get("iris_light", "#D8F6FF"))  # light from below
    layer(inside(clamp(calc("ADD", calc("DIVIDE", dz, 1.1 * size), 0.3))), p["iris_dark"])
    layer(calc("SUBTRACT", iris, spot(0, 0, 0.88, blur=0.0010)), p["iris_dark"])
    layer(spot(0, 0.05, 0.40, 0.46, 0.0010), "#081230")
    top = EYE[1] + 0.0085  # the upper lid throws a shadow on the eye
    layer(calc("MULTIPLY", clamp(calc("DIVIDE", calc("SUBTRACT", z, top - 0.0060), 0.0050)), 0.55), "#3A3550")
    layer(spot(-0.36, 0.36, 0.25, 0.21), "#FFFFFF")
    layer(calc("MULTIPLY", spot(0.38, -0.40, 0.13), 0.85), "#FFFFFF")


def paint_skin(ob, face, scale, p):
    """Mix the lips, the mole and the rest into the Skin color."""
    calc, layer, read = painter(ob.data.materials["Skin"])
    x, y, z = read("base_shape")
    front = calc("LESS_THAN", y, face.nose[Y] + 0.045)
    mix = lambda mask, value: layer(calc("MULTIPLY", mask, front), value)

    if "lips" in p:
        half, middle = (LIPS_UP + LIPS_DOWN) / 2, face.mouth_z + (LIPS_UP - LIPS_DOWN) / 2
        curve = calc("SUBTRACT", 1, calc("POWER", calc("ABSOLUTE", calc("DIVIDE", x, MOUTH_HALF)), 2))
        inside = calc("SUBTRACT", calc("MULTIPLY", curve, half), calc("ABSOLUTE", calc("SUBTRACT", z, middle)))
        n = calc("DIVIDE", inside, 0.0015)
        mix(calc("MINIMUM", calc("MAXIMUM", n, 0), 1), p["lips"])
    size = face.top - face.chin[Z]

    def before_warp(goal):
        """The point of the base face that ends up at `goal`."""
        at = goal.copy()
        for _ in range(30):
            at += (goal - face.warp(at[None])[0]) * [1, 0, 1]
        return at

    if "mole" in p:
        mouth = np.array([[0, face.nose[Y] + 0.01, face.mouth_z]])
        at = before_warp(face.warp(mouth)[0] + [p["mole"][0] * size * scale[Z] / scale[X], 0, p["mole"][1] * size])
        far = calc("SQRT", calc("ADD", calc("POWER", calc("SUBTRACT", x, at[X]), 2), calc("POWER", calc("SUBTRACT", z, at[Z]), 2)))
        mix(calc("LESS_THAN", far, MOLE_RADIUS), p.get("mole_color", "#7A5F54"))
    side = calc("ABSOLUTE", x)
    soft = lambda inside: calc("MINIMUM", calc("MAXIMUM", calc("DIVIDE", inside, 0.0006), 0), 1)
    if "nose_marks" in p:
        # From the final shape: filling the nostrils mixes up the base positions there
        a, _, b = read("face_shape")
        far = calc("SQRT", calc("ADD", calc("POWER", calc("DIVIDE", calc("SUBTRACT", calc("ABSOLUTE", a), 0.0040), 0.0021), 2),
                                calc("POWER", calc("DIVIDE", calc("SUBTRACT", b, face.warp(face.nose[None])[0, Z] - 0.0042), 0.0010), 2)))
        mix(calc("MINIMUM", calc("MAXIMUM", calc("MULTIPLY", calc("SUBTRACT", 1, far), 2), 0), 1), p["nose_marks"])
    if "lashes" in p:
        far = calc("SQRT", calc("ADD", calc("POWER", calc("DIVIDE", calc("SUBTRACT", side, EYE[0] + 0.0008), LASHES[0]), 2),
                                calc("POWER", calc("DIVIDE", calc("SUBTRACT", z, EYE[1] - 0.0004), LASHES[1]), 2)))
        rim = calc("MULTIPLY", calc("SUBTRACT", 1, far), LASHES[1])
        # Only the upper lid, ending in a point at both corners
        above = calc("SUBTRACT", z, calc("ADD", EYE[1] - 0.002, calc("MULTIPLY", calc("ABSOLUTE", calc("SUBTRACT", side, EYE[0])), 0.25)))
        mix(soft(calc("MINIMUM", rim, above)), p["lashes"])
    for flick in p.get("lash_flicks", ()):
        eye, half = face.warp(np.array([[EYE[0], face.nose[Y] + 0.02, EYE[1]]]))[0], LASHES[0] * (1 + p.get("eye_w", 0))
        line = [(*before_warp(eye + [a * half, 0, b * half])[[X, Z]], wide * half / 2) for a, b, wide in flick]
        for (x0, z0, w0), (x1, z1, w1) in zip(line, line[1:]):
            dx, dz = x1 - x0, z1 - z0
            px, pz = calc("SUBTRACT", side, x0), calc("SUBTRACT", z, z0)
            t = calc("ADD", calc("MULTIPLY", px, dx / (dx * dx + dz * dz)), calc("MULTIPLY", pz, dz / (dx * dx + dz * dz)))
            t = calc("MINIMUM", calc("MAXIMUM", t, 0), 1)
            far = calc("SQRT", calc("ADD", calc("POWER", calc("SUBTRACT", px, calc("MULTIPLY", t, dx)), 2),
                                    calc("POWER", calc("SUBTRACT", pz, calc("MULTIPLY", t, dz)), 2)))
            wide = calc("ADD", w0, calc("MULTIPLY", t, w1 - w0))
            mix(calc("MINIMUM", calc("MAXIMUM", calc("DIVIDE", calc("SUBTRACT", wide, far), 0.0003), 0), 1), p["lashes"])
    if "brows" in p:
        inner, outer, curve = BROW[0], BROW[1], (-0.0085, 0.015, BROW[2])
        if "brow_line" in p:
            line = np.array([before_warp(np.array([a * size * scale[Z] / scale[X], face.nose[Y] + 0.01, face.chin[Z] + b * size]))
                             for a, b in p["brow_line"]])
            inner, outer = line[0, X], line[2, X]
            curve = np.polyfit((line[:, X] - inner) / (outer - inner), line[:, Z], 2)
        t = calc("DIVIDE", calc("SUBTRACT", side, inner), outer - inner)
        middle = calc("ADD", curve[2], calc("MULTIPLY", t, calc("ADD", curve[1], calc("MULTIPLY", t, curve[0]))))
        half = calc("MULTIPLY", 0.0017 * (1 + p.get("brows_h", 0)), calc("SUBTRACT", 1, calc("POWER", calc("ABSOLUTE", t), 2.5)))
        inside = calc("SUBTRACT", half, calc("ABSOLUTE", calc("SUBTRACT", z, middle)))
        mix(calc("MULTIPLY", soft(inside), calc("GREATER_THAN", t, 0)), p["brows"])
    if "navel" in p:
        q = p["navel"]
        up, belly = calc("SUBTRACT", z, q["z"]), calc("LESS_THAN", y, 0)
        blur = lambda d, w: calc("EXPONENT", calc("MULTIPLY", calc("POWER", calc("DIVIDE", d, w), 2), -1))
        between = lambda low, high: calc("MULTIPLY", blur(calc("MINIMUM", calc("SUBTRACT", up, low), 0), 0.015), blur(calc("MAXIMUM", calc("SUBTRACT", up, high), 0), 0.015))
        if "lines" in q:
            bow = calc("SUBTRACT", side, calc("ADD", 0.044, calc("MULTIPLY", up, 0.12)))
            for line, low, high, strength in ((side, 0.015, 0.075, 0.45), (bow, -0.03, 0.07, 0.35)):
                layer(calc("MULTIPLY", calc("MULTIPLY", calc("MULTIPLY", blur(line, 0.011), between(low, high)), belly), strength), q["lines"])
        hole = calc("MULTIPLY", blur(side, 0.0028), blur(up, 0.0075))
        layer(calc("MULTIPLY", calc("MULTIPLY", hole, belly), 0.9), q["color"])


def main():
    if not bpy.app.background or "--" not in sys.argv:
        raise SystemExit(__doc__)
    name = Path(sys.argv[sys.argv.index("--") + 1]).stem.removesuffix("_ref")
    path = Path(bpy.data.filepath)
    if path.name != f"{name}.blend" or path.parent.name != "models":
        raise SystemExit(f"Open assets/models/{name}.blend, not {path}")
    p = json.loads((ROOT / "temp" / name / "face.json").read_text(encoding="utf-8"))
    unknown = set(p) - {"nose_to_chin", "mouth_w", "lips_h", "nose_size", "chin_w", "lips", "mole", "mole_color", "iris", "eye_w", "eye_h", "smile", "brows", "lashes", "iris_dark", "navel", "iris_size", "iris_light", "gaze", "soft", "brow_line", "lash_flicks", "cheeks", "jaw_w", "brows_h", "eye_out", "nose_w", "nose_out", "nose_bridge", "nose_tip", "nostrils", "nose_marks"}
    if unknown:
        raise SystemExit(f"Unknown rows in face.json: {unknown}")
    ob = bpy.data.objects["BaseMesh"]
    me = ob.data
    if "base_shape" not in me.attributes:
        raise SystemExit("Run apply_measures.py first")
    if me.shape_keys:
        keys = {k.name for k in me.shape_keys.key_blocks}
        if "pressed" in keys:
            print("Run apply_clothes.py again: the breasts aren't pressed together anymore")
        if not {"Basis", "face"} <= keys <= {"Basis", "face", "pressed"}:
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
        new = soften(new, nostrils(base, face.nose) * skin * 0.5, m.edges)
    if p.get("nostrils"):
        new += (soften(new, cavities(base, face.nose) * skin, m.edges, 300) - new) * p["nostrils"]
    if p.get("soft"):
        new = soften(new, tired(base, face) * skin * p["soft"] * 0.5, m.edges, 40)

    if "nose_marks" in p:
        shape = me.attributes.get("face_shape") or me.attributes.new("face_shape", "FLOAT_VECTOR", "POINT")
        shape.data.foreach_set("vector", new.astype(np.float32).ravel())

    current = np.array([v.co for v in me.vertices])
    ob.shape_key_add(name="Basis")
    key = ob.shape_key_add(name="face")
    key.data.foreach_set("co", (current + (new - base) * scale).astype(np.float32).ravel())
    key.value = 1
    paint_eyes(ob, base, p)
    if "Pupil" in me.materials:
        detail_eyes(ob, p)
    flat_eyes(ob, p)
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
