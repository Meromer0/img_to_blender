"""Build a character's hair, headband and blindfold around the finished head. Saves the copy.

Usage (close the copy in Blender first):
  blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/apply_hair.py -- refs/<name>_ref.jpg

Reads temp/<name>/hair.json. Lengths and heights are fractions of the head height; height 0 is the chin and 1 the top of
the skull. Angles are degrees around the head: 0 is the front, + the character's left, 180 the back.
  color, under_color   the locks, and the layer below them
  streaks              optional [darker, lighter]: fine strands of these colors along every lock
  top, half_width, half_depth   outline of the hair
  hairline             optional: height where the layer below ends over the face (0.56; higher for an open forehead)
  under                optional: height of the lower end of that layer and the angle where the face opens ([0.09, 62])
  locks                [{"path": [[angle, height], ...], "w": half width}], from root to tip.
                       Optional, for long hair: a third value in every point of the path, the radius as a multiple of the
                       hair's outline; "wave": [size, waves, phase in degrees], size as a fraction of the head height;
                       "curl": how far the tip bends, in degrees, + toward the character's left
  fill                 locks from the crown between two angles, for the sides and the back; "tips": lowest and highest tip;
                       "messy": 0 = even locks, 1 = very irregular; "strands": thin loose locks on top
                       Long hair: "rows" (22), "wave", "out": radius at the tips, "gather": how much the angles close
                       toward the back at the tips (0.6 keeps them behind the arms), "curl": like in the locks, to both sides
                       "front": false leaves out the short locks on the front of the crown, if the others start at a parting
  earrings             optional: "at": [x, y, z] of the left one in meters, "r" radius, "color", "side": "left" or "right" for only one,
                       "drop": hangs them that many meters below "at" from a thin wire, as drops
  headband             optional: "height" at the front, "w" half width
  blindfold            optional: "bottom" and "top" at the front, "side_drop" how much lower the bottom is at the sides

Each piece is its own object, fully weighted to the head bone. Running it again replaces them.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_face import linear
from measure_model import ARM, ROOT, X, Y, Z, Model

PIECES = ("Hair", "HairUnder", "Headband", "Blindfold", "Earrings")
WIDEST = 0.5  # height where the hair is widest


class Head:
    def __init__(self, m, faces, p):
        skull = m.co[m.group == "head"]
        self.chin, self.p = m.co[m.chin][Z], p
        self.size = skull[:, Z].max() - self.chin
        high = skull[skull[:, Z] > self.z(0.55)]
        self.mid_y = (high[:, Y].min() + high[:, Y].max()) / 2
        self.m, self.mask = m, m.group == "head"
        self.trees, self.torso = [BVHTree.FromPolygons(m.co.tolist(), faces)], None

    def clear(self, co, gap):
        """Move the points out of the torso, away from its vertical axis, to `gap` meters from it."""
        for i in range(len(co) if self.torso else 0):
            axis = Vector((0, self.mid_y, co[i, Z]))
            out = Vector(co[i]) - axis
            far = out.length
            hit = self.torso.ray_cast(axis + out / far * 0.5, -out / far, 0.5)
            if hit[0] is not None:
                co[i] = axis + out / far * max(far, 0.5 - hit[3] + gap)
        return co

    def z(self, h):
        return self.chin + h * self.size

    def down(self, h):
        """Height -> position along the hair surface: 0 crown, 1 widest, 2 chin level."""
        rise = self.p["top"] - WIDEST
        return math.acos(min(1, (h - WIDEST) / rise)) / (math.pi / 2) if h >= WIDEST else 1 + (WIDEST - h) / WIDEST

    def surface(self, angle, s, lift, tuck=0.32, out_by=1, gap=0.004):
        """Points on the hair surface and their outward normals, kept `lift` meters above it and `gap` meters outside the head."""
        a, t = np.radians(np.asarray(angle, float)), np.asarray(s, float)
        top = np.minimum(t, 1) * math.pi / 2
        low = np.maximum(t - 1, 0)
        r = np.where(t < 1, np.sin(top), 1 - tuck * np.minimum(low, 1.2) ** 2) * out_by
        radii = np.array([self.p["half_width"], self.p["half_depth"]]) * self.size
        z = np.where(t < 1, WIDEST + (self.p["top"] - WIDEST) * np.cos(top), WIDEST - low * WIDEST)
        co = np.stack([np.sin(a) * r * radii[0], self.mid_y - np.cos(a) * r * radii[1], self.z(z)], axis=1)
        origin = np.stack([np.zeros_like(r), np.full_like(r, self.mid_y), np.where(t < 1, self.z(WIDEST), co[:, Z])], axis=1)
        out = co - origin
        far = np.linalg.norm(out, axis=1)
        out /= far[:, None]
        far = far + lift
        for i in range(len(co)):
            start = Vector(origin[i] + out[i] * 0.5)
            for tree in self.trees:
                hit = tree.ray_cast(start, Vector(-out[i]), 0.5)
                if hit[0] is not None:
                    far[i] = max(far[i], 0.5 - hit[3] + gap)
        return origin + out * far[:, None], out


def spline(points, n):
    """Catmull-Rom through the points."""
    p = np.array([2 * np.array(points[0]) - points[1], *points, 2 * np.array(points[-1]) - points[-2]], float)
    out = []
    for t in np.linspace(0, len(points) - 1, n):
        i = min(int(t), len(points) - 2)
        u, (a, b, c, d) = t - i, p[i:i + 4]
        out.append(0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u ** 3))
    return np.array(out)


def grid(rows, cols, start=0, closed=False):
    """Quads of a rows x cols grid of vertices."""
    return [(start + r * cols + c, start + r * cols + (c + 1) % cols, start + (r + 1) * cols + (c + 1) % cols,
             start + (r + 1) * cols + c) for r in range(rows - 1) for c in range(cols if closed else cols - 1)]


def bend(co, normal, degrees, start=0.84):
    """Curl the end of a lock sideways, keeping its length."""
    first = int(len(co) * start)
    steps = np.linalg.norm(np.diff(co[first:], axis=0), axis=1)
    ahead = co[first + 1] - co[first - 1]
    ahead /= np.linalg.norm(ahead)
    aside = np.array([math.copysign(1, degrees), 0, 0])
    aside = aside - (aside @ ahead) * ahead
    aside /= np.linalg.norm(aside)
    turn = math.radians(abs(degrees)) * np.linspace(0, 1, len(steps) + 1) ** 1.3
    c, s = np.cos(turn)[:, None], np.sin(turn)[:, None]
    way = ahead * c + aside * s
    co[first + 1:] = co[first] + np.cumsum((way[1:] + way[:-1]) / 2 * steps[:, None], axis=0)
    a, b = normal[first:] @ ahead, normal[first:] @ aside  # turn the normals with it
    normal[first:] += (a[:, None] * (c - 1) - b[:, None] * s) * ahead + (a[:, None] * s + b[:, None] * (c - 1)) * aside
    return co, normal


def lock(head, path, half, lift, wave=None, curl=0, cols=10):
    """A tapered lock along a path of (angle, height) or (angle, height, radius)."""
    rows = head.p.get("rows", 22)
    line = spline([(q[0], head.down(q[1]), q[2] if len(q) > 2 else 1) for q in path], rows)
    # Long hair has wide locks: leave room for the half that's below their middle line
    co, normal = head.surface(line[:, 0], line[:, 1], lift, out_by=line[:, 2], gap=max(0.004, 0.42 * half * head.size) if head.torso else 0.004)
    gap = 0.55 * half * head.size + 0.010
    co = head.clear(co, gap)
    for _ in range(12 if head.torso else 3):  # iron out the bumps where the head pushed it outward
        co[1:-1] = (co[:-2] + 2 * co[1:-1] + co[2:]) / 4
    along = np.gradient(co, axis=0)
    side = np.cross(along, normal)
    side /= np.linalg.norm(side, axis=1)[:, None]
    if wave:
        size, count, phase = wave
        u = np.linspace(0, 1, rows)
        turn = 2 * math.pi * count * u + math.radians(phase)
        grow = size * head.size * np.clip((u - 0.25) / 0.35, 0, 1)
        co = co + side * (grow * np.sin(turn))[:, None] + normal * (grow * 0.4 * (1 + np.cos(turn)))[:, None]
        co = head.clear(co, gap)
        for _ in range(6 if head.torso else 0):  # smooth, but end outside the body
            co[1:-1] = (co[:-2] + 2 * co[1:-1] + co[2:]) / 4
            co = head.clear(co, gap)
        if curl:
            co, normal = bend(co, normal, curl)
            co = head.clear(co, gap)
        along = np.gradient(co, axis=0)
        side = np.cross(along, normal)
        side /= np.linalg.norm(side, axis=1)[:, None]
    normal = np.cross(side, along)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    t = np.linspace(0, 1, rows)
    width = half * head.size * (0.45 + 0.55 * np.minimum(t / 0.4, 1) ** 0.8) * np.maximum(1 - t ** 5, 0.02) \
        * np.where(t > 0.6, 1 - (0.2 if curl else 0.5) * ((t - 0.6) / 0.4) ** 1.5, 1)
    ring = np.linspace(0, 2 * math.pi, cols, endpoint=False)
    c, s = np.cos(ring), np.sin(ring)
    v = co[:, None] + side[:, None] * (width[:, None] * c)[..., None] \
        + normal[:, None] * (width[:, None] * (0.28 * s - 0.22 * c * c))[..., None]
    faces = grid(rows, cols, closed=True) + [tuple(range(cols)), tuple(range((rows - 1) * cols, rows * cols))]
    return v.reshape(-1, 3), faces


def band(center, wide, normal, half, thick):
    """A closed strip with thickness along a line."""
    corners = ((-1, 0), (-0.85, 1), (0.85, 1), (1, 0))
    v = np.stack([center + wide * (half * a)[:, None] + normal * thick * b for a, b in corners], axis=1)
    rows = len(center)
    return v.reshape(-1, 3), grid(rows, 4, closed=True) + [(0, 1, 2, 3), tuple(range(4 * rows - 4, 4 * rows))]


def headband(head, p):
    tilt = math.acos((p["height"] - WIDEST) / (head.p["top"] - WIDEST))
    a = np.radians(np.linspace(-88, 88, 60))
    d = np.stack([np.sin(a), -np.cos(a) * math.sin(tilt), np.cos(a) * math.cos(tilt)], axis=1)
    angle = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))
    s = np.arccos(np.clip(d[:, 2], -1, 1)) / (math.pi / 2)
    ends = np.clip((88 - abs(np.degrees(a))) / 22, 0, 1)
    co, normal = head.surface(angle, s, 0.009 - 0.013 * (1 - ends) ** 2)  # the ends go under the hair
    along = np.gradient(co, axis=0)
    wide = np.cross(along, normal)
    wide /= np.linalg.norm(wide, axis=1)[:, None]
    return band(co, wide, normal, p["w"] * head.size * (0.6 + 0.4 * ends), 0.004)


def blindfold(head, p, n=120, rows=19):
    """Cloth pulled tight around the head: the convex outline of each height."""
    angle = np.radians(np.linspace(0, 360, n, endpoint=False))
    d = np.stack([np.sin(angle), -np.cos(angle)], axis=1)
    side = (1 - np.cos(angle)) / 2
    side = np.sin(np.minimum(side * 2, 1) * math.pi / 2)
    heights = np.linspace(p["bottom"] - p["side_drop"] - 0.03, p["top"] + 0.03, 60)
    reach = []  # how far the head goes in every direction, per height
    for h in heights:
        cut = head.m.section(np.array([0, 0, head.z(h)]), np.array([0, 0, 1.0]), head.mask)[:, :2] - [0, head.mid_y]
        reach.append((cut @ d.T).max(axis=0))
    reach = np.array(reach)
    reach = np.max([np.roll(np.pad(reach, ((2, 2), (0, 0)), "edge"), k, axis=0)[2:-2] for k in (-2, -1, 0, 1, 2)], axis=0)
    v = []
    for k in np.linspace(0, 1, rows):
        low = p["bottom"] - p["side_drop"] * side
        h = low + (p["top"] - low) * k
        z = head.z(h)
        ring = []
        for i in range(n):
            row, cos = reach[abs(heights - h[i]).argmin()], d @ d[i]
            ring.append((row[cos > 0.2] / cos[cos > 0.2]).min())
        ring = np.array(ring) + 0.0025
        v.append(np.stack([d[:, 0] * ring, head.mid_y + d[:, 1] * ring, z], axis=1))
    v = np.array(v)
    flat = np.stack([d[:, 0], d[:, 1], np.zeros(n)], axis=1)
    outer, inner = v + flat * 0.0015, v
    faces = grid(rows, n, closed=True)
    m = rows * n
    faces += [tuple(m + i for i in reversed(f)) for f in grid(rows, n, closed=True)]
    for r in (0, rows - 1):
        for i in range(n):
            a, b = r * n + i, r * n + (i + 1) % n
            faces.append((a, b, m + b, m + a))
    return np.concatenate([outer.reshape(-1, 3), inner.reshape(-1, 3)]), faces


def under(head, cols=72, rows=20):
    """Layer below the locks, open at the face."""
    angle = np.linspace(-180, 180, cols, endpoint=False)
    low, side = head.p.get("under", (0.09, 62))
    opening = np.clip((side - abs(angle)) / 16, 0, 1)
    hem = head.down(low) + (head.down(head.p.get("hairline", 0.56)) - head.down(low)) * opening
    v = np.concatenate([head.surface(angle, hem * k, -0.006)[0] for k in np.linspace(0.02, 1, rows)])
    return v, grid(rows, cols, closed=True) + [tuple(range(cols))]


def join(parts):
    v, faces, start = [], [], 0
    for co, fs in parts:
        v.append(co)
        faces += [tuple(i + start for i in f) for f in fs]
        start += len(co)
    return np.concatenate(v), faces


def add(name, shape, color, arm, rough=0.5):
    """Create the object, weighted to the head bone."""
    co, faces = shape
    me = bpy.data.meshes.new(name)
    me.from_pydata(co.tolist(), [], faces)
    me.validate()
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = mat.diffuse_color = linear(color)
    bsdf.inputs["Roughness"].default_value = rough
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.data.objects["BaseMesh"].users_collection[0].objects.link(ob)
    ob.parent = arm
    ob.matrix_parent_inverse = arm.matrix_world.inverted()
    ob.vertex_groups.new(name="head").add(range(len(me.vertices)), 1.0, "REPLACE")
    ob.modifiers.new("Armature", "ARMATURE").object = arm
    return ob


def strands(ob, color, streaks, rows, cols=10):
    """Fine strands along the locks: noise stretched from root to tip, different in every lock."""
    me = ob.data
    i = np.arange(len(me.vertices))
    n = i // (rows * cols)
    across = abs(2 * (i % cols) / cols - 1)
    along = (i % (rows * cols)) // cols / (rows - 1)
    me.attributes.new("strand", "FLOAT_VECTOR", "POINT").data.foreach_set(
        "vector", np.stack([across * 7, along * 1.2, n * 3.7], axis=1).astype(np.float32).ravel())
    nodes, links = me.materials[0].node_tree.nodes, me.materials[0].node_tree.links
    for old in [q for q in nodes if q.name.startswith("strand_")]:
        nodes.remove(old)
    where, noise, ramp, bump = (nodes.new(f"ShaderNode{k}") for k in ("Attribute", "TexNoise", "ValToRGB", "Bump"))
    for q in (where, noise, ramp, bump):
        q.name = "strand_" + q.name
    where.attribute_name = "strand"
    noise.inputs["Scale"].default_value = 1.6
    points = ramp.color_ramp.elements
    points[0].position, points[0].color = 0.32, linear(streaks[0])
    points[1].position, points[1].color = 0.70, linear(streaks[1])
    points.new(0.5).color = linear(color)
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 0.35, 0.002
    bsdf = next(q for q in nodes if q.type == "BSDF_PRINCIPLED")
    links.new(where.outputs["Vector"], noise.inputs["Vector"])
    links.new(noise.outputs[0], ramp.inputs[0])
    links.new(noise.outputs[0], bump.inputs["Height"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def main():
    if not bpy.app.background or "--" not in sys.argv:
        raise SystemExit(__doc__)
    name = Path(sys.argv[sys.argv.index("--") + 1]).stem.removesuffix("_ref")
    path = Path(bpy.data.filepath)
    if path.name != f"{name}.blend" or path.parent.name != "models":
        raise SystemExit(f"Open assets/models/{name}.blend, not {path}")
    p = json.loads((ROOT / "temp" / name / "hair.json").read_text(encoding="utf-8"))
    for piece in PIECES:
        if piece in bpy.data.objects:
            bpy.data.meshes.remove(bpy.data.objects[piece].data)  # removes the object too

    m, arm = Model(), bpy.data.objects["armature"]
    me = bpy.data.objects["BaseMesh"].data
    skin = me.materials.find("Skin")
    head_faces = [tuple(f.vertices) for f in me.polygons if f.material_index == skin and (m.group[list(f.vertices)] == "head").all()]
    head = Head(m, head_faces, p)
    shapes = {}
    if "rows" in p:  # long hair rests on the shoulders and the chest too; the arms move, so they don't count
        torso = ~np.isin(np.char.partition(m.group, ".")[:, 0], list(ARM | {"head"}))
        head.torso = BVHTree.FromPolygons(m.co.tolist(), [tuple(f.vertices) for f in me.polygons
                                                               if f.material_index == skin and torso[list(f.vertices)].all()])
    if "blindfold" in p:
        shapes["Blindfold"] = blindfold(head, p["blindfold"]), p["blindfold"]["color"]
        head.trees.append(BVHTree.FromPolygons(shapes["Blindfold"][0][0].tolist(), shapes["Blindfold"][0][1]))
    shapes["HairUnder"] = under(head), p["under_color"]
    parts = [lock(head, l["path"], l["w"], 0.004 + 0.0015 * (i % 3), l.get("wave"), l.get("curl", 0)) for i, l in enumerate(p["locks"])]
    if "fill" in p:
        f, chance = p["fill"], np.random.default_rng(1)
        messy, step = f.get("messy", 0.3), (f["to"] - f["from"]) / f["count"]

        def loose(a, width, lift):
            sway = messy * step * chance.uniform(-1, 1, 3)  # degrees; it adds up toward the tip
            path = [[a, p["top"] - 0.001], [a, 0.88], [a + 0.4 * sway[0], 0.5], [a + sway[0] + 0.6 * sway[1], 0.25],
                    [a + sway[0] + sway[1] + 0.6 * sway[2], chance.uniform(*f["tips"])]]
            if "out" in f:  # long: two more points on the way down, closing toward the back and opening outward
                last, tip = path.pop()
                for k in (0.3, 0.65, 1):
                    path.append([180 + (last - 180) * (1 + (f.get("gather", 1) - 1) * min(1, k * 2)), 0.25 + (tip - 0.25) * k, 1 + (f["out"] - 1) * k])
                path = [q if len(q) > 2 else [*q, 1] for q in path]
            wave = [f["wave"][0] * chance.uniform(0.7, 1.2), f["wave"][1] * chance.uniform(0.85, 1.15), chance.uniform(0, 360)] if "wave" in f else None
            curl = f["curl"] * chance.uniform(0.6, 1.1) * chance.choice([-1, 1]) if "curl" in f else 0
            parts.append(lock(head, path, width, lift, wave, curl))

        for layer, lift in ((0, -0.002), (1, 0.003)):
            for i in range(f["count"] + 1 - layer):
                a = f["from"] + step * (i + layer / 2 + 0.35 * messy * chance.uniform(-1, 1))
                loose(a, f["w"] * (1 + 0.35 * messy * chance.uniform(-1, 1)), lift + 0.002 * messy * chance.uniform(0, 1))
        for i in range(f.get("strands", 0)):
            a = f["from"] + (f["to"] - f["from"]) * (i + chance.uniform(0.1, 0.9)) / f["strands"]
            loose(a, f["w"] * chance.uniform(0.3, 0.5), 0.0055)
        # The front, from the crown to under the headband (or the roots of the locks)
        tilt = math.acos((p.get("headband", {}).get("height", 0.92) - WIDEST) / (p["top"] - WIDEST))
        for a in np.arange(f["to"] - 360, f["from"] + 1, step) if f.get("front", True) else ():
            turn = math.atan(math.tan(math.radians(a)) * math.sin(tilt))
            end = WIDEST + (p["top"] - WIDEST) * math.cos(turn) * math.cos(tilt) - 0.05
            parts.append(lock(head, [[a, p["top"] - 0.001], [a, (p["top"] + end) / 2], [a, end]], f["w"], 0.0))
    shapes["Hair"] = join(parts), p["color"]
    if "headband" in p:
        shapes["Headband"] = headband(head, p["headband"]), p["headband"]["color"]
    if "earrings" in p:
        e, a, b = p["earrings"], np.linspace(0, 2 * math.pi, 16, endpoint=False), np.linspace(0.05, math.pi - 0.05, 9)
        ball = np.array([[math.sin(j) * math.cos(i), math.sin(j) * math.sin(i), math.cos(j)] for j in b for i in a]) * e["r"]
        beads = [ball]
        if "drop" in e:  # a longer bead, pointed at the top, and its wire
            beads = [ball * np.where(ball[:, 2:] > 0, [0.75, 0.75, 2], 1) - [0, 0, e["drop"]], ball / e["r"] * [0.0006, 0.0006, e["drop"] / 2] - [0, 0, e["drop"] / 2]]
        sides = {"left": (1,), "right": (-1,)}.get(e.get("side"), (1, -1))
        shapes["Earrings"] = join([(bead + np.array(e["at"]) * [s, 1, 1], grid(9, 16, closed=True)) for s in sides for bead in beads]), e["color"]
    for piece, (shape, color) in shapes.items():
        ob = add(piece, shape, color, arm)
        if piece == "Hair" and "streaks" in p:
            strands(ob, color, p["streaks"], p.get("rows", 22))
        print(f"{piece}: {len(shape[0])} vertices, height {(shape[0][:, Z].min() - head.chin) / head.size:.2f} to "
              f"{(shape[0][:, Z].max() - head.chin) / head.size:.2f}, width {np.ptp(shape[0][:, X]) / head.size:.2f}, "
              f"depth {np.ptp(shape[0][:, Y]) / head.size:.2f}")
    # Clipping: only what shows matters, so the locks are tested against the skin, and the skin against the blindfold
    body = BVHTree.FromPolygons(m.co.tolist(), [tuple(f.vertices) for f in me.polygons if f.material_index == skin])
    tree = {k: BVHTree.FromPolygons(s[0].tolist(), s[1]) for k, (s, _) in shapes.items()}
    for piece in shapes:
        print(f"{piece} through the skin: {len(body.overlap(tree[piece]))} pairs of faces"
              + (f", {len(head.torso.overlap(tree[piece]))} of them on the torso (the arms are still in the T-pose)" if head.torso else ""))
    if "Blindfold" in tree:
        print(f"Hair through the blindfold: {len(tree['Hair'].overlap(tree['Blindfold']))} pairs of faces")
    bpy.ops.wm.save_mainfile()
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
