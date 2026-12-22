"""Build a character's clothes around the finished body, one group at a time. Saves the copy.

Usage (close the copy in Blender first):
  blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/apply_clothes.py -- refs/<name>_ref.jpg [group]

Reads temp/<name>/clothes.json: {group: {piece: {...}}}. Without a group it builds all of them, in order.
Meters, in the T-pose. |x| is used for x, so pieces are symmetric. Every piece has "type", "color" and optionally "rough".
  shell   tight cloth: a copy of the body's surface, with its weights
            z, x       [low, high] limits; "rise": the lower limit goes up by this much per meter of |x|
            offset     distance to the skin; "smooth": rounds of tightening, so it bridges hollows
  skirt   rows: [[z, half width, half depth], ...] from the waist down; hem: height at the front, side and back;
            folds: count and depth; slit: angle of its front edge, height where it opens, degrees open at the hem,
            degrees of overlap above it; "curve": lower = wide open from the top (0.8)
            blow: optional [[angle, width in degrees, up, out], ...]: where the wind lifts the hem and pushes it out
            gathers: optional folds fanning out from a point next to the slit: its height "z", count, depth and reach
  sleeve  rows: [[x, radius], ...] (null = follow the arm); pleats: count and depth
  feathers  x and radius of the ring they grow from, count, length [low, high], and angle away from the arm
  shoe    z: height of the top; offset; toe: how far the point goes past the toes; heel: degrees the foot is tilted.
            It also stores the tilted feet as the armature's "standing" pose, which every other pose starts from
"paint" draws on the piece's texture, in order: {"fill" or "line": color, "points": [...], "w": line width, "mirror": true,
"smooth": true, "back": true to draw it on the back of a shell too, "repeat": [first, step, count]}. Points are [x, z] on a shell seen from the front ("view": "top" makes them
[x, y]), and [degrees, meters above the hem] on a skirt.
"""
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_face import linear
from apply_hair import grid, join, spline
from clip_test import posed, set_pose
from measure_model import ROOT, X, Y, Z, Model

PIXELS = 2048  # longer side of a painted texture


class Body:
    def __init__(self):
        self.ob, self.arm = bpy.data.objects["BaseMesh"], bpy.data.objects["armature"]
        me = self.ob.data
        self.m, self.skin = Model(), me.materials.find("Skin")
        self.co, self.names = self.m.co, [g.name for g in self.ob.vertex_groups]
        self.faces = [tuple(p.vertices) for p in me.polygons if p.material_index == self.skin]
        self.weights = np.zeros((len(self.co), len(self.names)))
        for v in me.vertices:
            for g in v.groups:
                self.weights[v.index, g.group] = g.weight

    def follow(self, co, bones, edges=(), rounds=0):
        """Weights of the nearest skin of these bones, evened out along the piece."""
        part = np.char.startswith(self.m.group, bones[0])
        for b in bones[1:]:
            part |= np.char.startswith(self.m.group, b)
        tri = [t for f in self.faces if part[list(f)].all() for t in ((f[0], f[i], f[i + 1]) for i in range(1, len(f) - 1))]
        tree = BVHTree.FromPolygons(self.co.tolist(), tri)
        w = np.empty((len(co), len(self.names)))
        for i, p in enumerate(co):
            hit, _, face, _ = tree.find_nearest(Vector(p))
            near = 1 / (np.linalg.norm(self.co[list(tri[face])] - np.array(hit), axis=1) + 1e-6)
            w[i] = near @ self.weights[list(tri[face])] / near.sum()
        for _ in range(rounds):
            w = average(w, edges)
        return w / w.sum(axis=1)[:, None]

    def reach(self, point, axis, d, mask):
        """How far the body goes from `point` in each direction `d`, in the cut across `axis`."""
        cut = self.m.section(np.array(point, float), np.array(axis, float), mask) - point
        cos = d @ d.T
        far = (cut @ d.T).max(axis=0)  # the outline of a cloth pulled tight
        return np.array([(far[c > 0.2] / c[c > 0.2]).min() for c in cos])


def average(v, edges):
    """Every vertex halfway to the mean of its neighbors."""
    total, count = np.zeros_like(v), np.zeros(len(v))
    for a, b in ((0, 1), (1, 0)):
        np.add.at(total, edges[:, a], v[edges[:, b]])
        np.add.at(count, edges[:, a], 1)
    return (v + total / np.maximum(count, 1)[:, None]) / 2


def edges_of(faces):
    return np.array(sorted({tuple(sorted((f[i], f[i - 1]))) for f in faces for i in range(len(f))}))


def paint(name, color, shapes, box):
    """Texture covering `box` (left, bottom, right, top) in the units of the points."""
    span = np.array([box[2] - box[0], box[3] - box[1]])
    # A skirt's box is degrees x meters: 1 degree is about 6 mm there
    real = span * ([0.006, 1] if span[0] > 10 else [1, 1])
    w, h = np.maximum(PIXELS * real / real.max(), 16).astype(int)
    px = real[0] / w
    img = np.tile(np.array(linear(color)), (h, w, 1))
    gx, gy = np.meshgrid((np.arange(w) + 0.5) * px, (np.arange(h) + 0.5) * px)

    def draw(s, pts):
        p = (np.array(pts, float) - box[:2]) * real / span
        if s.get("smooth"):
            p = spline(p, 12 * len(p))
        closed = "fill" in s or s.get("closed")
        ends = list(zip(p, np.roll(p, -1, axis=0)))[:None if closed else -1]
        near, inside = np.full((h, w), 1e9), np.zeros((h, w), bool)
        for a, b in ends:
            d = b - a
            t = np.clip(((gx - a[0]) * d[0] + (gy - a[1]) * d[1]) / max(d @ d, 1e-12), 0, 1)
            near = np.minimum(near, np.hypot(gx - a[0] - t * d[0], gy - a[1] - t * d[1]))
            if "fill" in s and a[1] != b[1]:
                inside ^= ((a[1] > gy) != (b[1] > gy)) & (gx < a[0] + (gy - a[1]) * d[0] / d[1])
        far = np.where(inside, -near, near) if "fill" in s else near - s["w"] / 2
        cover = np.clip(0.5 - far / px, 0, 1)[..., None]
        img[:] = img * (1 - cover) + np.array(linear(s.get("fill") or s["line"])) * cover

    for s in shapes:
        first, step, count = s.get("repeat", (0, 0, 1))
        for i in range(count):
            pts = [[x + first + step * i, y] for x, y in s["points"]]
            draw(s, pts)
            if s.get("mirror"):
                draw(s, [[-x, y] for x, y in pts])
    old = bpy.data.images.get(name)
    if old:
        bpy.data.images.remove(old)
    out = bpy.data.images.new(name, int(w), int(h))
    c = np.clip(img[..., :3], 0, 1)
    img[..., :3] = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    out.pixels.foreach_set(img.astype(np.float32).ravel())
    out.pack()
    return out


def add(body, name, co, faces, weights, p, flat=None, box=None):
    """Create the piece. `flat`: position of every vertex, or of every face corner, on the painted texture, in the units of `box`."""
    if name in bpy.data.objects:
        bpy.data.meshes.remove(bpy.data.objects[name].data)
    me = bpy.data.meshes.new(name)
    me.from_pydata(co.tolist(), [], faces)
    if flat is not None:
        uv = (flat - box[:2]) / [box[2] - box[0], box[3] - box[1]]
        loops = np.empty(len(me.loops), int)
        me.loops.foreach_get("vertex_index", loops)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", (uv if len(uv) == len(loops) else uv[loops]).astype(np.float32).ravel())
    me.polygons.foreach_set("use_smooth", [True] * len(faces))
    mat = bpy.data.materials.get(name)
    if mat:
        bpy.data.materials.remove(mat)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = mat.diffuse_color = linear(p["color"])
    bsdf.inputs["Roughness"].default_value = p.get("rough", 0.4)
    if flat is not None:
        tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = paint(name, p["color"], p["paint"], box)
        mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    body.ob.users_collection[0].objects.link(ob)
    ob.parent = body.arm
    ob.matrix_parent_inverse = body.arm.matrix_world.inverted()
    for g, bone in enumerate(body.names):
        used = np.flatnonzero(weights[:, g] > 0.001)
        if len(used):
            group = ob.vertex_groups.new(name=bone)
            for i in used:
                group.add([int(i)], weights[i, g], "REPLACE")
    ob.modifiers.new("Armature", "ARMATURE").object = body.arm
    size = np.ptp(co, axis=0)
    print(f"{name}: {len(co)} vertices, height {co[:, Z].min():.3f} to {co[:, Z].max():.3f}, width {size[X]:.3f}, depth {size[Y]:.3f}")
    return ob


def shell(body, p):
    """The skin inside the limits, moved outward. Returns positions, faces and weights."""
    (low, high), (near, far), rise = p.get("z", (-9, 9)), p.get("x", (-1, 9)), p.get("rise", 0)
    bm = bmesh.new()
    bm.from_mesh(body.ob.data)
    for v, co in zip(bm.verts, body.co):
        v.co = co
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index != body.skin], context="FACES")
    cuts = [((0, 0, high), (0, 0, 1))] + [((s * x, 0, 0), (1, 0, 0)) for x in (near, far) if x > 0 for s in (-1, 1)]
    cuts += [((0, 0, low), (-s * rise, 0, 1)) for s in ((-1, 1) if rise else (1,))]
    for point, normal in cuts:
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=point, plane_no=normal)

    def outside(f):
        x, _, z = f.calc_center_median()
        return not (near < abs(x) < far and low + rise * abs(x) < z < high)

    bmesh.ops.delete(bm, geom=[f for f in bm.faces if outside(f)], context="FACES")
    bm.normal_update()
    bm.verts.index_update()
    co, normal = np.array([v.co for v in bm.verts]), np.array([v.normal for v in bm.verts])
    faces = [tuple(v.index for v in f.verts) for f in bm.faces]
    weights, layer = np.zeros((len(co), len(body.names))), bm.verts.layers.deform.active
    for v in bm.verts:
        for g, w in v[layer].items():
            weights[v.index, g] = w
    edge = np.array([v.is_boundary for v in bm.verts])
    bm.free()
    if not len(co):
        raise SystemExit("A shell's limits leave no skin")
    out, edges = co + normal * p["offset"], edges_of(faces)
    for _ in range(p.get("smooth", 0)):
        new = average(out, edges)
        new[edge] = out[edge]
        depth = ((new - co) * normal).sum(axis=1)
        out = new + normal * np.maximum(p["offset"] - depth, 0)[:, None]
    return out, faces, weights / weights.sum(axis=1)[:, None]


def build_shell(body, name, p):
    co, faces, weights = shell(body, p)
    if "paint" not in p:
        return add(body, name, co, faces, weights, p)
    up = Y if p.get("view") == "top" else Z
    flat = np.stack([abs(co[:, X]) if p.get("x", [0])[0] > 0 else co[:, X], co[:, up]], axis=1)
    low, high = flat.min(axis=0) - 0.002, flat.max(axis=0) + 0.002
    if up == Z:  # the back is a second drawing, to the right of the front
        shift = [high[0] - low[0], 0]
        behind = [np.cross(co[f[1]] - co[f[0]], co[f[2]] - co[f[0]])[Y] > 0 for f in faces]
        flat = np.concatenate([flat[list(f)] + np.multiply(shift, b) for f, b in zip(faces, behind)])
        high = high + shift
        p = p | {"paint": p["paint"] + [q | {"points": np.add(q["points"], shift).tolist(), "mirror": False}
                                        for q in p["paint"] if q.get("back")]}
        # Front shapes that go past the edge would show on the back: repaint it first
        plain = {"fill": p["color"], "points": [[high[0] - shift[0], low[1] - 1], [high[0] + 1, low[1] - 1], [high[0] + 1, high[1] + 1], [high[0] - shift[0], high[1] + 1]]}
        front = [q for q in p["paint"]][:len(p["paint"]) - sum(bool(q.get("back")) for q in p["paint"]) // 2]
        p["paint"] = front + [plain] + p["paint"][len(front):]
    return add(body, name, co, faces, weights, p, flat, (*low, *high))


def build_skirt(body, name, p, cols=241, rows=48):
    slit, (count, depth) = p["slit"], p["folds"]
    table = np.array(p["rows"])[::-1]
    top, front, side, back = p["rows"][0][0], *p["hem"]
    t, u = np.linspace(0, 1, rows), np.linspace(0, 1, cols)
    torso = ~np.isin(body.m.group, [g for g in body.names if g.startswith(("upperarm", "forearm", "hand"))])
    co, flat = [], []
    for k in t:
        # Degrees between the two edges: they overlap above the slit
        z0 = top + (front - top) * k
        opening = slit["open"] * np.clip((slit["top"] - z0) / (slit["top"] - front), 0, 1) ** slit.get("curve", 0.8)
        lap = slit["overlap"] * np.clip((z0 - slit["top"]) / (top - slit["top"]) * 4, 0, 1)
        angle = slit["angle"] + u * (360 - opening + lap)
        a = np.radians(angle)
        hem = np.where(np.cos(a) > 0, front, back) * np.cos(a) ** 2 + side * np.sin(a) ** 2
        z = calm = top + (hem - top) * k
        blown = np.zeros(cols)
        for at, wide, up, out in p.get("blow", ()):
            bump = np.exp(-(((angle - at + 180) % 360 - 180) / wide) ** 2)
            hem, blown = hem + up * bump, blown + out * bump
        z = top + (hem - top) * k
        d = np.stack([np.sin(a), -np.cos(a), np.zeros(cols)], axis=1)
        half = np.array([np.interp(calm, table[:, 0], table[:, i]) for i in (1, 2)])
        r = 1 / np.hypot(d[:, 0] / half[0], d[:, 1] / half[1])
        gather = 1 + 0.8 * np.exp(-((u - 1) / 0.12) ** 2)  # deeper folds next to the slit
        wave = np.sin(count * a + 0.9 * np.sin(2 * a + 1)) + 0.4 * np.sin((2 * count + 1) * a + 2)
        r = r + depth * k ** 1.3 * gather * wave + blown * k ** 2
        if "gathers" in p:
            g = p["gathers"]
            across, down = np.radians((angle - slit["angle"] + 180) % 360 - 180) * r, g["z"] - z
            far = np.hypot(across, down)
            r = r + g["depth"] * np.clip(down / 0.06, 0, 1) * np.exp(-far / g["reach"]) * (1 + np.sin(2 * g["count"] * np.arctan2(across, down)))
        center = np.array([0, p["center"], 0])
        ring = body.reach(center + [0, 0, z0], [0, 0, 1], d, torso) if z0 > slit["top"] - 0.08 else np.zeros(cols)
        r = np.maximum(r, ring + 0.006) + 0.003 * (1 - 2 * u)  # the front edge lies over the other one
        co.append(center + d * r[:, None] + np.stack([0 * z, 0 * z, z], axis=1))
        flat.append(np.stack([angle, z - hem], axis=1))
    co, flat, faces = np.concatenate(co), np.concatenate(flat), grid(rows, cols)
    weights = body.follow(co, ["spine", "pelvis", "thigh"], edges_of(faces), p.get("even", 60))
    box = (flat[:, 0].min(), 0, flat[:, 0].max(), flat[:, 1].max())
    return add(body, name, co, faces, weights, p, flat, box)


def both(co, faces):
    """The right side, added to the left one."""
    return join([(co, faces), (co * [-1, 1, 1], [tuple(reversed(f)) for f in faces])])


def arm_center(body, x):
    a, b, c = (body.m.joint(f"{n}.l") for n in ("upperarm", "forearm", "hand"))
    return np.array([x, *(np.interp(x, [a[X], b[X], c[X]], [a[i], b[i], c[i]]) for i in (Y, Z))])


def build_sleeve(body, name, p, cols=96, rows=90):
    xs, (count, depth) = np.array([r[0] for r in p["rows"]]), p["pleats"]
    a = np.linspace(0, 2 * math.pi, cols, endpoint=False)
    d = np.stack([np.zeros(cols), np.cos(a), np.sin(a)], axis=1)
    arm = (body.co[:, X] > 0) & np.isin(body.m.group, [f"{b}.l" for b in ("shoulder", "upperarm", "forearm")])
    want = []
    for x, r in p["rows"]:
        tight = body.reach(arm_center(body, x), [1, 0, 0], d, arm) + 0.008
        want.append(tight if r is None else np.maximum(tight, r * (1 - p.get("flat_below", 0) * np.maximum(-d[:, Z], 0))))
    want = np.array(want)
    x = np.linspace(xs[0], xs[-1], rows)
    r = np.array([np.interp(x, xs, want[:, i]) for i in range(cols)]).T
    for _ in range(4):
        r[1:-1] = (r[:-2] + 2 * r[1:-1] + r[2:]) / 4
    loose = np.clip((r - 0.052) / 0.03, 0, 1)
    r += loose * depth * (np.sin(count * a + 1.5 * np.sin(x * 40)[:, None]) + 0.35 * np.sin((2 * count + 1) * a + x[:, None] * 60))
    co = np.concatenate([arm_center(body, x[i]) + d * r[i][:, None] for i in range(rows)])
    co, faces = both(co, grid(rows, cols, closed=True))
    return add(body, name, co, faces, body.follow(co, ["shoulder", "upperarm", "forearm"], edges_of(faces), 15), p)


def build_feathers(body, name, p, rows=12):
    chance, parts, roots = np.random.default_rng(3), [], []
    for layer in range(2):
        for i in range(p["count"]):
            a = 2 * math.pi * (i + layer / 2 + chance.uniform(-0.15, 0.15)) / p["count"]
            out = np.array([0, math.cos(a), math.sin(a)])
            wide = np.cross(out, [1, 0, 0])
            root = arm_center(body, p["x"]) + out * (p["radius"] + 0.002 * layer)
            length, t = chance.uniform(*p["length"]), np.linspace(0, 1, rows)
            lean = np.radians(p["angle"] + chance.uniform(-10, 10) - 12 * layer + 25 * (0.5 - t))  # curls back to the arm at the root
            step = length / (rows - 1) * (-np.cos(lean)[:, None] * [1, 0, 0] + np.sin(lean)[:, None] * out)
            line = root + np.cumsum(step, axis=0) - step[0]
            half = length * 0.17 * np.sin(math.pi * np.minimum(0.18 + 0.82 * t, 1) ** 0.8) ** 0.8 + 0.0004
            lift = np.cross(wide, step / np.linalg.norm(step, axis=1)[:, None])
            v = np.stack([line - wide * half[:, None], line + lift * half[:, None] * 0.35, line + wide * half[:, None],
                          line - lift * half[:, None] * 0.05], axis=1).reshape(-1, 3)
            parts.append((v, grid(rows, 4, closed=True)))
            roots += [root] * len(v)
    co, faces = join(parts)
    co, faces = both(co, faces)
    roots = np.array(roots)
    roots = np.concatenate([roots, roots * [-1, 1, 1]])
    return add(body, name, co, faces, body.follow(roots, ["upperarm", "forearm"]), p)


def build_shoe(body, name, p, cols=48):
    """Shell of the leg down to the ball of the foot, a pointed toe built around the toes, and a heel."""
    left = (body.co[:, X] > 0) & (body.co[:, Z] < 0.1)
    foot = body.co[left]
    back, tip, ball = foot[:, Y].max(), foot[foot[:, Y].argmin()], body.m.joint("toe.l")[Y]
    leg, faces, leg_w = shell(body, {"z": [-9, p["z"]], "offset": p["offset"], "smooth": 15})
    faces = [f for f in faces if leg[list(f), Y].mean() > ball - 0.01]
    used = np.unique(np.concatenate(faces))
    new = np.full(len(leg), -1)
    new[used] = np.arange(len(used))
    leg, leg_w, leg_faces = leg[used], leg_w[used], [tuple(new[list(f)].tolist()) for f in faces]

    a = np.linspace(0, 2 * math.pi, cols, endpoint=False)
    d = np.stack([np.cos(a), np.zeros(cols), np.sin(a)], axis=1)
    cut = lambda y: body.m.section(np.array([0, y, 0]), np.array([0, 1.0, 0]), left)
    wide = cut(ball)
    middle = (wide.min(axis=0) + wide.max(axis=0)) / 2
    shape = body.reach(middle, [0, 1, 0], d, left)
    point = np.array([0.35 * middle[X] + 0.65 * tip[X], tip[Y] - p["toe"], 0.012])
    rings = []
    for y in np.linspace(ball + 0.03, point[Y] + 0.001, 40):
        k = max(0, (ball - y) / (ball - point[Y]))
        center = np.array([middle[X] + (point[X] - middle[X]) * k, y, middle[Z] + (point[Z] - middle[Z]) * k])
        r = shape * (1 - k ** 2.4) if y < ball else np.zeros(cols)
        if y > tip[Y] + 0.002:
            r = np.maximum(r, body.reach(center, [0, 1, 0], d, left))
        rings.append(center + d * (r + (p["offset"] + 0.0015 * min(1, (ball + 0.03 - y) / 0.02)) * (1 - k ** 6))[:, None])
    rings = np.array(rings)
    for _ in range(6):
        rings[1:-1] = (rings[:-2] + 2 * rings[1:-1] + rings[2:]) / 4
    co, faces = both(rings.reshape(-1, 3), grid(len(rings), cols, closed=True) + [tuple(range(39 * cols, 40 * cols))])
    toe_w = body.follow(co, ["foot", "toe"], edges_of(faces), 3)
    co, faces = join([(leg, leg_faces), (co, faces)])
    weights = np.concatenate([leg_w, toe_w])

    # Tilt the feet, keep the toes flat, and stand on the floor
    arm = body.arm
    if "standing" in arm:
        del arm["standing"]
    set_pose(arm, {"foot": ("X", p["heel"]), "toe": ("X", -p["heel"])})
    turn = {b: np.array(arm.matrix_world @ arm.pose.bones[b].matrix @ arm.data.bones[b].matrix_local.inverted()
                        @ arm.matrix_world.inverted()) for b in body.names if b in arm.pose.bones}
    one = np.c_[co, np.ones(len(co))]
    now = sum(weights[:, g][:, None] * (one @ turn[b].T)[:, :3] for g, b in enumerate(body.names) if weights[:, g].any())
    sole = BVHTree.FromPolygons(now.tolist(), faces)
    floor = now[:, Z].min()

    heel_parts, heel_w = [], []
    for s, side in ((1, "l"), (-1, "r")):
        under = (co[:, X] * s > 0) & (co[:, Y] > back - 0.045) & (co[:, Z] < 0.012)
        top = now[under].mean(axis=0)
        ring = np.stack([np.cos(a), np.sin(a), 0 * a], axis=1)
        v = np.array([[top[X], top[Y] - 0.012 + 0.012 * (1 - k), floor] + ring * (0.007 + 0.015 * k ** 1.8) for k in np.linspace(0, 1, 14)])
        # Each side goes up to the sole and a bit into it. Where there's no sole above, as high as the highest side
        hits = [sole.ray_cast(Vector((*v[-1, i, :2], floor - 0.01)), Vector((0, 0, 1)), top[Z] + 0.04 - floor)[0] for i in range(cols)]
        high = max(h[Z] for h in hits if h)
        for i, hit in enumerate(hits):
            v[:, i, Z] = floor + ((hit[Z] if hit else high) + 0.004 - floor) * np.linspace(0, 1, 14)
        v = np.c_[v.reshape(-1, 3), np.ones(14 * cols)] @ np.linalg.inv(turn[f"foot.{side}"]).T
        heel_parts.append((v[:, :3], grid(14, cols, closed=True) + [tuple(range(cols)), tuple(range(13 * cols, 14 * cols))]))
        w = np.zeros((14 * cols, len(body.names)))
        w[:, body.names.index(f"foot.{side}")] = 1
        heel_w.append(w)
    co, faces = join([(co, faces), *heel_parts])
    bm = bmesh.new()
    ob = add(body, name, co, faces, np.concatenate([weights, *heel_w]), p)
    bm.from_mesh(ob.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(ob.data)
    bm.free()

    root = arm.pose.bones["spine"]
    root.matrix = Matrix.Translation((0, 0, -floor)) @ root.matrix
    bpy.context.view_layer.update()
    arm["standing"] = json.dumps({b.name: [list(r) for r in b.matrix_basis] for b in arm.pose.bones if b.matrix_basis != Matrix()})
    print(f"Standing: heel tilted {p['heel']} degrees, model raised {-floor * 100:.1f} cm, lowest point of the shoes {posed(ob)[:, Z].min() * 100:.2f} cm")


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not bpy.app.background or len(args) not in (1, 2):
        raise SystemExit(__doc__)
    name = Path(args[0]).stem.removesuffix("_ref")
    path = Path(bpy.data.filepath)
    if path.name != f"{name}.blend" or path.parent.name != "models":
        raise SystemExit(f"Open assets/models/{name}.blend, not {path}")
    groups = json.loads((ROOT / "temp" / name / "clothes.json").read_text(encoding="utf-8"))
    body = Body()
    for group in args[1:] or groups:
        for piece, p in groups[group].items():
            globals()[f"build_{p['type']}"](body, piece, p)
    set_pose(body.arm, {})
    body.arm["dressed"] = all(piece in bpy.data.objects for g in groups.values() for piece in g)  # render_check.py reads it
    bpy.ops.wm.save_mainfile()
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
