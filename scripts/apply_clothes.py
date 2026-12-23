"""Build a character's clothes around the finished body, one group at a time. Saves the copy.

Usage (close the copy in Blender first):
  blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/apply_clothes.py -- refs/<name>_ref.jpg [group]

Reads temp/<name>/clothes.json: {group: {piece: {...}}}. Without a group it builds all of them, in order.
Meters, in the T-pose. |x| is used for x, so pieces are symmetric. Every piece has "type", "color" and optionally "rough".
  shell   tight cloth: a copy of the body's surface, with its weights
            z, x       [low, high] limits; "rise": the lower limit goes up by this much per meter of |x|
            offset     distance to the skin; "smooth": rounds of tightening, so it bridges hollows
            taut       optional {"z": [low, high], "x": [full, zero], "amount": 0 to 1, "center": y}: pulls the front straight
                       across, e.g. between the breasts, inside |x| < zero
            outline    optional [[x, z], ...]: keep only what's inside ("view": "top" makes them [x, y], "side" [y, z])
            rim        optional {center, points: [[degrees, z], ...]}: smooth top edge around the torso, from 0 (front) to 180 (back), the same on both sides
            loose      optional [[z, offset], ...] from the bottom up, for baggy cloth; "wrinkles": {depth, size: [across, up]}
            folds      optional [[x, z, x, z, width, height], ...]: folds of the front, along lines. Negative heights sink
            edge       optional thickness of the border; "fine": times to subdivide, for the wrinkles
  skirt   rows: [[z, half width, half depth], ...] from the waist down; hem: height at the front, side and back;
            folds: count and depth; slit: angle of its front edge, height where it opens, degrees open at the hem,
            degrees of overlap above it; "curve": lower = wide open from the top (0.8)
            degree: meters per degree of the drawing (0.006, for a wide skirt; about 0.003 for a tight one)
            gap: [least distance to the skin, how far the two edges are apart where they overlap] ([0.006, 0.003])
            ruches: optional [count, depth] of the folds across a tight skirt, deepest at the sides
            blow: optional [[angle, width in degrees, up, out], ...]: where the wind lifts the hem and pushes it out
            gathers: optional folds fanning out from a point next to the slit: its height "z", count, depth and reach
  sleeve  rows: [[x, radius], ...] (null = follow the arm); pleats: count and depth
  feathers  x and radius of the ring they grow from, count, length [low, high], and angle away from the arm
  shoe    z: height of the top; offset; toe: how far the point goes past the toes; blunt: higher = rounder toe (2.4); heel: degrees the foot is tilted.
            heel_r: radius of the heel at the floor and at the top. "loose", "outline" and "edge" work like in a shell
            It also stores the tilted feet as the armature's "standing" pose, which every other pose starts from
  strap   belt around the hips: path: [[degrees, z, distance to the skin], ...], w: width, thick; "closed": true for a full turn;
            center: y of its middle; bones: the skin it follows (["spine", "pelvis"]), evened out "even" times;
            via: [[x, y, z], ...] instead of path, pulled tight over the skin at `gap` in `smooth` rounds (100); on: name of a strap built before, to move with it; leg: x of the middle of the left leg, for a strap around each leg
  buckle  plates on a strap: at: [[degrees, z, tilt], ...], size: [width, height], thick, gap: distance to the skin;
            leg: like in a strap; frame: optional width of the border, for an open buckle with a prong
  press   the dress holds the breasts together: a shape key of the body ("pressed"), so the bare body doesn't change. Put it first in its group.
            in: how far each one moves to the middle; z: [zero, full, full, zero] heights; round: how far the top half swells, at: [x, z] of
            the middle of the swelling and size: how far it reaches
"metal": true makes a piece metallic.
"paint" draws on the piece's texture, in order: {"fill" or "line": color, "points": [...], "w": line width, "mirror": true,
"dash": [on, off] for stitches, "thread": true to draw them as sewn thread with needle holes, in relief, "smooth": true, "back": true to draw it on the back of a shell too ("only": not on the front), "repeat": [first, step, count]}. Points are [x, z] on a shell seen from the front ("view": "top" makes them
[x, y]), [degrees, meters above the hem] on a skirt, [meters along it, meters from its middle] on a strap and [y, z] on a shoe.
"""
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector, noise
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_face import fade, linear
from apply_hair import band, grid, join, spline
from clip_test import posed, set_pose
from measure_model import ROOT, X, Y, Z, Model

PIXELS = 2048  # longer side of a painted texture; double if it has thread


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


def paint(name, color, shapes, box, degree=0.006):
    """Texture covering `box` (left, bottom, right, top) in the units of the points, and its relief if it has thread."""
    sewn = any(s.get("thread") for s in shapes)
    span = np.array([box[2] - box[0], box[3] - box[1]])
    # A skirt's box is degrees x meters
    real = span * ([degree, 1] if span[0] > 10 else [1, 1])
    w, h = np.maximum(PIXELS * (1 + sewn) * real / real.max(), 16).astype(int)
    px = real[0] / w
    img = np.tile(np.array(linear(color)), (h, w, 1))
    gx, gy = np.meshgrid((np.arange(w) + 0.5) * px, (np.arange(h) + 0.5) * px)

    relief = np.full((h, w), 0.5)

    def sew(s, near, at, across):
        """Rounded stitches with light on top, twisted, a bit uneven, between dark needle holes on a pressed seam."""
        (on, off), half = s["dash"], s["w"] / 2
        n = np.floor(at / (on + off))
        uneven = lambda k: np.modf(np.abs(np.sin(n * 12.9898 + k) * 43758.5453))[0] - 0.5  # -0.5 to 0.5, one per stitch
        along = at - n * (on + off) - on / 2
        side = across - half * (0.35 * uneven(1) + 0.5 * uneven(2) * along / on)
        far = np.hypot(np.maximum(abs(along) - (on * (1 + 0.25 * uneven(3)) / 2 - half), 0), side)
        hole = np.hypot(np.maximum(on / 2 + half * 0.3 - abs(along), 0) * 1.5 + np.maximum(abs(along) - on / 2 - half * 0.3, 0), across)
        seam = 0.55 * np.clip(1 - (near / (2.2 * half)) ** 2, 0, 1)
        dark = np.maximum(seam, 0.9 * np.clip((half * 0.8 - hole) / px + 0.5, 0, 1))
        cover, up = np.clip((half - far) / px + 0.5, 0, 1), np.sqrt(np.clip(1 - (far / half) ** 2, 0, 1))
        light = (0.35 + 0.65 * up) * (0.86 + 0.14 * np.sin((along + side * 1.2) * 2 * math.pi / (0.45 * on)))
        img[..., :3] *= (1 - dark)[..., None]
        img[..., :3] = img[..., :3] * (1 - cover)[..., None] + (np.array(linear(s["line"])[:3]) * light[..., None]) * cover[..., None]
        relief[:] = np.where(cover > 0.5, 0.5 + 0.5 * up, np.minimum(relief, 0.5 - 0.5 * dark))

    def draw(s, pts):
        p = (np.array(pts, float) - box[:2]) * real / span
        if s.get("smooth"):
            p = spline(p, 12 * len(p))
        closed = "fill" in s or s.get("closed")
        ends = list(zip(p, np.roll(p, -1, axis=0)))[:None if closed else -1]
        near, inside = np.full((h, w), 1e9), np.zeros((h, w), bool)
        at, across, start = np.zeros((h, w)), np.full((h, w), 1e9), 0
        for a, b in ends:
            d, spot = b - a, ...
            if "fill" not in s:  # only the pixels around it
                (l, u), (r, o) = np.maximum((np.minimum(a, b) - 2 * s["w"]) / px - 2, 0).astype(int), np.maximum((np.maximum(a, b) + 2 * s["w"]) / px + 2, 0).astype(int)
                spot = np.s_[u:o, l:r]
            x, y, was = gx[spot] - a[0], gy[spot] - a[1], near[spot]
            t = np.clip((x * d[0] + y * d[1]) / max(d @ d, 1e-12), 0, 1)
            this = np.hypot(x - t * d[0], y - t * d[1])
            if "dash" in s:
                at[spot] = np.where(this < was, start + t * math.hypot(*d), at[spot])
                if s.get("thread"):
                    across[spot] = np.where(this < was, np.copysign(this, x * d[1] - y * d[0]), across[spot])
                start += math.hypot(*d)
            near[spot] = np.minimum(was, this)
            if "fill" in s and a[1] != b[1]:
                inside ^= ((a[1] > gy) != (b[1] > gy)) & (gx < a[0] + (gy - a[1]) * d[0] / d[1])
        if s.get("thread"):
            return sew(s, near, at, across)
        far = np.where(inside, -near, near) if "fill" in s else near - s["w"] / 2
        cover = np.clip(0.5 - far / px, 0, 1)[..., None]
        if "dash" in s:
            cover = cover * (at % sum(s["dash"]) < s["dash"][0])[..., None]
        img[:] = img * (1 - cover) + np.array(linear(s.get("fill") or s["line"])) * cover

    for s in shapes:
        first, step, count = s.get("repeat", (0, 0, 1))
        for i in range(count):
            pts = [[x + first + step * i, y] for x, y in s["points"]]
            draw(s, pts)
            if s.get("mirror"):
                draw(s, [[-x, y] for x, y in pts])
    def save(name, pixels, **kind):
        old = bpy.data.images.get(name)
        if old:
            bpy.data.images.remove(old)
        out = bpy.data.images.new(name, int(w), int(h), **kind)
        out.pixels.foreach_set(pixels.astype(np.float32).ravel())
        out.pack()
        return out

    c = np.clip(img[..., :3], 0, 1)
    img[..., :3] = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    high = np.concatenate([np.repeat(relief[..., None], 3, axis=2), np.ones((h, w, 1))], axis=2)
    return save(name, img), save(f"{name} relief", high, is_data=True) if sewn else None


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
    me.polygons.foreach_set("use_smooth", [p["type"] != "buckle"] * len(faces))
    mat = bpy.data.materials.get(name)
    if mat:
        bpy.data.materials.remove(mat)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = mat.diffuse_color = linear(p["color"])
    bsdf.inputs["Roughness"].default_value = p.get("rough", 0.4)
    bsdf.inputs["Metallic"].default_value = float(p.get("metal", False))
    if flat is not None:
        tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image, relief = paint(name, p["color"], p["paint"], box, p.get("degree", 0.006))
        mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if relief:
            high, bump = mat.node_tree.nodes.new("ShaderNodeTexImage"), mat.node_tree.nodes.new("ShaderNodeBump")
            high.image = relief
            bump.inputs["Distance"].default_value = 0.001
            mat.node_tree.links.new(high.outputs["Color"], bump.inputs["Height"])
            mat.node_tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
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
    if "taut" in p:  # the base model has a tiny hole between the breasts: its border would stay behind
        bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=10)
    cuts = [((0, 0, high), (0, 0, 1))] + [((s * x, 0, 0), (1, 0, 0)) for x in (near, far) if x > 0 for s in (-1, 1)]
    lines, axes = p.get("outline", []), {"top": (X, Y), "side": (Y, Z)}.get(p.get("view"), (X, Z))
    mirrored = axes[0] == X
    for a, b in zip(lines, lines[1:] + lines[:1]):
        for s in (1, -1) if mirrored and max(a[0], b[0]) > 0 else (1,) if not mirrored else ():
            point, normal = [0, 0, 0], [0, 0, 0]
            point[axes[0]], point[axes[1]] = s * a[0], a[1]
            normal[axes[0]], normal[axes[1]] = s * (b[1] - a[1]), a[0] - b[0]
            cuts.append((point, normal))
    cuts += [((0, 0, low), (-s * rise, 0, 1)) for s in ((-1, 1) if rise else (1,))]
    for point, normal in cuts:
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=point, plane_no=normal)

    def outside(f):
        middle = f.calc_center_median()
        x, _, z = middle
        if lines:
            u, v = middle[axes[0]], middle[axes[1]]
            u = abs(u) if mirrored else u
            if sum((a[1] > v) != (b[1] > v) and u < a[0] + (v - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                   for a, b in zip(lines, lines[1:] + lines[:1])) % 2 == 0:
                return True
        return not (near < abs(x) < far and low + rise * abs(x) < z < high)

    bmesh.ops.delete(bm, geom=[f for f in bm.faces if outside(f)], context="FACES")
    if "rim" in p:  # split every edge exactly where the curve crosses it
        curve = spline(p["rim"]["points"], 200)
        over = lambda v: v.co.z - np.interp(math.degrees(math.atan2(abs(v.co.x), p["rim"]["center"] - v.co.y)), *curve.T)
        high_by = {v: over(v) for v in bm.verts}
        on = set()
        for e in bm.edges[:]:
            a, b = e.verts
            if high_by[a] * high_by[b] < 0:
                on.add(bmesh.utils.edge_split(e, a, high_by[a] / (high_by[a] - high_by[b]))[1])
        for f in bm.faces[:]:
            ends = [v for v in f.verts if v in on]
            if len(ends) == 2:
                bmesh.utils.face_split(f, *ends)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if max((high_by[v] for v in f.verts if v not in on), key=abs) > 0], context="FACES")
    for _ in range(p.get("fine", 0)):
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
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
    offset = np.interp(co[:, Z], *np.array(p["loose"]).T) if "loose" in p else np.full(len(co), p["offset"])
    out, edges = co + normal * offset[:, None], edges_of(faces)
    for _ in range(p.get("smooth", 0)):
        new = average(out, edges)
        new[edge] = out[edge]
        depth = ((new - co) * normal).sum(axis=1)
        out = new + normal * np.maximum(offset - depth, 0)[:, None]
    if "taut" in p:
        q = p["taut"]
        hips, (bottom, top) = Hips(body, q["center"]), q["z"]
        pull = q["amount"] * fade(abs(out[:, X]), *q["x"]) * fade(out[:, Z], bottom + 0.03, bottom) * fade(out[:, Z], top - 0.03, top)
        pull *= (out[:, Y] < q["center"]) & ~edge
        for rounds in (40, 40, 40, 10, 0):  # smoothing spreads the bunched cloth but lets it sink, so it ends with a pull
            for _ in range(rounds):
                out += (average(out, edges) - out) * pull[:, None]
            for i in np.flatnonzero(pull):
                x, y, z = out[i]
                goal = hips.at(math.degrees(math.atan2(x, q["center"] - y)), z, offset[i])
                if goal[Y] < y:
                    out[i] += (goal - out[i]) * pull[i]
    if lines:  # the cut leaves a ragged border
        sides = {(f[i - 1], f[i]) for f in faces for i in range(len(f))}
        rim = np.array([e for e in sides if e[::-1] not in sides])
        for _ in range(20):
            step, along = average(out, rim) - out, np.zeros_like(out)
            np.add.at(along, rim[:, 0], out[rim[:, 1]] - out[rim[:, 0]])
            np.add.at(along, rim[:, 1], out[rim[:, 1]] - out[rim[:, 0]])
            along /= np.maximum(np.linalg.norm(along, axis=1), 1e-9)[:, None]
            step -= (step * along).sum(axis=1)[:, None] * along  # sliding along the border would leave the skin's weights behind
            out[edge] += step[edge]
    if "folds" in p:  # they fade out before the border, or it would look wavy
        inner = np.array([np.linalg.norm(co[edge] - q, axis=1).min() for q in co])
        inner = np.clip((inner - 0.004) / 0.03, 0, 1)
    for x0, z0, x1, z1, wide, high in p.get("folds", ()):
        a, d = np.array([x0, z0]), np.array([x1 - x0, z1 - z0])
        t = ((co[:, [X, Z]] - a) @ d) / (d @ d)
        far = np.linalg.norm(co[:, [X, Z]] - a - np.clip(t, 0, 1)[:, None] * d, axis=1)
        out += normal * (high * np.exp(-(far / wide) ** 2) * np.sin(math.pi * np.clip(t, 0.08, 0.92)) ** 0.5
                         * np.clip(-2 * normal[:, Y], 0, 1) * inner)[:, None]
    if "wrinkles" in p:
        (across, up), deep = p["wrinkles"]["size"], p["wrinkles"]["depth"]
        ridge = np.array([1 - 2 * abs(noise.noise(Vector((x / across, y / across, z / up + 0.9 * (abs(x) - y) / across)))) for x, y, z in co])
        out += normal * (deep * ridge * offset / offset.max())[:, None]
    if "loose" in p:  # the inner sides of the legs stop at the middle
        out[:, X] = np.where(abs(co[:, X]) > 0.001, np.sign(co[:, X]) * np.maximum(out[:, X] * np.sign(co[:, X]), 0.0002), out[:, X])
    if "edge" in p:
        count = {}
        for f in faces:
            for a, b in zip(f, f[1:] + f[:1]):
                count.setdefault((min(a, b), max(a, b)), []).append((a, b))
        rim = [c[0] for c in count.values() if len(c) == 1]
        used = sorted({v for e in rim for v in e})
        new = {v: len(out) + i for i, v in enumerate(used)}
        out = np.concatenate([out, out[used] - normal[used] * p["edge"]])
        weights = np.concatenate([weights, weights[used]])
        faces = faces + [(b, a, new[a], new[b]) for a, b in rim]
    return out, faces, weights / weights.sum(axis=1)[:, None]


def build_press(body, name, p):
    ob, co = body.ob, body.co
    x, side = abs(co[:, X]), np.sign(co[:, X])
    low, full, still, top = p["z"]
    torso = np.char.startswith(body.m.group, "spine") | np.char.startswith(body.m.group, "breast")
    held = torso * fade(co[:, Y], -0.07, -0.02) * fade(co[:, Z], full, low) * fade(co[:, Z], still, top) * fade(x, 0.08, 0.15)
    # The first `in` meters fold flat against the middle, and the rest moves in without changing
    soft = lambda v: 0.005 * np.log1p(np.exp((v - p["in"]) / 0.005))
    new = co.copy()
    new[:, X] += side * held * np.minimum(soft(x) - soft(0) * np.exp(-x / 0.005) + 0.03 * np.minimum(x, p["in"]) - x, 0)
    a, z = p["at"]
    swell = p["round"] * torso * fade(co[:, Y], -0.03, 0.0) * np.exp(-((abs(new[:, X]) - a) ** 2 + (co[:, Z] - z) ** 2) / p["size"] ** 2)
    new[:, Y] -= swell * 0.85
    new[:, Z] += swell * 0.5
    crossed = (new[:, X] * side < -1e-6).sum()
    if crossed:
        raise SystemExit(f"{name}: {crossed} vertices would cross the middle")
    me = ob.data
    if me.shape_keys and "pressed" in me.shape_keys.key_blocks:
        raise SystemExit("The breasts are already pressed: remove that shape key first")
    if not me.shape_keys:
        ob.shape_key_add(name="Basis")
    key = ob.shape_key_add(name="pressed", from_mix=False)
    m = np.array(ob.matrix_world)[:3, :3]
    rest = np.array([v.co for v in me.shape_keys.key_blocks[0].data])
    key.data.foreach_set("co", (rest + (new - co) @ np.linalg.inv(m).T).astype(np.float32).ravel())
    key.value = 1
    bpy.context.view_layer.update()
    body.__init__()
    print(f"{name}: moved {(np.linalg.norm(new - co, axis=1) > 1e-5).sum()} vertices, at most {np.linalg.norm(new - co, axis=1).max() * 100:.1f} cm")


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
        split = len(p["paint"]) - sum(bool(q.get("back")) for q in p["paint"]) // 2
        p["paint"] = [q for q in p["paint"][:split] if q.get("back") != "only"] + [plain] + p["paint"][split:]
    ob = add(body, name, co, faces, weights, p, flat, (*low, *high))
    if "rim" in p:  # or the thin border bends the shine of the faces next to it
        ob.data.set_sharp_from_angle(angle=math.radians(60))
    return ob


def build_skirt(body, name, p, cols=241, rows=48):
    slit, (count, depth), (gap, lie) = p["slit"], p["folds"], p.get("gap", (0.006, 0.003))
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
        bare = r
        if "ruches" in p:  # they lean and shift around the body, or they'd look like rings
            ruche, deep = p["ruches"]
            across = math.pi * ruche * k + 1.1 * np.sin(a + 0.6) + 0.7 * np.sin(2 * a + 2)
            r = r + deep * (0.6 + 0.4 * np.sin(a) ** 2) * min(1, 6 * k, 8 * (1 - k)) * (1 - abs(np.sin(across)) + 0.4 * np.sin(2.3 * across + 3 * a))
        if "gathers" in p:
            g = p["gathers"]
            across, down = np.radians((angle - slit["angle"] + 180) % 360 - 180) * r, g["z"] - z
            far = np.hypot(across, down)
            r = r + g["depth"] * np.clip(down / 0.06, 0, 1) * np.exp(-far / g["reach"]) * (1 + np.sin(2 * g["count"] * np.arctan2(across, down)))
        center = np.array([0, p["center"], 0])
        ring = body.reach(center + [0, 0, z0], [0, 0, 1], d, torso) if z0 > slit["top"] - 0.08 else np.zeros(cols)
        if "ruches" in p:
            r = np.maximum(r, ring + gap + (r - bare))
        r = np.maximum(r, ring + gap) + lie * (1 - 2 * u)  # the front edge lies over the other one
        co.append(center + d * r[:, None] + np.stack([0 * z, 0 * z, z], axis=1))
        flat.append(np.stack([angle, z - hem], axis=1))
    co, flat, faces = np.concatenate(co), np.concatenate(flat), grid(rows, cols)
    weights = body.follow(co, ["spine", "pelvis", "thigh"], edges_of(faces), p.get("even", 60))
    box = (flat[:, 0].min(), 0, flat[:, 0].max(), flat[:, 1].max())
    return add(body, name, co, faces, weights, p, flat, box)


class Hips:
    """The outline of the hips, as cloth pulled tight around them, to hang belts on."""
    def __init__(self, body, center, leg=0):
        self.body, self.center, self.rings = body, np.array([leg, center, 0]), {}
        self.a = np.radians(np.arange(0, 360, 5))
        self.mask = ~np.isin(body.m.group, [g for g in body.names if g.startswith(("upperarm", "forearm", "hand"))])
        if leg:
            self.mask &= body.co[:, X] > 0

    def ring(self, z):
        if z not in self.rings:
            d = np.stack([np.sin(self.a), -np.cos(self.a), 0 * self.a], axis=1)
            self.rings[z] = self.body.reach(self.center + [0, 0, z], [0, 0, 1], d, self.mask)
        return self.rings[z]

    def at(self, degrees, z, gap):
        a, low = np.radians(degrees), math.floor(z * 100) / 100
        r = [np.interp(a, self.a, self.ring(round(k, 2)), period=2 * math.pi) for k in (low, low + 0.01)]
        r = r[0] + (r[1] - r[0]) * (z - low) * 100 + gap
        return self.center + np.array([math.sin(a) * r, -math.cos(a) * r, z])

    def out(self, degrees, z):
        """Direction away from the surface."""
        n = np.cross(self.at(degrees + 4, z, 0) - self.at(degrees - 4, z, 0), self.at(degrees, z + 0.02, 0) - self.at(degrees, z - 0.02, 0))
        return n / np.linalg.norm(n)

    def weights(self, co, faces, p):
        if "on" in p:
            strap = bpy.data.objects[p["on"]]
            near = np.array([v.co for v in strap.data.vertices])
            w = np.zeros((len(near), len(self.body.names)))
            for v in strap.data.vertices:
                for g in v.groups:
                    w[v.index, self.body.names.index(strap.vertex_groups[g.group].name)] = g.weight
            w = np.array([w[np.linalg.norm(near - q, axis=1).argsort()[:4]].mean(axis=0) for q in co])
        else:
            w = self.body.follow(co, p.get("bones", ["spine", "pelvis"]), edges_of(faces), p.get("even", 10))
        if p["type"] == "buckle":  # plates don't bend
            n = len(co) // len(p["at"])
            w = np.repeat([w[i:i + n].mean(axis=0) for i in range(0, len(co), n)], n, axis=0)
        return w / w.sum(axis=1)[:, None]


def build_strap(body, name, p):
    hips = Hips(body, p["center"], p.get("leg", 0))
    if "via" in p:
        center, skin = spline(p["via"], 16 * len(p["via"])), BVHTree.FromPolygons(body.co.tolist(), body.faces)
        for i in range(p.get("smooth", 100) + 1):
            if i:
                center[1:-1] = (center[:-2] + 2 * center[1:-1] + center[2:]) / 4
            near = [skin.find_nearest(q) for q in center]
            normal = np.array([n[1] for n in near])
            deep = p["gap"] - ((center - np.array([n[0] for n in near])) * normal).sum(axis=1)
            center += normal * np.maximum(deep, 0)[:, None]
        for _ in range(20):
            normal[1:-1] = (normal[:-2] + 2 * normal[1:-1] + normal[2:]) / 4
    else:
        path = [list(q) for q in p["path"]]
        if p.get("closed"):  # some points of the next and previous turns keep the seam smooth
            turn = lambda q, d: [q[0] + d, *q[1:]]
            n = len(path)
            line = spline([turn(q, -360) for q in path] + path + [turn(q, 360) for q in path], (3 * n - 1) * 16 + 1)[n * 16:2 * n * 16 + 1]
        else:
            line = spline(path, 16 * len(path))
        center, normal = np.array([hips.at(*q) for q in line]), np.array([hips.out(q[0], q[1]) for q in line])
    along = np.gradient(center, axis=0)
    if p.get("closed"):
        along[[0, -1]] = center[1] - center[-2]
    step = np.linalg.norm(np.diff(center, axis=0), axis=1)
    along /= np.linalg.norm(along, axis=1)[:, None]
    normal -= (normal * along).sum(axis=1)[:, None] * along
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    co, faces = band(center, np.cross(normal, along), normal, np.full(len(center), p["w"] / 2), p["thick"])
    flat = box = None
    if "paint" in p:
        s = np.repeat(np.concatenate([[0], np.cumsum(step)]), 4)
        flat = np.stack([s, np.tile([-1, -0.85, 0.85, 1], len(center)) * p["w"] / 2], axis=1)
        box = (0, -p["w"] / 2, s[-1], p["w"] / 2)
    if p.get("leg"):
        co, faces = both(co, faces)
    return add(body, name, co, faces, hips.weights(co, faces, p), p, flat, box)


def build_buckle(body, name, p):
    hips, (w, h), t, parts = Hips(body, p["center"], p.get("leg", 0)), p["size"], p["thick"], []

    def block(place, loops, caps):
        """Rectangles [half width, half height, distance out, x of the middle], joined in order."""
        v = np.array([place(x + sx * a, sy * b, n) for a, b, n, x in loops for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        rows = len(loops)
        parts.append((v, grid(rows, 4, closed=True) + ([(3, 2, 1, 0), tuple(range(4 * rows - 4, 4 * rows))] if caps else
                                                      [(4 * rows - 4 + i, 4 * rows - 4 + (i + 1) % 4, (i + 1) % 4, i) for i in range(4)])))

    for degrees, z, tilt in p["at"]:
        middle, n = hips.at(degrees, z, p["gap"]), hips.out(degrees, z)
        side = np.cross([0, 0, 1], n)
        side /= np.linalg.norm(side)
        up, k = np.cross(n, side), math.radians(tilt)
        side, up = side * math.cos(k) + up * math.sin(k), up * math.cos(k) - side * math.sin(k)
        place = lambda x, y, out: middle + side * x + up * y + n * out
        if "frame" in p:
            f = p["frame"]
            block(place, [(w / 2, h / 2, 0, 0), (w / 2 - f * 0.15, h / 2 - f * 0.15, t, 0), (w / 2 - f * 0.85, h / 2 - f * 0.85, t, 0), (w / 2 - f, h / 2 - f, 0, 0)], False)
            block(place, [(w * 0.3, f * 0.3, t * 0.4, -w * 0.18), (w * 0.3, f * 0.22, t * 1.2, -w * 0.18)], True)
        else:
            block(place, [(w / 2, h / 2, 0, 0), (w / 2, h / 2, t * 0.6, 0), (w / 2 - t * 0.5, h / 2 - t * 0.5, t, 0)], True)
    co, faces = join(parts)
    if p.get("leg"):
        co, faces = both(co, faces)
    return add(body, name, co, faces, hips.weights(co, faces, p), p)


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
    leg, faces, leg_w = shell(body, {k: p[k] for k in ("loose", "outline", "view", "edge") if k in p}
                              | {"z": [-9, p["z"]], "offset": p["offset"], "smooth": p.get("smooth", 15)})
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
        r = shape * (1 - k ** p.get("blunt", 2.4)) if y < ball else np.zeros(cols)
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

    heel_parts, heel_w, (thin, thick) = [], [], p.get("heel_r", (0.007, 0.022))
    for s, side in ((1, "l"), (-1, "r")):
        under = (co[:, X] * s > 0) & (co[:, Y] > back - 0.045) & (co[:, Z] < 0.012)
        top = now[under].mean(axis=0)
        ring = np.stack([np.cos(a), np.sin(a), 0 * a], axis=1)
        v = np.array([[top[X], top[Y] - 0.012 + 0.012 * (1 - k), floor] + ring * (thin + (thick - thin) * k ** 1.8) for k in np.linspace(0, 1, 14)])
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
    flat = co[:, [Y, Z]] if "paint" in p else None
    box = (*(flat.min(axis=0) - 0.002), *(flat.max(axis=0) + 0.002)) if "paint" in p else None
    ob = add(body, name, co, faces, np.concatenate([weights, *heel_w]), p, flat, box)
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
    keys = bpy.data.objects["BaseMesh"].data.shape_keys
    chosen = args[1:] or groups
    if keys and "pressed" in keys.key_blocks and any(p["type"] == "press" for g in chosen for p in groups[g].values()):
        bpy.data.objects["BaseMesh"].shape_key_remove(keys.key_blocks["pressed"])  # start again from the bare body
    body = Body()
    for group in chosen:
        for piece, p in groups[group].items():
            globals()[f"build_{p['type']}"](body, piece, p)
    set_pose(body.arm, {})
    body.arm["dressed"] = all(piece in bpy.data.objects for g in groups.values() for piece in g if g[piece]["type"] != "press")  # render_check.py reads it
    bpy.ops.wm.save_mainfile()
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
