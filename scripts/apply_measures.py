"""Reshape a character's copy of the base model to its measures: mesh and armature together. Saves the copy.

Usage (close the copy in Blender first):
  blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/apply_measures.py -- refs/<name>_ref.jpg

Each bone gets a simple map (stretch along the bone, scale its cross-section) and the skin weights blend them, the same
way the rig bends the mesh. Factors are then adjusted until measure_model.py reads the targets of compare_measures.py.
The original shape is kept in the file, so it can be run again after changing measures.json.
Not supported: hips_height. hips_* only guides the pelvis: the hips' outline mostly comes from the thighs.
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_measures
from measure_model import ARM, X, Y, Z, Model, measure

ROUNDS = 12
GAP = 0.004  # meters kept between each inner thigh and the middle
OFFSETS = {"torso_length", "waist_height", "bust_height", "chin_to_shoulders"}
FIXED = {"hips_w", "hips_d", "hips_height"}
BREASTS = {"breast_out", "breast_w", "breast_h"}
ALARM = 15  # degrees the skin can bend more than in the base model, between two faces, before someone has to look
FOLD = 30  # degrees: where the base already bends this much nearby, the crease may be a natural fold
FRONT = 3  # how fast the change of the breasts fades toward the sides and the back: more keeps the whole front moving together
BELOW = 0.7  # how round the underside of changed breasts is: 0 = a bell, 1 = a full dome
LIFT = 0.5  # share of breast_h that lifts the upper half; the rest makes the dome taller, with a gentler slope above
EVEN = 12  # rounds of evening out the change between neighboring vertices


def smooth(x, nodes):
    """Interpolate {position: value} with no corners at the nodes."""
    xs = np.array(sorted(nodes))
    ys = np.array([nodes[k] for k in xs])
    i = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
    t = np.clip((x - xs[i]) / (xs[i + 1] - xs[i]), 0, 1)
    return ys[i] + (ys[i + 1] - ys[i]) * t * t * (3 - 2 * t)


class Shape:
    """The base shape and how to deform it. p: factors (1 = base), or meters for the OFFSETS rows."""

    def __init__(self, model, weights, base, leg):
        self.m, self.w, self.base, self.leg = model, weights, base, leg
        self.co, self.j = model.co.copy(), dict(model.joints)
        self.marks, self.under = model.marks, model.marks["underbust"]
        # Depth center of the trunk. It starts at the hip joints so the pelvis and the thighs scale around the same line
        spine = [self.j[b] for b in ("thigh.r", "spine.1", "spine.2", "spine.3", "spine.4", "kneck", "head")]
        spine = sorted((p for p in spine if p[Z] >= spine[0][Z]), key=lambda p: p[Z])
        self.spine_z, self.spine_y = [p[Z] for p in spine], [p[Y] for p in spine]

    def trunk(self, v, p):
        hip, sh = self.j["thigh.r"][Z], self.j["upperarm.r"][Z]
        head, neck = self.j["head"][Z], (self.j["kneck"][Z] + self.j["head"][Z]) / 2
        at = lambda row: hip + self.base[row] * self.leg
        z = v[:, Z]
        w = smooth(z, {at("hips_height"): p["hips_w"], hip: p["hips_w"], at("waist_height"): p["waist_w"],
                       self.under: p["underbust_w"], at("bust_height"): p["bust_w"], sh: p["shoulder_joints_w"], neck: p["neck_w"]})
        d = smooth(z, {at("hips_height"): p["hips_d"], hip: p["hips_d"], at("waist_height"): p["waist_d"],
                       self.under: p["underbust_d"], sh: (p["underbust_d"] + p["neck_d"]) / 2, neck: p["neck_d"]})
        dz = smooth(z, {hip: 0, at("waist_height"): p["waist_height"], at("bust_height"): p["bust_height"],
                        sh: p["torso_length"], head: p["torso_length"] + p["chin_to_shoulders"]})
        cy = np.interp(z, self.spine_z, self.spine_y)
        return np.stack([v[:, X] * w, cy + (v[:, Y] - cy) * d, z + dz], axis=1)

    def breasts(self, p):
        """The base shape with only the breasts changed: a dome over each one, that fades out before the ribs and the back.
        breast_h also lifts their upper half: pushing forward can't make them taller, because the chest slopes back above them."""
        out, tall_h = self.co.copy(), self.base["breast_h"] * self.leg
        ahead = np.interp(self.co[:, Z], self.spine_z, self.spine_y) - self.co[:, Y]
        for side in ("r", "l"):
            index, weight = self.w[f"breast.{side}"]
            core = self.co[index[weight > 0.95]]  # the area the breast bone moves alone, and the one where it leads
            area = self.co[index[weight > 0.5]]
            center, radius = (core.min(0) + core.max(0)) / 2, np.ptp(area, axis=0) / 2
            r = self.co - center
            tall = np.where(r[:, Z] < 0, center[Z] - self.under, min(radius[Z] * p["breast_h"], self.j["kneck"][Z] - center[Z]))  # it ends at the fold, so the ribs don't move
            far = np.clip(np.hypot(r[:, X] / radius[X], r[:, Z] / tall), 0, 1)
            front = np.clip(ahead / ahead[index[weight > 0.95]].min(), 0, 1)
            wall = np.clip(FRONT * front, 0, 1)  # the chest above has to follow, or it leaves a corner
            wall = wall * wall * (3 - 2 * wall)
            t = (1 - far) ** 2 * (1 + 2 * far)
            t += BELOW * smooth(r[:, Z], {self.under - center[Z]: 1, 0: 0}) * (1 - far ** 2 - t)  # a full curve down to the fold
            t *= wall
            out[:, Y] -= t * (p["breast_out"] - 1) * self.base["breast_out"] * self.leg
            out[:, X] += t * (p["breast_w"] - 1) * r[:, X]
        # Both breasts and the skin between them rise together: nothing at the tip, most at the upper edge, nothing at the neck
        lift = smooth(self.co[:, Z], {center[Z]: 0, self.under + tall_h: 1, self.j["kneck"][Z]: 0})
        lift *= smooth(abs(self.co[:, X]), {abs(center[X]): 1, abs(center[X]) + 1.2 * radius[X]: 0}) * wall
        out[:, Z] += LIFT * (p["breast_h"] - 1) * tall_h * lift
        return out

    def flare(self, co, p):
        """Widen the high hip after the bones' maps: one curve over pelvis and thighs together, or their border would dent."""
        hip = self.j["thigh.r"][Z]
        waist = self.trunk(np.array([[0, 0, self.marks["waist"]]]), p)[0, Z]
        low, middle = hip + self.base["hips_height"] * self.leg, (hip + waist) / 2
        t = np.clip(np.where(co[:, Z] > middle, (co[:, Z] - middle) / (waist - middle), (middle - co[:, Z]) / (middle - low)), 0, 1)
        co[:, X] *= 1 + (p["high_hip_w"] - 1) * (1 + np.cos(np.pi * t)) / 2

    def even(self, co):
        """Average the change of every vertex with its neighbors', so two bones' maps don't leave a seam. The base's own detail stays."""
        if not hasattr(self, "soft"):
            limbs = ("head", "forearm", "hand", "palm", "thumb", "index", "middle", "ring", "pinky", "shin", "foot", "toe")
            self.soft = ~np.any([np.char.startswith(self.m.group, n) for n in limbs], axis=0)
            self.count = np.maximum(np.bincount(self.m.edges.ravel(), minlength=len(co)), 1)
        a, b = self.m.edges.T
        change = co - self.co
        for _ in range(EVEN):
            near = np.stack([np.bincount(a, change[b, k], len(co)) + np.bincount(b, change[a, k], len(co)) for k in (X, Y, Z)], axis=1)
            change[self.soft] = (change / 2 + near / self.count[:, None] / 2)[self.soft]
        return self.co + change

    def limb(self, v, a, b, new_a, stretch, wide, deep, shift=None):
        """Bone from joint a to joint b, moved to new_a. wide/deep: {position along the bone, 0-1: factor}."""
        length = np.linalg.norm(b - a)
        axis = (b - a) / length
        deep_axis = np.array([0, 1.0, 0]) - axis[Y] * axis
        deep_axis /= np.linalg.norm(deep_axis)
        wide_axis = np.cross(axis, deep_axis)
        r = v - a
        t = r @ axis / length
        along = np.where(t < 0, t, np.where(t > 1, t - 1 + stretch, t * stretch)) * length
        out = (new_a + along[:, None] * axis + (r @ wide_axis * smooth(t, wide))[:, None] * wide_axis
               + (r @ deep_axis * smooth(t, deep))[:, None] * deep_axis)
        if shift:
            out[:, X] += smooth(t, shift)
        return out

    def maps(self, p, skin=True):
        """Bone name -> function that moves points (n, 3). skin=False for the bones themselves: no thigh shift."""
        j, out = self.j, {}
        one = lambda v: v[None, :]
        trunk = lambda v: self.trunk(v, p)
        for side in ("r", "l"):
            sh, el, wr = j[f"upperarm.{side}"], j[f"forearm.{side}"], j[f"hand.{side}"]
            hip, kn, an = j[f"thigh.{side}"], j[f"shin.{side}"], j[f"foot.{side}"]
            sh2 = trunk(one(sh))[0]
            el2 = sh2 + (el - sh) * p["upper_arm_length"]
            wr2 = el2 + (wr - el) * p["forearm_length"]
            hip2 = hip * [p["hip_joints_w"], 1, 1]
            kn2 = hip2 + (kn - hip) * p["thigh_length"]
            an2 = kn2 + (an - kn) * p["shin_length"]
            nodes = lambda *rows: tuple({t: (p[r + s] if isinstance(r, str) else r) for t, r in rows} for s in ("_w", "_d"))
            upper_arm = nodes((0, 1.0), (0.5, "upper_arm"), (1, "elbow"))
            forearm = nodes((0, "elbow"), (0.25, "forearm"), (0.97, "wrist"))
            thigh = nodes((0, "hips"), (0.25, "upper_thigh"), (0.5, "mid_thigh"), (1, "knee"))
            shin = nodes((0, "knee"), (0.3, "calf"), (0.9, "ankle"))
            shift = self.thigh_shift(side, hip, kn, hip2, thigh[0])

            def bind(*args):
                return lambda v: self.limb(v, *args)
            out[f"upperarm.{side}"] = bind(sh, el, sh2, p["upper_arm_length"], *upper_arm)
            out[f"forearm.{side}"] = bind(el, wr, el2, p["forearm_length"], *forearm)
            out[f"thigh.{side}"] = bind(hip, kn, hip2, p["thigh_length"], *thigh, shift if skin else None)
            out[f"shin.{side}"] = bind(kn, an, kn2, p["shin_length"], *shin)
            for b in ARM - {"upperarm", "forearm"}:
                out[f"{b}.{side}"] = lambda v, a=wr, b=wr2: b + (v - a) * p["hand_length"]
            for b in ("foot", "toe"):
                out[f"{b}.{side}"] = lambda v, a=an, b=an2: b + (v - a) * [1, p["foot_length"], 1]
        head, head2 = j["head"], trunk(one(j["head"]))[0]
        out["head"] = lambda v: head2 + (v - head) * [p["head_w"], p["head_d"], p["head_height"]]
        for b in j:
            out.setdefault(b, trunk)
        return out

    def thigh_shift(self, side, hip, kn, hip2, wide):
        """Widening a thigh around its bone would push it through the other one: move the excess outward."""
        sign = -1 if side == "r" else 1
        if not hasattr(self, "inner"):
            self.inner = {}
        if side not in self.inner:
            mask = self.m.group == f"thigh.{side}"
            self.inner[side] = {}
            for t in (0.2, 0.3, 0.4, 0.5, 0.65, 0.8):
                point = hip + (kn - hip) * t
                cut = self.m_base_section(point, kn - hip, mask)
                self.inner[side][t] = point[X] * sign, (cut[:, X] * sign).min()
        need, fade = 0.0, {0: 1.0, 1: 0.0}  # one gradual push along the thigh: abrupt changes leave a crease
        for t, (axis_x, inner) in self.inner[side].items():
            new_axis = axis_x + (hip2[X] - hip[X]) * sign
            new_inner = new_axis + (inner - axis_x) * float(smooth(np.array([t]), wide)[0])
            need = max(need, (min(GAP, max(inner, 0)) - new_inner) / float(smooth(np.array([t]), fade)[0]))
        return {t: sign * need * f for t, f in fade.items()}

    def m_base_section(self, point, axis, mask):
        current, self.m.co = self.m.co, self.co
        cut = self.m.section(point, axis, mask)
        self.m.co = current
        return cut

    def deform(self, p):
        """(vertices, bone name -> function that moves its head and tail)."""
        maps = self.maps(p)
        co, start = np.zeros_like(self.co), self.breasts(p)
        for b, (index, weight) in self.w.items():
            co[index] += maps[b](start[index]) * weight[:, None]
        self.flare(co, p)
        co = self.even(co)
        # Keep the soles on the same floor
        dz = self.co[:, Z].min() - co[:, Z].min()
        co[:, Z] += dz
        bones = self.maps(p, skin=False)
        return co, {b: (lambda v, f=f: f(np.asarray(v)[None, :])[0] + [0, 0, dz]) for b, f in bones.items()}


def alarms(ob, model, old, new):
    """Places where the skin bends more than ALARM degrees over the base, the sharpest first: (place, base bend, new bend, hint).
    It can't tell a flaw from a fold that belongs there, so someone has to look. Both sides of the body count as one place."""
    skin, sides = ob.data.materials.find("Skin"), {}
    faces = [tuple(p.vertices) for p in ob.data.polygons if p.material_index == skin]
    for i, f in enumerate(faces):
        for edge in zip(f, f[1:] + f[:1]):
            sides.setdefault(tuple(sorted(edge)), []).append(i)
    edges, pair = (np.array(x) for x in zip(*((e, s) for e, s in sides.items() if len(s) == 2)))
    first, second, third, last = (np.array([f[i] for f in faces]) for i in (0, 1, 2, -1))

    def bend(co):
        n = np.cross(co[third] - co[first], co[last] - co[second])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        return np.degrees(np.arccos(np.clip((n[pair[:, 0]] * n[pair[:, 1]]).sum(axis=1), -1, 1)))
    before, after, middle = bend(old), bend(new), old[edges].mean(axis=1)
    long = [np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1) for co in (old, new)]
    group = np.array([g.rsplit(".", 1)[0] for g in model.group[edges[:, 0]]])
    head = old[model.group == "head"]
    skip = np.isin(group, list(ARM - {"upperarm", "forearm"} | {"foot", "toe"}))  # full of small folds, only scaled
    skip |= (group == "head") & (middle[:, Y] < np.percentile(head[:, Y], 60))  # the face: step 2
    more = np.where(skip | (long[1] < 0.006), 0, after - before)  # tiny faces turn easily, and it doesn't show
    half, out = np.abs(middle) * [1, 0, 0] + middle * [0, 1, 1], []
    while more.max() > ALARM:
        i = more.argmax()
        near = before[(np.linalg.norm(middle - middle[i], axis=1) < 0.02) & (long[0] > 0.004)].max()
        hint = "natural fold, sharper?" if near > FOLD else "new crease"
        out.append((f"{model.group[edges[i, 0]]} {new[edges[i]].mean(axis=0).round(2).tolist()}", before[i], after[i], hint))
        more[np.linalg.norm(half - half[i], axis=1) < 0.05] = 0
    return out


def read_weights(ob):
    """Bone -> (vertex indices, normalized weights)."""
    if "elbows" in ob.vertex_groups:  # not a bone: apply_pose.py adds it again
        ob.vertex_groups.remove(ob.vertex_groups["elbows"])
    # The base model's eyes, teeth and tongue have no weights: attach them to the head, or they'd stay behind
    loose = [v.index for v in ob.data.vertices if not any(g.weight > 0 for g in v.groups)]
    if loose:
        ob.vertex_groups["head"].add(loose, 1.0, "REPLACE")
        print(f"Attached {len(loose)} vertices without weights to the head bone")
    names = [g.name for g in ob.vertex_groups]
    out = {}
    for v in ob.data.vertices:
        total = sum(g.weight for g in v.groups)
        for g in v.groups:
            if g.weight > 0:
                out.setdefault(names[g.group], []).append((v.index, g.weight / total))
    return {b: (np.array([i for i, _ in v]), np.array([x for _, x in v])) for b, v in out.items()}

def restore_base(ob, arm):
    """Save the original shape in the file the first time; bring it back on later runs."""
    me = ob.data
    if "base_shape" not in me.attributes:
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        me.attributes.new("base_shape", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", co)
        arm.data["base_bones"] = json.dumps({b.name: [*b.head_local, *b.tail_local] for b in arm.data.bones})
        return
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.attributes["base_shape"].data.foreach_get("vector", co)
    me.vertices.foreach_set("co", co)
    me.update()
    bones = json.loads(arm.data["base_bones"])
    move_bones(arm, {b: (v[:3], v[3:]) for b, v in bones.items()})


def move_bones(arm, ends):
    """ends: bone name -> (head, tail) in armature space."""
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for b in arm.data.edit_bones:
        roll = b.roll
        b.head, b.tail = ends[b.name]
        b.roll = roll
    bpy.ops.object.mode_set(mode="OBJECT")


def main():
    path = Path(bpy.data.filepath)
    if not bpy.app.background or "--" not in sys.argv:
        raise SystemExit(__doc__)
    image = sys.argv[sys.argv.index("--") + 1]
    name = Path(image).stem.removesuffix("_ref")
    if path.name != f"{name}.blend" or path.parent.name != "models":
        raise SystemExit(f"Open assets/models/{name}.blend, not {path}")

    _, target = compare_measures.load(image)
    target = {row: value for row, (value, _) in target.items()}
    ob, arm = bpy.data.objects["BaseMesh"], bpy.data.objects["armature"]
    if ob.data.shape_keys:
        raise SystemExit("The mesh has shape keys: they would keep the old proportions. Not supported yet")
    restore_base(ob, arm)

    weights = read_weights(ob)
    model = Model()
    base = measure(model)
    j = model.joint
    leg_now = lambda: np.linalg.norm(j("shin.r") - j("thigh.r")) + np.linalg.norm(j("foot.r") - j("shin.r"))
    leg = leg_now()
    shape = Shape(model, weights, base, leg)
    p = {r: 1.0 if r in BREASTS | {"high_hip_w"} else (target[r] - base[r]) * leg if r in OFFSETS else target[r] / base[r] for r in base}

    # First everything else, then only the breasts: solved together, each one would correct the other's changes
    for rows in [set(p) - FIXED - BREASTS] * ROUNDS + [BREASTS] * ROUNDS:
        model.co, move = shape.deform(p)
        model.joints = {b: move[b](v) for b, v in shape.j.items()}
        # Follow the same places of the body in every round: found again, they'd jump when two widths are close
        model.marks = {n: move["spine.3"]([0, 0, z])[Z] for n, z in shape.marks.items()}
        # Always against the base's leg: against its own, a shorter leg would make everything else look too big
        got = {r: v * leg_now() / leg for r, v in measure(model).items()}
        for r in rows:
            if r in OFFSETS:
                p[r] += 0.7 * (target[r] - got[r]) * leg
            else:
                p[r] *= (target[r] / got[r]) ** 0.7
        p |= {r: np.clip(p[r], 0.3, 6) for r in BREASTS}  # a target out of reach is marked in the table, it doesn't run away

    print(f"\n{'row':20}{'base':>8}{'target':>8}{'result':>8}")
    for r in base:
        off = abs(got[r] - target[r]) > 0.03 * abs(target[r])
        print(f"{r:20}{base[r]:8.3f}{target[r]:8.3f}{got[r]:8.3f}{'  <-- off by more than 3%' if off else ''}")
    crossed = (np.sign(shape.co[:, X]) * model.co[:, X] < -0.001) & (abs(shape.co[:, X]) > 0.001)
    print(f"Vertices that crossed to the other side: {crossed.sum()}")

    old, new = (co[model.edges[:, 1]] - co[model.edges[:, 0]] for co in (shape.co, model.co))
    folded = ((old * new).sum(axis=1) < 0) & (np.linalg.norm(old, axis=1) > 0.004)  # tiny edges turn around harmlessly
    print(f"Folded edges: {folded.sum()}")
    if folded.any():
        raise SystemExit("The mesh folds over itself: not saved. Check the rows marked above")

    found = alarms(ob, model, shape.co, model.co)
    print(f"Crease alarms: {len(found)}")
    for place, before, after, hint in found:
        print(f"  ALARM {place}: bends {after:.0f} degrees, {before:.0f} in the base ({hint})")
    if found:
        print("  Look at each one up close: fix the flaws, and tell the user what you kept and why. The hint isn't a verdict")

    inverse = np.array(ob.matrix_world.inverted())
    ob.data.vertices.foreach_set("co", (model.co @ inverse[:3, :3].T + inverse[:3, 3]).astype(np.float32).ravel())
    ob.data.update()
    to_arm, to_world = arm.matrix_world.inverted(), arm.matrix_world.copy()
    vec = type(to_arm.translation)
    move_bones(arm, {b.name: [to_arm @ vec(move[b.name](to_world @ end)) for end in (b.head_local, b.tail_local)]
                     for b in arm.data.bones})
    bpy.ops.wm.save_mainfile()
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
