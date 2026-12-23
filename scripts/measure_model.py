"""Measure a Blender model's body. Never modifies the .blend. Two uses:

1. Base model, once (again only if female_model.blend changes). Writes base_measures.json:
     blender --background female_model.blend --python scripts/measure_model.py
2. Edited copy, to verify it. Run inside Blender with the copy open; returns the measures, saves nothing:
     import runpy
     result = runpy.run_path(r"<root>/scripts/measure_model.py", run_name="__main__")["REPORT"]

Every value is a ratio to the leg length (hip joint to knee joint to ankle joint), so images and models can be compared.
*_w is the width seen from the front, *_d the depth seen from the side. Limbs are measured on the right side.
The chest has independent parts: underbust_* is the ribcage right below the breasts, breast_out how far the breasts stand
out from it, breast_w the width of one breast at half that distance, and breast_h its height there, from the fold up. bust_w is
the whole outline at their height.
high_hip_w is halfway between the hip joints and the waist: how early the hips flare.
"""
import json
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ARM = {"upperarm", "forearm", "hand", "palm1", "palm2", "palm3", "palm4"} | {
    f"{f}{i}" for f in ("thumb", "index", "middle", "ring", "pinky") for i in (1, 2, 3)}
X, Y, Z = 0, 1, 2


class Model:
    marks = None  # heights of the waist, the fold under the breasts and the bust: measure() finds them, unless they're already set

    def __init__(self, mesh="BaseMesh", armature="armature"):
        ob, self.arm = bpy.data.objects[mesh], bpy.data.objects[armature]
        me = ob.data
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        # Add the shape keys, if any, without touching the mesh
        if me.shape_keys:
            keys = me.shape_keys.key_blocks
            read = lambda k: np.array([p.co for p in k.data])
            co = read(keys[0]) + sum((k.value * (read(k) - read(k.relative_key)) for k in keys[1:] if not k.mute),
                                     np.zeros_like(co))
        m = np.array(ob.matrix_world)
        self.co = co @ m[:3, :3].T + m[:3, 3]
        names = [g.name for g in ob.vertex_groups]
        self.group = np.array([names[max(v.groups, key=lambda g: g.weight).group] if v.groups else ""
                               for v in me.vertices])
        # Vertices of the nose tip and the chin, found on the base shape: on a changed face the nose may not be the frontmost point
        head, start = np.where(self.group == "head")[0], co
        if "base_shape" in me.attributes:
            start = np.empty(len(co) * 3, np.float32)
            me.attributes["base_shape"].data.foreach_get("vector", start)
            start = start.reshape(-1, 3)
        self.nose = head[start[head][:, Y].argmin()]
        near = head[start[head][:, Y] < start[self.nose][Y] + 0.04]
        self.chin = near[start[near][:, Z].argmin()]
        edges = np.empty(len(me.edges) * 2, int)
        me.edges.foreach_get("vertices", edges)
        self.edges = edges.reshape(-1, 2)
        self.joints = {b.name: np.array(self.arm.matrix_world @ b.head_local) for b in self.arm.data.bones}

    def joint(self, bone):
        return self.joints[bone]

    def section(self, point, axis, mask):
        """Points where the plane through `point`, perpendicular to `axis`, cuts the masked part of the mesh."""
        e = self.edges[mask[self.edges].all(axis=1)]
        d = (self.co[e] - point) @ (axis / np.linalg.norm(axis))
        cut = d[:, 0] * d[:, 1] < 0
        e, d = e[cut], d[cut]
        t = (d[:, 0] / (d[:, 0] - d[:, 1]))[:, None]
        return self.co[e[:, 0]] * (1 - t) + self.co[e[:, 1]] * t


def measure(m):
    j = m.joint
    base = np.array([g[:-2] if g.endswith((".l", ".r")) else g for g in m.group])
    right = np.char.endswith(m.group, ".r")
    torso = ~np.isin(base, list(ARM | {"head", "shin", "foot", "toe"}))
    arm_r, leg_r = np.isin(base, list(ARM)) & right, np.isin(base, ["thigh", "shin", "foot"]) & right
    sh, el, wr = j("upperarm.r"), j("forearm.r"), j("hand.r")
    hip, kn, an = j("thigh.r"), j("shin.r"), j("foot.r")
    dist = lambda a, b: np.linalg.norm(a - b)
    leg = dist(hip, kn) + dist(kn, an)
    r = {}

    # Skeleton
    r["torso_length"] = sh[Z] - hip[Z]
    r["shoulder_joints_w"] = dist(sh, j("upperarm.l"))
    r["hip_joints_w"] = dist(hip, j("thigh.l"))
    r["upper_arm_length"], r["forearm_length"] = dist(sh, el), dist(el, wr)
    r["thigh_length"], r["shin_length"] = dist(hip, kn), dist(kn, an)

    # Head, hand and foot
    head, chin = m.co[base == "head"], m.co[m.chin][Z]
    r["head_height"] = head[:, Z].max() - chin
    r["head_w"], r["head_d"] = np.ptp(head[:, X]), np.ptp(head[:, Y])
    r["chin_to_shoulders"] = chin - sh[Z]
    r["hand_length"] = wr[X] - m.co[arm_r][:, X].min()
    r["foot_length"] = np.ptp(m.co[np.isin(base, ["foot", "toe"]) & right][:, Y])

    # Torso: horizontal cuts from below the hip joints to the shoulders
    levels = np.linspace(hip[Z] - 0.25 * leg, sh[Z] - 0.03, 120)
    cuts = [m.section(np.array([0, 0, z]), np.array([0, 0, 1.0]), torso) for z in levels]
    w, d = (np.array([np.ptp(c[:, a]) if len(c) else 0 for c in cuts]) for a in (X, Y))
    f = (levels - hip[Z]) / (sh[Z] - hip[Z])  # 0 = hip joints, 1 = shoulder joints
    pick = lambda values, lo, hi, best: int(best(np.where((f > lo) & (f < hi), values, np.nan)))
    if m.marks is None:
        bust, waist = pick(d, 0.5, 0.9, np.nanargmax), pick(w, 0.15, 0.6, np.nanargmin)
        # The fold under the breasts: where the front moves forward the fastest between the waist and the bust
        front = np.array([c[:, Y].min() if len(c) else 0 for c in cuts])
        fold = waist + int(np.argmax(front[waist:bust - 3] - front[waist + 4:bust + 1]))
        m.marks = {"waist": levels[waist], "underbust": levels[fold], "bust": levels[bust]}
    at = {n: m.section(np.array([0, 0, z]), np.array([0, 0, 1.0]), torso) for n, z in m.marks.items()}
    hips = pick(w, -1, 0.15, np.nanargmax)
    at["hips"] = cuts[hips]
    for name, z in (("bust", m.marks["bust"]), ("waist", m.marks["waist"]), ("hips", levels[hips])):
        r[f"{name}_height"] = z - hip[Z]
        r[f"{name}_w"], r[f"{name}_d"] = np.ptp(at[name][:, X]), np.ptp(at[name][:, Y])
    middle = m.section(np.array([0, 0, (hip[Z] + m.marks["waist"]) / 2]), np.array([0, 0, 1.0]), torso)
    r["high_hip_w"] = np.ptp(middle[:, X])
    del r["bust_d"]  # ribcage and breasts together: measured apart below

    under, c = at["underbust"], at["bust"]
    rib, tip = under[:, Y].min(), c[:, Y].min()
    r["underbust_w"], r["underbust_d"] = np.ptp(under[:, X]), np.ptp(under[:, Y])
    r["breast_out"] = rib - tip
    c = c[(c[:, X] < 0) & (c[:, Y] < (c[:, Y].min() + c[:, Y].max()) / 2)]
    c = c[np.argsort(-c[:, X])]
    xs = np.linspace(0, -c[:, X].min(), 400)
    r["breast_w"] = np.ptp(xs[np.interp(xs, -c[:, X], c[:, Y]) < (rib + tip) / 2])
    side = m.section(c[c[:, Y].argmin()], np.array([1.0, 0, 0]), torso)  # from the side, through the tip
    side = side[(side[:, Z] > m.marks["underbust"]) & (side[:, Z] < sh[Z]) & (side[:, Y] < (c[:, Y].min() + c[:, Y].max()) / 2)]
    side = side[np.argsort(side[:, Z])]
    zs = np.linspace(m.marks["underbust"], sh[Z], 400)
    r["breast_h"] = np.ptp(zs[np.interp(zs, side[:, Z], side[:, Y]) < (rib + tip) / 2])

    # Limbs: cuts perpendicular to the bone. Arms are horizontal in the rest pose: their front width is vertical
    def limb(name, a, b, t, mask, axis):
        c = m.section(a + (b - a) * t, b - a, mask)
        r[f"{name}_w"], r[f"{name}_d"] = np.ptp(c[:, axis]), np.ptp(c[:, Y])

    limb("neck", j("kneck"), j("head"), 0.5, np.isin(base, ["kneck", "head", "spine.4"]), X)
    for name, a, b, t in (("upper_arm", sh, el, 0.5), ("elbow", sh, el, 0.98), ("forearm", el, wr, 0.25),
                          ("wrist", el, wr, 0.97)):
        limb(name, a, b, t, arm_r, Z)
    for name, a, b, t in (("upper_thigh", hip, kn, 0.25), ("mid_thigh", hip, kn, 0.5), ("knee", hip, kn, 0.98),
                          ("calf", kn, an, 0.3), ("ankle", kn, an, 0.9)):
        limb(name, a, b, t, leg_r, X)
    return {k: round(float(v / leg), 3) for k, v in r.items()}


if __name__ == "__main__":
    MODEL = Model()
    REPORT = measure(MODEL)
    if bpy.app.background and Path(bpy.data.filepath).name == "female_model.blend":
        # Two facts about the base model that aren't proportions to change: compare_measures.py takes them out of the rows
        hip, knee, ankle = (MODEL.joint(b) for b in ("thigh.r", "shin.r", "foot.r"))
        leg = np.linalg.norm(hip - knee) + np.linalg.norm(knee - ankle)
        REPORT |= {"_leg_meters": round(float(leg), 4), "_hip_to_sole": round(float((hip[Z] - MODEL.co[:, Z].min()) / leg), 4)}
        (ROOT / "base_measures.json").write_text(json.dumps(REPORT, indent=2) + "\n", encoding="utf-8")
        print("Wrote base_measures.json")
