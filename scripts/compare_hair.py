"""Compare the outline of the hair with the reference image. Never saves the .blend.

Usage (step 3, after apply_hair.py):
  blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/compare_hair.py -- refs/<name>_ref.jpg <step>

Reads temp/<name>/hair_outline.json, traced from the image, in its pixels. compare_clothes.py uses the same format:
  {"hair": {"pieces": ["Hair", "HairUnder"], "shapes": [[[x, y], ...], ...]}}
  pieces    objects of the model that make up that layer
  shapes    outline of what can be seen of it in the image: one closed line per separate part. A line inside another one is a hole
  hidden    optional, next to the layers: closed lines around what covers them in the image and isn't on the model yet. Not compared there
  limits    optional, next to the layers: {"edge": 0.02, "overlap": 0.75}. "edge": how far each side can be off, as a fraction of the total
            height. "overlap": least part of the two shapes together that they share (1 = the same shape)
It also reads outline.json (scale and rough pose, see compare_body.py), and face_outline.json and face.json: the hair is matched by the
face, so an inexact pose doesn't move it.

Only what can be seen counts, in the image and in the model: hair behind an arm isn't there. Until the model is dressed, its body is covered.
Writes temp/<name>/<step>_hair_outline.png: the image, the image with the model's hair (cyan), and the model with the image's hair (white).
Exits with an error if a row fails.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_hair import PIECES
from clip_test import posed
from compare_face import EYES, Head, draw, ring
from compare_body import LIMBS, REST, grow, in_part, pixels, take_pose
from measure_model import ROOT, X, Z
from render_check import covered_mesh

LIMITS = {"edge": 0.02, "overlap": 0.75}  # defaults, not facts: tune them in the character's file
TALL = 1400  # least height of each picture, in pixels
COLORS = {"hair": (0, 0.85, 1), "clothes": (1, 0.85, 0), "face": (1, 0, 0)}


def filled(shapes, box, zoom):
    """Mask of the traced shapes inside the box (left, top, right, bottom), rows from the top."""
    left, top, right, bottom = box
    xs = left + (np.arange((right - left) * zoom) + 0.5) / zoom
    ys = top + (np.arange((bottom - top) * zoom) + 0.5) / zoom
    out = np.zeros((len(ys), len(xs)), bool)
    for shape in shapes:
        for (x0, y0), (x1, y1) in zip(shape, shape[1:] + shape[:1]):
            if y0 != y1:
                rows = (ys > min(y0, y1)) & (ys <= max(y0, y1))
                out[rows] ^= xs[None] > (x0 + (ys[rows] - y0) * (x1 - x0) / (y1 - y0))[:, None]
    return out


def render(meshes, view, size, look, path):
    """What the camera sees: the number of the mesh in every pixel (0 = nothing), or with `look`, their real materials.
    `meshes`: [(mesh, number of each material slot)]; `view`: left, top, right and bottom in meters."""
    scene = bpy.data.scenes.new("layers")
    for me, slots in meshes:
        if not look:
            me = me.copy()
            slot = np.empty(len(me.polygons), np.int32)
            me.polygons.foreach_get("material_index", slot)
            me.materials.clear()
            for number in slots:
                mat = bpy.data.materials.new("layer")
                mat.use_nodes = True
                nodes = mat.node_tree.nodes
                nodes.clear()
                emit, out = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
                emit.inputs["Color"].default_value = (number / 255, 0, 0, 1)
                mat.node_tree.links.new(emit.outputs[0], out.inputs["Surface"])
                me.materials.append(mat)
            me.polygons.foreach_set("material_index", slot)
        scene.collection.objects.link(bpy.data.objects.new("layer", me))
    left, top, right, bottom = view
    cam = bpy.data.objects.new("layers", bpy.data.cameras.new("layers"))
    cam.data.type, cam.data.ortho_scale = "ORTHO", max(right - left, top - bottom)
    cam.location, cam.rotation_euler = ((left + right) / 2, -5, (top + bottom) / 2), (math.pi / 2, 0, 0)
    sun = bpy.data.objects.new("layers sun", bpy.data.lights.new("layers", "SUN"))
    sun.data.energy, sun.rotation_euler = 2, (math.radians(60), 0, math.radians(-20))
    for o in (cam, sun):
        scene.collection.objects.link(o)
    scene.world = bpy.data.worlds.new("layers")
    scene.world.use_nodes = True
    light = scene.world.node_tree.nodes.get("Background") or scene.world.node_tree.nodes.new("ShaderNodeBackground")
    light.inputs["Color"].default_value = (0.4, 0.4, 0.4, 1)
    scene.camera, r = cam, scene.render
    r.engine, r.film_transparent, scene.view_settings.view_transform = "BLENDER_EEVEE", True, "Standard" if look else "Raw"
    r.resolution_x, r.resolution_y, r.resolution_percentage = *size, 100
    r.image_settings.file_format, r.image_settings.color_mode, r.filepath = "PNG", "RGBA", str(path)
    if not look:  # no blending between neighbors, or the edges would get the number of another mesh
        r.filter_size, r.dither_intensity, scene.eevee.taa_render_samples = 0, 0, 1
    bpy.ops.render.render(write_still=True, scene=scene.name)
    px = pixels(bpy.data.images.load(str(path)))[::-1]
    if look:
        return px[..., :3] * px[..., 3:] + 0.67 * (1 - px[..., 3:])
    return np.where(px[..., 3] > 0.5, np.rint(px[..., 0] * 255), 0).astype(int)


def compare(image, step, kind):
    """The outline of the "hair" or the "clothes", or of "all" together with the body and the face. Returns the rows that failed."""
    name = Path(image).stem.removesuffix("_ref")
    if Path(bpy.data.filepath).name != f"{name}.blend":
        raise SystemExit(f"Open assets/models/{name}.blend, not {bpy.data.filepath}")
    folder = ROOT / "temp" / name
    read = lambda file: json.loads((folder / file).read_text(encoding="utf-8"))
    sheet, marks = read("outline.json"), read("face_outline.json")
    limits, layers, hidden, color = dict(LIMITS), {}, [], {}
    for k in ("clothes", "hair") if kind == "all" else (kind,):
        traced = read(f"{k}_outline.json")
        limits |= traced.pop("limits", {})
        hidden += traced.pop("hidden", [])
        layers |= traced
        color |= {layer: COLORS[k] for layer in traced}
    ref = bpy.data.images.load(str((ROOT / image).resolve()))
    (w, h), tall = ref.size, sheet["sole"] - sheet["top"]

    arm, body = bpy.data.objects["armature"], bpy.data.objects["BaseMesh"]
    arm.data.pose_position = "POSE"
    bpy.context.view_layer.update()
    print("Compared in", "its own pose" if take_pose(arm, sheet, folder) else "the rough pose of outline.json")
    built = {ob.name: ob for ob in arm.children_recursive if ob.type == "MESH" and ob is not body}
    for k in [k for k, v in layers.items() if not any(p in built for p in v["pieces"])]:
        print(f"{k}: not checked, it isn't built yet")
        del layers[k]
    if not layers:
        raise SystemExit("Nothing to compare")

    # Pixels of the image <-> meters of the model
    co, names = posed(body), [g.name for g in body.vertex_groups]
    group = np.array([names[max(v.groups, key=lambda g: g.weight).group] if v.groups else "" for v in body.data.vertices])
    floor = min(posed(ob)[:, Z].min() for ob in (body, *(o for n, o in built.items() if n not in PIECES)))
    floor -= 0 if "standing" in arm else sheet.get("heel", 0)
    scale = tall / (co[group == "head"][:, Z].max() - floor)
    face = Head(read("face.json"), Matrix.Identity(4))
    face.turned = co
    lines = face.features()
    if kind == "hair":
        both = [k for k in marks if k.split(".")[0] in ("iris", "nose", "mouth") and k in lines]
        px, py = np.mean([np.mean(np.atleast_2d(marks[k]["at"] if "iris" in k else marks[k]), axis=0) for k in both], axis=0)
        mx, mz = np.mean([np.mean(np.atleast_2d(lines[k][0] if "iris" in k else lines[k]), axis=0) for k in both], axis=0)
    else:
        path = next(p for p in (folder / "pose_fixed.json", folder / "pose.json") if p.is_file())
        frame = json.loads(path.read_text(encoding="utf-8"))[0]
        pose = np.array(frame["people"][0]["pose_keypoints_2d"]).reshape(-1, 3)[:, 0] * w / frame["canvas_width"]
        px, py = (pose[2] + pose[5]) / 2, sheet["sole"]
        mx, mz = np.mean([(arm.matrix_world @ arm.pose.bones[f"upperarm.{s}"].head)[X] for s in "lr"]), floor

    spread = np.array([q for v in layers.values() for s in v["shapes"] for q in s])
    room = 0.06 * tall
    box = (0, 0, w, h) if kind == "all" else tuple(int(round(v)) for v in (*(spread.min(axis=0) - room), *(spread.max(axis=0) + room)))
    zoom = max(1, math.ceil(TALL / (box[3] - box[1])))
    size = (box[2] - box[0]) * zoom, (box[3] - box[1]) * zoom
    canvas = lambda q: (np.atleast_2d(np.array(q, float)) - box[:2]) * zoom
    to_px = lambda q: (np.atleast_2d(q) - [mx, mz]) * [scale, -scale] + [px, py]
    view = mx + (box[0] - px) / scale, mz - (box[1] - py) / scale, mx + (box[2] - px) / scale, mz - (box[3] - py) / scale

    # Every piece gets a number, and the body one for each limb, the eyes and the rest
    meshes, number, graph = [], {ob: 5 * (i + 1) for i, ob in enumerate(built)}, bpy.context.evaluated_depsgraph_get()
    if len(number) > 40:
        raise SystemExit("Too many pieces to number")
    for ob in built.values():
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(graph))
        me.transform(ob.matrix_world)
        meshes.append((me, [number[ob.name]] * max(1, len(me.materials))))
    parts = {"rest": 210, **{k: 215 + 5 * i for i, k in enumerate(LIMBS)}, "eyes": 250}
    slot = np.zeros(len(body.data.polygons), np.int32)
    for i, part in enumerate(parts):
        if part in LIMBS:
            inside = in_part(group, part, True)
            slot[[inside[list(p.vertices)].mean() > 0.5 for p in body.data.polygons]] = i
    slot[[body.data.materials[p.material_index].name in EYES for p in body.data.polygons]] = len(parts) - 1
    skin = bpy.data.meshes.new("layers body")
    skin.from_pydata(co.tolist(), [], [tuple(p.vertices) for p in body.data.polygons])
    for _ in parts:
        skin.materials.append(None)
    skin.polygons.foreach_set("material_index", slot)
    with tempfile.TemporaryDirectory() as scratch:  # not the folder: an image viewer would show the unfinished ones
        seen = render([*meshes, (skin, list(parts.values()))], view, size, False, Path(scratch) / "numbers.png")
        look = render([*meshes, (covered_mesh(), [])], view, size, True, Path(scratch) / "look.png")

    bad, masks, free = [], {}, ~filled(hidden, box, zoom)
    print(f"{'row':26}{'image':>9}{'model':>9}{'off':>9}   (pixels of the image; off: % of the total height)")
    for k, v in layers.items():
        masks[k] = np.isin(seen, [number[p] for p in v["pieces"] if p in number])
        if kind == "all":  # its rows come from the other scripts
            continue
        want, got = filled(v["shapes"], box, zoom) & free, masks[k] & free
        if not want.any() or not got.any():
            bad.append(k)
            print(f"{k}: nothing to see in the {'model' if want.any() else 'image'}  <-- FAILS")
            continue
        for label, axis, end in (("left", 0, 0), ("right", 0, -1), ("top", 1, 0), ("bottom", 1, -1)):
            a, b = (np.flatnonzero(m.any(axis=axis))[end] / zoom + box[axis] for m in (want, got))
            failed = bool(abs(b - a) / tall > limits["edge"])
            bad += [f"{k} {label}"] * failed
            print(f"{f'{k} {label}':26}{a:9.1f}{b:9.1f}{(b - a) / tall:+9.1%}{'  <-- FAILS' if failed else ''}")
        share = (want & got).sum() / (want | got).sum()
        failed = bool(share < limits["overlap"])
        bad += [f"{k} overlap"] * failed
        print(f"{f'{k} overlap':26}{1:9.0%}{share:9.0%}{'':9}   missing {(want & ~got).sum() / want.sum():.0%} of the image's, "
              f"extra {(got & ~want).sum() / want.sum():.0%}{'  <-- FAILS' if failed else ''}")

    # The three pictures
    base = pixels(ref)[::-1, :, :3]
    xs, ys = (np.floor(a + (np.arange((b - a) * zoom) + 0.5) / zoom).astype(int) for a, b in ((box[0], box[2]), (box[1], box[3])))
    in_x, in_y = (xs >= 0) & (xs < w), (ys >= 0) & (ys < h)
    plain = np.ones((size[1], size[0], 3), np.float32)
    plain[np.ix_(in_y, in_x)] = base[ys[in_y]][:, xs[in_x]]
    over = plain.copy()

    def trace(mask, color):
        line = mask
        for _ in range(zoom + 1):
            line = grow(line)
        over[line & ~mask] = color

    if kind == "all":
        for part, c in {"rest": REST, **LIMBS, "eyes": COLORS["face"]}.items():
            trace(seen == parts[part], c)
        for k, v in lines.items():
            q = ring(to_px(v[0])[0], v[1] * scale) if "iris" in k else to_px(v)
            draw(over, canvas(q), COLORS["face"], 3 if len(q) > 1 else 8)
    for k, v in layers.items():
        trace(masks[k], color[k])
        for shape in v["shapes"]:
            for c, wide in (((0, 0, 0), 5), ((1, 1, 1), 2.6)):
                draw(look, canvas(shape + shape[:1]), c, wide)
    out = folder / f"{step}_{kind}_outline.png"
    result = bpy.data.images.new("result", 3 * size[0], size[1])
    px4 = np.ones((size[1], 3 * size[0], 4), np.float32)
    px4[..., :3] = np.concatenate([plain, over, look], axis=1)[::-1]
    result.pixels.foreach_set(px4.ravel())
    result.filepath_raw, result.file_format = str(out), "PNG"
    result.save()
    print(f"Wrote {out}")
    return bad


def main(kind="hair", doc=__doc__):
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not bpy.app.background or len(args) != 2:
        raise SystemExit(doc)
    bad = compare(*args, kind)
    if bad:
        raise SystemExit(f"FAILED against the image: {', '.join(bad)}")
    print("Every checked row matches the image")


if __name__ == "__main__":
    main()
