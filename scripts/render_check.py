"""Render a character's front, side and back next to its reference, with the body covered. Never saves the .blend.

Usage:
  blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/render_check.py -- refs/<name>_ref.jpg <step> [head]
Writes temp/<name>/<step>.png, e.g. step1_body. With "head": a close-up of the front, 3/4, side and back, at the reference's scale.

Everything but the head and the hands gets a flat dark color without shading, before anything is rendered, until
apply_clothes.py has built every group of clothes. From then on, skin coming through the clothes shows.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_model import ARM, ROOT, Model

SHOWN = {"head"} | {f"{b}.{s}" for b in ARM - {"upperarm", "forearm"} for s in "lr"}
HEIGHT = 2.0  # meters shown vertically


def flat(name, color=None, image=None):
    """Material without shading: a color or an image."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    emit, out = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
    links.new(emit.outputs[0], out.inputs["Surface"])
    if image:
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = image
        links.new(tex.outputs["Color"], emit.inputs["Color"])
    else:
        emit.inputs["Color"].default_value = color
    return mat


def covered_mesh():
    """Copy of the body as posed, in world space, with the cover on until the model is dressed."""
    ob = bpy.data.objects["BaseMesh"]
    shown = np.isin(Model().group, list(SHOWN))
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    if len(me.vertices) != len(shown):
        raise SystemExit("A modifier changes the vertex count: can't tell which faces to cover")
    me.transform(ob.matrix_world)
    if bpy.data.objects["armature"].get("dressed"):
        print("Dressed: not covered")
        return me
    me.materials.append(flat("cover", (0.02, 0.022, 0.03, 1)))
    cover = len(me.materials) - 1
    count = 0
    for p in me.polygons:
        if not shown[list(p.vertices)].all():
            p.material_index = cover
            count += 1
    print(f"Covered {count} of {len(me.polygons)} faces")
    if not count:
        raise SystemExit("Nothing was covered: not rendering")
    return me


def main():
    if not bpy.app.background or "--" not in sys.argv or len(sys.argv[sys.argv.index("--") + 1:]) not in (2, 3):
        raise SystemExit(__doc__)
    image, step, *head = sys.argv[sys.argv.index("--") + 1:]
    if head not in ([], ["head"]):
        raise SystemExit(__doc__)
    name = Path(image).stem.removesuffix("_ref")
    if Path(bpy.data.filepath).name != f"{name}.blend":
        raise SystemExit(f"Open assets/models/{name}.blend, not {bpy.data.filepath}")

    render(image, name, step, bool(head))


def pieces():
    """Hair, clothes and accessories as posed, in world space: every other mesh on the armature."""
    graph, out = bpy.context.evaluated_depsgraph_get(), []
    for ob in bpy.data.objects["armature"].children_recursive:
        if ob.type == "MESH" and ob.name != "BaseMesh":
            me = bpy.data.meshes.new_from_object(ob.evaluated_get(graph))
            me.transform(ob.matrix_world)
            out.append(me)
    return out


def head_box(ref, name):
    """Part of the reference around the head as (left, bottom, right, top) fractions, and its height in head heights."""
    folder = ROOT / "temp" / name
    pose = next(p for p in (folder / "pose_fixed.json", folder / "pose.json") if p.is_file())
    frame = json.loads(pose.read_text(encoding="utf-8"))[0]
    x, y = frame["people"][0]["pose_keypoints_2d"][:2]  # nose
    x, y = x / frame["canvas_width"], 1 - y / frame["canvas_height"]
    size = json.loads((folder / "measures.json").read_text(encoding="utf-8"))["head_height"]["px"]
    w, h = size / ref.size[0], size / ref.size[1]
    return (x - 0.7 * w, y - 0.45 * h, x + 0.7 * w, y + 1.05 * h), 1.5


def render(image, name, step, head=False):
    """Render the model in its current pose to temp/<name>/<step>.png."""
    me, extra = covered_mesh(), pieces()
    # A new scene, so nothing from the file shows up uncovered
    scene = bpy.data.scenes.new("check")
    add = lambda n, data: (o := bpy.data.objects.new(n, data), scene.collection.objects.link(o))[0]
    ref = bpy.data.images.load(str((ROOT / image).resolve()))
    tall = max(v.co.z for v in me.vertices)
    ref_w = tall * ref.size[0] / ref.size[1]
    (left, front), (right, back) = (f([v.co[:2] for d in (me, *extra) for v in d.vertices], axis=0) for f in (np.min, np.max))
    box, bottom, shown = (0, 0, 1, 1), 0, max(HEIGHT, tall + 0.15)
    span, deep, mid_x, mid_y = right - left, back - front, (left + right) / 2, (front + back) / 2

    views = [(0, span, mid_x), (90, deep, -mid_y), (180, span, -mid_x)]
    if head:
        # Same scale as the reference: both are framed by their head height
        skull = np.array([v.co for v in me.vertices])[Model().group == "head"]
        size = tall - skull[skull[:, 1] < skull[:, 1].min() + 0.04][:, 2].min()
        box, heads = head_box(ref, name)
        nose = skull[skull[:, 1].argmin()][2]
        ref_w, bottom, shown = 1.4 * size, nose - 0.45 * size, heads * size
        views = [(0, 1.3 * size, 0), (-30, 1.3 * size, 0), (90, 1.3 * size, 0), (180, 1.3 * size, 0)]
        tall = bottom + shown

    x = 0.02 if head else 0.1
    gap = x
    plane = bpy.data.meshes.new("ref")
    plane.from_pydata([(x, 0, bottom), (x + ref_w, 0, bottom), (x + ref_w, 0, tall), (x, 0, tall)], [], [(0, 1, 2, 3)])
    uv = plane.uv_layers.new()
    for loop, co in zip(uv.data, [(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])]):
        loop.uv = co
    plane.materials.append(flat("ref", image=ref))
    add("ref", plane)
    x += ref_w + gap
    for angle, width, middle in views:
        place = Matrix.Translation((x + width / 2 - middle, 0, 0)) @ Matrix.Rotation(math.radians(angle), 4, "Z")
        for data in (me, *extra):
            add(f"view{angle}", data).matrix_world = place
        x += width + gap

    sun = add("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 2
    sun.rotation_euler = (math.radians(60), 0, math.radians(-20))
    scene.world = bpy.data.worlds.new("check")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get("Background") or scene.world.node_tree.nodes.new("ShaderNodeBackground")
    background.inputs["Color"].default_value = (0.4, 0.4, 0.4, 1)
    cam = add("cam", bpy.data.cameras.new("cam"))
    cam.data.type, cam.data.ortho_scale = "ORTHO", max(x, shown)
    cam.location, cam.rotation_euler = (x / 2, -5, bottom + shown / 2 - (0 if head else 0.05)), (math.radians(90), 0, 0)
    scene.camera = cam

    r = scene.render
    r.engine = bpy.context.scene.render.engine if "EEVEE" in bpy.context.scene.render.engine else "BLENDER_EEVEE"
    r.resolution_y, r.resolution_x, r.resolution_percentage = 900, int(900 * x / shown), 100
    r.image_settings.file_format = "PNG"
    r.filepath = str(ROOT / "temp" / name / f"{step}.png")
    scene.view_settings.view_transform = "Standard"
    bpy.ops.render.render(write_still=True, scene=scene.name)
    print(f"Wrote {r.filepath}")


if __name__ == "__main__":
    main()
