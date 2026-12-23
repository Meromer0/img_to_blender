"""Compare a character's measures with the base model and check that the result is buildable. No Blender needed.

Usage: python scripts/compare_measures.py refs/<name>_ref.jpg
Reads base_measures.json (ratios to the leg length, see measure_model.py) and temp/<name>/measures.json:

  {"<row>": {"px": 40, "status": "visible" | "estimated" | "unknown", "note": "..."}}

px: pixels of the original image, null = no data. Optional "change": the value agreed with the user when it differs from
the reading, relative to the base model (-0.1 = 10% smaller, 0 = keep the base's); it wins over px. Bone lengths and joint widths come from temp/<name>/pose_fixed.json
(or pose.json) unless the sheet gives them. temp/<name>/outline.json (format in compare_outline.py) gives a second scale: the
raw readings are compared as fractions of the total height too, and "scale": "sole" measures the leg from hip to sole. A missing depth (*_d) follows its width, and a missing
underbust_w follows bust_w, and high_hip_w the waist and the hips; anything else keeps the base's value.
"""
import json
import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATUS = {"visible", "estimated", "unknown"}
LENGTHS = ("torso_length", "upper_arm_length", "forearm_length", "head_height", "hand_length")


def pose_rows(folder):
    """Skeleton in image pixels, averaging both sides."""
    path = next(p for p in (folder / "pose_fixed.json", folder / "pose.json") if p.is_file())
    frame = json.loads(path.read_text(encoding="utf-8"))[0]
    width, height = struct.unpack(">II", (folder / "overlay.png").read_bytes()[16:24])
    k = frame["people"][0]["pose_keypoints_2d"]
    p = [(k[i] * width / frame["canvas_width"], k[i + 1] * height / frame["canvas_height"]) for i in range(0, len(k), 3)]
    pair = lambda a, b, c, d: (math.dist(p[a], p[b]) + math.dist(p[c], p[d])) / 2
    mid = lambda a, b: ((p[a][0] + p[b][0]) / 2, (p[a][1] + p[b][1]) / 2)
    return {
        "hip_y": mid(8, 11)[1],
        "torso_length": math.dist(mid(2, 5), mid(8, 11)),
        "shoulder_joints_w": math.dist(p[2], p[5]), "hip_joints_w": math.dist(p[8], p[11]),
        "upper_arm_length": pair(2, 3, 5, 6), "forearm_length": pair(3, 4, 6, 7),
        "thigh_length": pair(8, 9, 11, 12), "shin_length": pair(9, 10, 12, 13),
    }


def leg_scale(pose, outline, hip_y, hip_to_sole):
    """Leg length in image pixels: from the joints, or from the hip to the sole ("scale": "sole" in outline.json)."""
    if outline.get("scale", "leg") == "sole":
        return (outline["sole"] - hip_y) / hip_to_sole
    return pose["thigh_length"] + pose["shin_length"]


def scale_warnings(v, base, sheet, pose, outline, hip_y, hip_to_sole):
    """Does the table still match the image when everything is measured against the total height instead of the leg?"""
    if not outline:
        return ["no outline.json: the scale wasn't checked (see compare_outline.py)"]
    tall, out, limit = outline["sole"] - outline["top"], [], outline.get("limits", {}).get("scale", 0.05)
    model = hip_to_sole + v["torso_length"] + v["chin_to_shoulders"] + v["head_height"]
    readings = {"hip to sole": (outline["sole"] - hip_y, hip_to_sole)}
    for row in v:
        px = sheet.get(row, {}).get("px") or pose.get(row)
        if px and row not in ("thigh_length", "shin_length"):
            readings[row] = px, v[row]
    for row, (px, ratio) in readings.items():
        off = (ratio / model) / (px / tall) - 1
        if abs(off) > limit:
            out.append(f"{row}: {off:+.0%} from the image as a fraction of the total height")
    changes = [v[r] / base[r] - 1 for r in LENGTHS]
    if max(sum(c > limit for c in changes), sum(c < -limit for c in changes)) > len(changes) / 2:
        out.append("most lengths change in the same direction: suspect the scale before the character")
    return out


def targets(base, sheet, pose, leg):
    """Row -> (ratio, source). Every base row gets a value."""
    out = {}
    for row, base_value in base.items():
        entry = sheet.get(row, {})
        width = "bust_w" if row == "underbust_w" else row[:-1] + "w"
        if entry.get("change") is not None:
            out[row] = base_value * (1 + entry["change"]), "agreed"
        elif entry.get("px") is not None:
            out[row] = entry["px"] / leg, entry["status"]
        elif row in pose:
            out[row] = pose[row] / leg, "pose"
        elif (row.endswith("_d") or row == "underbust_w") and width in out and out[width][1] != "base":
            out[row] = base_value * out[width][0] / base[width], "follows width"
        elif row == "high_hip_w":
            out[row] = base_value * sum(out[r][0] / base[r] for r in ("waist_w", "hips_w")) / 2, "between waist and hips"
        else:
            out[row] = base_value, "base"
    return out


def warnings(v):
    """Shapes that make body parts intersect or deform badly."""
    out = []
    if v["upper_thigh_w"] > v["hip_joints_w"]:
        out.append("upper thighs overlap: upper_thigh_w > hip_joints_w")
    if v["hips_w"] < v["hip_joints_w"] + 0.5 * v["upper_thigh_w"]:
        out.append("hips too narrow to hold the thighs")
    if v["bust_w"] > v["shoulder_joints_w"] + 0.02:
        out.append("chest wider than the shoulder joints: lowered arms would cut into it")
    for big, small in (("upper_arm", "wrist"), ("forearm", "wrist"), ("upper_thigh", "mid_thigh"),
                       ("mid_thigh", "knee"), ("calf", "ankle"), ("hips", "waist"), ("bust", "waist")):
        if v[f"{big}_w"] < v[f"{small}_w"]:
            out.append(f"{big} thinner than {small}")
    return out


def load(image, check=False):
    """(base ratios, {row: (target ratio, source)}) for a reference image. With `check`, the scale warnings too."""
    folder = ROOT / "temp" / Path(image).stem.removesuffix("_ref")
    base = json.loads((ROOT / "base_measures.json").read_text(encoding="utf-8"))
    leg_meters, hip_to_sole = base.pop("_leg_meters"), base.pop("_hip_to_sole")
    sheet = json.loads((folder / "measures.json").read_text(encoding="utf-8"))
    bad = [r for r, e in sheet.items() if r not in base or e.get("status") not in STATUS]
    if bad:
        sys.exit(f"Unknown row or status in measures.json: {bad}" + (
            "\nbust_d mixed the ribcage and the breasts: use underbust_d and breast_out" if "bust_d" in bad else ""))
    path, pose = folder / "outline.json", pose_rows(folder)
    outline, hip_y = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}, pose.pop("hip_y")
    hip_to_sole += outline.get("heel", 0) / leg_meters  # heels raise the hips
    out = targets(base, sheet, pose, leg_scale(pose, outline, hip_y, hip_to_sole))
    if not check:
        return base, out
    return base, out, scale_warnings({r: v for r, (v, _) in out.items()}, base, sheet, pose, outline, hip_y, hip_to_sole)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    base, result, scale = load(sys.argv[1], check=True)
    print(f"{'row':20}{'base':>8}{'target':>8}{'change':>8}  source")
    for row, (value, source) in result.items():
        print(f"{row:20}{base[row]:8.3f}{value:8.3f}{value / base[row] - 1:+8.0%}  {source}")
    print("\nBase warnings:", warnings(base) or "none")
    print("Target warnings:", warnings({r: v for r, (v, _) in result.items()}) or "none")
    print("Scale warnings:", *(scale or ["none"]), sep="\n  ")


if __name__ == "__main__":
    main()
