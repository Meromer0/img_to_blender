"""Correct an extracted pose and redraw it. Run extract_pose.py first.

Usage: python scripts/fix_pose.py refs/<name>_ref.jpg
Reads temp/<name>/pose.json (never modified) and the corrections in temp/corrections.json:

  {"<name>": {"<part>": {"<point>": [x, y] or [x, y, confidence]}}}

part: pose, foot, face, hand_right, hand_left (the character's sides, after the automatic hand swap).
x, y: pixels of the original image. Confidence defaults to 0.9.
Writes pose_fixed.json, pose_fixed.png and overlay_fixed.png to temp/<name>/.
"""
import json
import math
import struct
import sys
from pathlib import Path

from extract_pose import ROOT, add_overlay, load_env, run, upload

R_WRIST, L_WRIST = 4, 7
RIGHT, LEFT = "hand_right_keypoints_2d", "hand_left_keypoints_2d"


def fix(person, corrections, sx, sy):
    """Apply corrections in place. sx, sy: image pixels -> keypoint coordinates."""
    def point(key, i):
        return person[key][i * 3:i * 3 + 2]

    # SDPose names hands by screen side: swap them if that brings each one closer to its wrist
    if person.get(RIGHT) and person.get(LEFT):
        r, l = point("pose_keypoints_2d", R_WRIST), point("pose_keypoints_2d", L_WRIST)
        hr, hl = point(RIGHT, 0), point(LEFT, 0)
        if math.dist(hr, l) + math.dist(hl, r) < math.dist(hr, r) + math.dist(hl, l):
            person[RIGHT], person[LEFT] = person[LEFT], person[RIGHT]
            print("Swapped hands")

    for part, points in corrections.items():
        values = person[f"{part}_keypoints_2d"]
        for i, (x, y, *conf) in points.items():
            i = int(i)
            if not 0 <= i < len(values) // 3:
                sys.exit(f"{part} has no point {i}")
            values[i * 3:i * 3 + 3] = [x * sx, y * sy, conf[0] if conf else 0.9]


def main():
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_file():
        sys.exit(__doc__)
    image = Path(sys.argv[1])
    name = image.stem.removesuffix("_ref")
    env = load_env()
    base = env["COMFY_URL"].rstrip("/")
    out = ROOT / env["TEMP_DIR"] / name
    if not (out / "pose.json").is_file():
        sys.exit(f"{out / 'pose.json'} not found: run extract_pose.py first")

    frames = json.loads((out / "pose.json").read_text(encoding="utf-8"))
    corrections = json.loads((ROOT / env["CORRECTIONS"]).read_text(encoding="utf-8")).get(name, {})
    # overlay.png has the original image's size; a PNG stores it in bytes 16-24
    width, height = struct.unpack(">II", (out / "overlay.png").read_bytes()[16:24])
    frame = frames[0]
    fix(frame["people"][0], corrections, frame["canvas_width"] / width, frame["canvas_height"] / height)
    text = json.dumps(frames)
    (out / "pose_fixed.json").write_text(text, encoding="utf-8")

    workflow = json.loads((ROOT / env["WORKFLOW_DRAW"]).read_text(encoding="utf-8"))
    ids = {n["class_type"]: i for i, n in workflow.items()}
    workflow[ids["huchenlei.LoadOpenposeJSON"]]["inputs"]["json_str"] = text
    save, draw = ids["SaveImage"], ids["SDPoseDrawKeypoints"]
    # Preview instead of save: the result is copied to temp/, no need for another copy in ComfyUI's output
    workflow[save] = {"class_type": "PreviewImage", "inputs": {"images": [draw, 0]}}
    workflow["image"] = {"class_type": "LoadImage",
                         "inputs": {"image": upload(base, image, f"img2blender_{image.name}")}}
    add_overlay(workflow, "image", draw)
    run(base, workflow, {save: out / "pose_fixed.png", "overlay_out": out / "overlay_fixed.png"})
    print(*(out / f for f in ("pose_fixed.json", "pose_fixed.png", "overlay_fixed.png")), sep="\n")


if __name__ == "__main__":
    main()
