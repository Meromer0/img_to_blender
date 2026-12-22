"""Detect the pose in a reference image with SDPose (ComfyUI).

Usage: python scripts/extract_pose.py refs/<name>_ref.jpg
Writes to temp/<name>/: pose.json (keypoints), pose.png (drawn pose) and
overlay.png (pose over the image, at the image's original size).
"""
import json
import shutil
import sys
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = 300  # seconds; the first run loads the model


def load_env():
    lines = (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines()
    pairs = (l.split("=", 1) for l in lines if "=" in l and not l.lstrip().startswith("#"))
    return {k.strip(): v.strip() for k, v in pairs}


def request(url, data=None, content_type="application/json"):
    req = urllib.request.Request(url, data, {"Content-Type": content_type} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        sys.exit(f"ComfyUI error {e.code}: {e.read().decode(errors='replace')}")
    except urllib.error.URLError as e:
        sys.exit(f"Can't reach ComfyUI at {url}: {e.reason}")


def upload(base, image, name):
    b = uuid.uuid4().hex
    body = (
        f'--{b}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
        f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + image.read_bytes() + f"\r\n--{b}--\r\n".encode()
    return json.loads(request(f"{base}/upload/image", body, f"multipart/form-data; boundary={b}"))["name"]


def add_overlay(workflow, image_node, draw_node):
    """Blend the pose over the original; ImageBlend scales image2 to the size of image1."""
    workflow["overlay"] = {"class_type": "ImageBlend", "inputs": {
        "image1": [image_node, 0], "image2": [draw_node, 0], "blend_factor": 0.5, "blend_mode": "normal"}}
    workflow["overlay_out"] = {"class_type": "PreviewImage", "inputs": {"images": ["overlay", 0]}}


def run(base, workflow, images):
    """Run a workflow and save the first image of each node in images = {node id: output path}."""
    job = json.loads(request(f"{base}/prompt", json.dumps({"prompt": workflow}).encode()))["prompt_id"]
    deadline = time.time() + TIMEOUT
    while not (entry := json.loads(request(f"{base}/history/{job}")).get(job)):
        if time.time() > deadline:
            sys.exit(f"Timed out after {TIMEOUT} s")
        time.sleep(1)
    if entry["status"]["status_str"] != "success":
        sys.exit(f"Workflow failed: {json.dumps(entry['status'], indent=1)}")
    for node, path in images.items():
        drawn = entry["outputs"][node]["images"][0]
        path.write_bytes(request(f"{base}/view?{urllib.parse.urlencode(drawn)}"))


def main():
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_file():
        sys.exit(__doc__)
    image = Path(sys.argv[1])
    name = image.stem.removesuffix("_ref")
    env = load_env()
    base = env["COMFY_URL"].rstrip("/")
    out = ROOT / env["TEMP_DIR"] / name
    out.mkdir(parents=True, exist_ok=True)

    workflow = json.loads((ROOT / env["WORKFLOW_EXTRACT"]).read_text(encoding="utf-8"))
    nodes = {n["class_type"]: n["inputs"] for n in workflow.values()}
    nodes["LoadImage"]["image"] = upload(base, image, f"img2blender_{image.name}")
    ids = {n["class_type"]: i for i, n in workflow.items()}
    add_overlay(workflow, ids["LoadImage"], ids["SDPoseDrawKeypoints"])
    # Unique prefix: ComfyUI skips cached nodes, so the same prefix wouldn't write a new JSON
    prefix = f"{name}_{uuid.uuid4().hex[:8]}"
    nodes["SavePoseKpsAsJsonFile"]["filename_prefix"] = f"{env['COMFY_SUBFOLDER']}/{prefix}"

    run(base, workflow, {ids["PreviewImage"]: out / "pose.png", "overlay_out": out / "overlay.png"})
    saved = list((Path(env["COMFY_OUTPUT_DIR"]) / env["COMFY_SUBFOLDER"]).glob(f"{prefix}*.json"))
    if not saved:
        sys.exit(f"No {prefix}*.json in COMFY_OUTPUT_DIR: check that path in .env")
    shutil.copyfile(saved[0], out / "pose.json")
    print(*(out / f for f in ("pose.json", "pose.png", "overlay.png")), sep="\n")


if __name__ == "__main__":
    main()
