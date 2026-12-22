# img2Blender

A pipeline that takes a reference image of a character and modifies a base 3D model in Blender to match it.

> **This is an AI-built project.** The code is written with Claude Code (Anthropic). Nothing here is a
> new model or a new tool: it is glue code that chains existing tools together.

> **Status: early.** This repository started as `gif_to_blender` (sprite animations to skeletal animation) and is
> being repurposed. Extracting, measuring and comparing work; applying the changes to the model isn't implemented yet.

## Why

The goal is to go from one picture of a character to an editable 3D version of it: the same rigged base model,
reshaped to the character's features, not a new mesh generated from scratch. Keeping the base model means the
topology, the rig and the skin weights stay usable.

The hard part is that a single image shows one side, in one pose, in one art style:

- **Pose hides proportions**: a bent or foreshortened limb looks shorter than it is, so lengths can't be read straight off the picture.
- **Clothes hide the body**: skirts, sleeves and boots cover the outline that would be measured.
- **Images can be cropped**: what isn't in the picture has to stay at the base model's value.
- **There is no back or side view**: depth has to be estimated, or corrected by hand.

## Pipeline

1. **Extract the pose**: `python scripts/extract_pose.py refs/<name>_ref.jpg` detects the joints, which give the bone lengths. Wrong points are corrected as data and redrawn with `python scripts/fix_pose.py refs/<name>_ref.jpg`.
2. **Measure the image**: Claude Code reads the body widths from the picture into `temp/<name>/measures.json`, marking each one as visible, estimated or unknown.
3. **Compare**: `python scripts/compare_measures.py refs/<name>_ref.jpg` prints the character next to the base model and warns about proportions that would make the mesh clip. Values are reviewed here, before touching the model.
4. **Apply** (not implemented yet): `python scripts/new_model.py refs/<name>_ref.jpg` copies the base model to `assets/models/<name>.blend`. The copy is then modified in Blender; the original `.blend` is never overwritten.
5. **Verify** (not implemented yet): measure and render the result, and compare it with the reference image.

Only body proportions are covered so far.

Features to extract, in the intended order:

| Feature | What it changes in the model |
|---|---|
| Body proportions | Limb, torso and head size, shoulder and hip width |
| Face | Eye, nose, mouth and jaw shape |
| Colors | Skin and iris materials |
| Hair, outfit and accessories | New geometry: the base model has none |

## Base model

> **Not included.** The base model was made by a third party, so neither it nor the character models derived from it
> are in this repository, and the [LICENSE](LICENSE) doesn't cover them. Get your own copy under its author's terms
> and save it as `female_model.blend` in the project root.

`female_model.blend` contains:

- `BaseMesh`: about 33,000 vertices, with skin, teeth, tongue, sclera/cornea and iris materials. It has no shape keys.
- `armature`: 65 bones, including fingers, toes and breasts. There are no facial bones.

`base_measures.json` holds the measurements of that model, as ratios to its leg length. If yours is different, measure it
again:

```
blender --background female_model.blend --python scripts/measure_model.py
```

The script expects the same object names (`BaseMesh`, `armature`) and bone names (`upperarm.r`, `thigh.l`, `kneck`...),
in T-pose and facing -Y.

## Tools it relies on

| Tool | Role |
|---|---|
| [Blender](https://www.blender.org/) | Holds the base model and applies the changes |
| [Blender MCP](https://projects.blender.org/lab/blender_mcp) | Lets Claude Code drive Blender |
| [Claude Code](https://claude.com/claude-code) | Writes the scripts, reads the reference images and reviews the results |
| [ComfyUI](https://github.com/comfyanonymous/ComfyUI) + SDPose | Detects the joint positions in the reference image |

## Setup

- The base model, saved as `female_model.blend` in the project root (not included, see [Base model](#base-model)).
- Blender (the base model has been opened with 5.2 LTS).
- Blender MCP, with its add-on enabled in Blender, and a `.mcp.json` in the project root (not committed, because the
  path is different on each computer). On Windows:

  ```json
  {
    "mcpServers": {
      "blender": {
        "command": "C:\\path\\to\\blender-mcp\\.venv\\Scripts\\python.exe",
        "args": ["-m", "blmcp"]
      }
    }
  }
  ```

  Use `python.exe` rather than `blender-mcp.exe`, which stops working if its folder is moved.
- Reference images in `refs/`, named `<name>_ref.jpg` (not committed: bring your own).
- Python 3.9 or later (standard library only; `measure_model.py` uses Blender's bundled Python).
- ComfyUI running with the SDPose model and nodes, and a `.env` copied from `.env.example` with your ComfyUI address and
  output folder.

The full process that Claude Code follows is in [AGENTS.md](AGENTS.md).
