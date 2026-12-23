# img2Blender

A pipeline that takes a reference image of a character and modifies a base 3D model in Blender to match it.

> **This is an AI-built project.** The code is written with Claude Code (Anthropic). Nothing here is a
> new model or a new tool: it is glue code that chains existing tools together.

> **Status: early.** This repository started as `gif_to_blender` (sprite animations to skeletal animation) and is
> being repurposed. Body proportions work from image to model, and the skin color is set by hand;
> basic face shape and eye color work too, and hair built from a list of locks, clothes built around the body, and the pose of the image.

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

Six steps, each one finished, checked against the image and approved by the user before the next. `python scripts/new_model.py refs/<name>_ref.jpg` first copies the base
model to `assets/models/<name>.blend`; the original `.blend` is never overwritten. The values of each character live in
`temp/<name>/`, not in the scripts.

| Step | What it changes in the model | Script | Values |
|---|---|---|---|
| 1. Body proportions and skin color | Limb, torso and head size, shoulder and hip width; skin material (by hand) | `apply_measures.py` | `measures.json` |
| 2. Face and eyes | Nose, mouth, chin, eye size and color, smile, lips, brows, lashes and mole, in a separate shape key | `apply_face.py` | `face.json` |
| 3. Hair and head accessories | New geometry that follows the head bone: hair, and optionally a headband and a blindfold | `apply_hair.py` | `hair.json` |
| 4. Clothes and accessories | New geometry that follows the armature, built in groups. Lace, patterns and trims are painted as textures. High heels also tilt the feet and raise the model | `apply_clothes.py` | `clothes.json` |
| 5. Pose | The armature's pose, matched to the image: limb directions from the detected joints, turns of the body, head and feet by eye. The rest pose stays a T-pose | `apply_pose.py` | `stance.json` |
| 6. Details (optional) | Finer versions of parts that were kept simple. So far: fingers and wrists like the image, wind and folds in the cloth, stitches as sewn thread, fine hair strands, lash flicks, hanging earrings, breasts held together by the dress, iris detail and navel | `apply_face.py`, `apply_hair.py`, `apply_clothes.py`, `apply_pose.py` | The same files |

The `apply_*.py` scripts save the copy, so close it in Blender first. They all run the same way:

```
blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/apply_measures.py -- refs/<name>_ref.jpg
```

**Measuring the image (step 1)**
- `python scripts/extract_pose.py refs/<name>_ref.jpg` detects the joints, which give the bone lengths. Wrong points are corrected as data and redrawn with `python scripts/fix_pose.py refs/<name>_ref.jpg`.
- Claude Code reads the body widths from the picture into `temp/<name>/measures.json`, marking each one as visible, estimated or unknown.
- `python scripts/compare_measures.py refs/<name>_ref.jpg` prints the character next to the base model and warns about proportions that would make the mesh clip. Values are reviewed here, before touching the model.
- `apply_measures.py` then reshapes the mesh and the armature together. It also attaches the eyes, teeth and tongue to the head bone: they have no weights in the base model and would stay behind. The original shape is kept inside the copy, so it can be run again after changing the measures, but a new run discards other edits to the vertices or bones.

**Checking each step**
- `apply_measures.py` prints the base, target and result of each measure and marks the ones off by more than 3%. The hip outline is only approximate, because it mostly comes from the thighs. The ribcage and the breasts are separate measures, so one can change without the other.
- `scripts/render_check.py` renders the front, side and back next to the reference image into `temp/<name>/`, with the body covered in a flat color until the character has clothes.
- Every step has its own outline script. `scripts/compare_body.py`, used in step 1, compares the model's widths and joint heights with the image, as fractions of the total height, and draws the model's outline over the image, with the arms and legs on top in their own colors. A circle drawn over a breast in the image (`breasts`) checks its size and height too, as if it were a sphere. It reads the image's edges from `temp/<name>/outline.json`, not from the values the model was built with, so it also catches mistakes in those. If that file says how the character stands (`pose`), the model is turned the same way for the comparison.
- `scripts/compare_face.py`, used in step 2, compares the eyes, irises, eyebrows, nose, mouth, ears and the edge of the face with the image, with the model's head turned the same way, and draws the model's lines over the image. It reads the image's lines from `temp/<name>/face_outline.json`.
- `scripts/compare_hair.py` (step 3) and `scripts/compare_clothes.py` (step 4) compare the shape of the hair and of each garment with the image: their edges, and how much of the two shapes overlaps. They read the image's lines from `hair_outline.json` and `clothes_outline.json`, in `temp/<name>/`.
- `scripts/compare_pose.py` (step 5) runs the four scripts above on the finished character, and draws all their lines in one image.
- `scripts/clip_test.py` poses the model and counts the faces that go through each other.

`utility_remove_background.json` is a ComfyUI workflow that removes the background of a reference image, for when it gets in
the way. It needs the RMBG nodes, and isn't connected to a script yet.

## Base model

> **Not included.** The base model was made by a third party, so neither it nor the character models derived from it
> are in this repository, and the [LICENSE](LICENSE) doesn't cover them. Get your own copy under its author's terms
> and save it as `female_model.blend` in the project root.

`female_model.blend` contains:

- `BaseMesh`: about 33,000 vertices, with skin, teeth, tongue, sclera/cornea and iris materials. It has no shape keys. The eyes,
  teeth and tongue have no weights.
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
- Python 3.9 or later (standard library only; `measure_model.py`, `apply_measures.py`, `apply_face.py`, `apply_hair.py`, `apply_clothes.py`, `apply_pose.py`, `render_check.py`, `compare_body.py`, `compare_face.py`, `compare_hair.py`, `compare_clothes.py`, `compare_pose.py` and `clip_test.py` use Blender's bundled Python).
- ComfyUI running with the SDPose model and nodes, and a `.env` copied from `.env.example` with your ComfyUI address and
  output folder.

The full process that Claude Code follows is in [AGENTS.md](AGENTS.md).
