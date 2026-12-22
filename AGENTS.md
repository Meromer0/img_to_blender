# img2Blender: match a base model to a reference image

Take one reference image of a character and modify the rigged base model in Blender to match it.
Early stage: the scripts so far copy the base model, measure, compare and extract poses; none changes the model yet. Update this file as steps get built and tested.

## Files

| What | Where |
|---|---|
| Reference images (input) | `refs/<name>_ref.jpg` (not committed) |
| Base model | `female_model.blend` (third-party, not committed), measured in `base_measures.json` |
| Character models (output) | `assets/models/<name>.blend` (not committed) |
| Working files: renders, comparisons, backups | `temp/<name>/` (not committed) |
| Blender MCP config | `.mcp.json` (not committed) |

## Base model

**Never commit or upload the model.** It was made by a third party and we assume we can't redistribute it. This covers
`female_model.blend`, the copies in `assets/models/` and any export (`.fbx`, `.glb`, `.obj`...). Don't use `git add -f` on them.

- Hierarchy: `Rigged Anime Female Base Mesh` (empty) > `armature` > `BaseMesh`. To move the whole model, move the empty.
- Origin at (0, 0, 0), on the floor between the feet. About 1.82 m tall, in T-pose.
- `BaseMesh`: about 33,000 vertices, weighted to the armature. Materials: `Skin`, `Teeth`, `Tongue`,
  `Sclera_Cornea`, `Iris`. No shape keys, no hair, no clothes.
- `armature`: 65 bones. Sides are `.l` / `.r`. The neck bone is spelled `kneck`. No facial bones.
- The Jiggle Physics add-on is installed, but the model doesn't use it.

## Process

1. **Read the image**: view `refs/<name>_ref.jpg` directly. List the features, and mark each one as *visible*,
   *estimated* (hidden by clothes, foreshortened, or in depth) or *unknown* (outside the picture).
2. **Agree on the values**: show the list to the user before changing the model. Ask about estimated features that
   matter; leave unknown ones at the base model's value.
3. **Apply**: before the first change, run `python scripts/new_model.py refs/<name>_ref.jpg`. It copies the base model
   to `assets/models/<name>.blend` and refuses to overwrite an existing copy. Open the copy in Blender and check that it's
   the open file before editing. Never work on `female_model.blend` itself unless the user asks for it.
4. **Verify**: render from the image's angle and compare side by side, then check the front, side and back
   views. Iterate.

## Features, in order

1. **Body proportions**: limb, torso and head size, shoulder and hip width.
2. **Face**: eye, nose, mouth and jaw shape. Needs shape keys or mesh edits, since there are no facial bones.
3. **Colors**: skin and iris materials.
4. **Hair, outfit and accessories**: new geometry.

Finish and verify one before starting the next: hair and clothes have to fit the final body.

## Reading a reference image

- Compare proportions as ratios to the leg length (hip to knee to ankle), not pixels: images have different sizes and crops.
- Measure a limb where it is closest to parallel to the picture. A foreshortened limb only gives a minimum length.
- Compare left and right: the less foreshortened side is the better measurement.
- Don't take clothes for body: puffed sleeves, skirts, wide trousers and heels change the outline and the height.
- Don't copy the picture's pose into the proportions. The model stays in its rest pose.
- Left and right are the character's, not the viewer's.
- Keep the body symmetric unless the character's design is asymmetric. Outfits often are.

## Measures table

The pipeline is for any female character, so every character fills in the same rows. All comparisons use ratios to the leg length
(hip to knee to ankle).

| What | File | When |
|---|---|---|
| Base model | `base_measures.json` | Once. Redo only if `female_model.blend` changes (command in `scripts/measure_model.py`) |
| Image | `temp/<name>/measures.json` | Once per character, by reading the image. In pixels, with a status and a note |
| Edited copy | not saved | After each change: run `scripts/measure_model.py` inside Blender and compare with the target |

1. Run the pose extraction and fix it (next section): the bone lengths come from it, and the comparison fails without it.
2. Zoom into the image with a pixel grid and measure widths perpendicular to each limb. The row names are the keys of
   `base_measures.json`; the format is in `scripts/compare_measures.py`. Use `null` for what can't be seen.
3. `python scripts/compare_measures.py refs/<name>_ref.jpg` prints base, target, change and warnings.
4. Show it to the user before changing the model.

Body mass and clipping:
- Depth follows width by default, so a wider limb also gets thicker. Override a `*_d` row if the character needs it.
- Fix target warnings (thighs overlapping, hips too narrow, chest into the arms) before applying. They only check ratios:
  after applying, also pose the model (arms down, legs bent) and look for clipping.
- Blend changes between neighboring sections; don't scale one ring of the body on its own.
- The model's ankle joint is very low (about 5 cm from the floor), so its shin looks long next to an image's. Don't take
  a small thigh/shin difference as a feature of the character.

## Pose extraction

Required for the measures table: SDPose gives the joints, and with them the bone lengths. Also go back to it when a
body part feels wrong. Everything else (widths, face, colors, clothes) is read directly from the image. ComfyUI must be
running at `COMFY_URL` (in `.env`).

`python scripts/extract_pose.py refs/<name>_ref.jpg` writes to `temp/<name>/`:
- `overlay.png`: the pose over the image, at the image's original size. Look at it first.
- `pose.png`: the detected pose alone.
- `pose.json`: OpenPose keypoints as x, y, confidence, in `pose.png` coordinates (longer side 512 px, not the
  original image size).

If points are wrong, write the right ones in `temp/corrections.json` and run
`python scripts/fix_pose.py refs/<name>_ref.jpg`. It writes `pose_fixed.json`, `pose_fixed.png` and
`overlay_fixed.png`, and never modifies `pose.json`, so it can be re-run. Format (details in the script):

`{"<name>": {"hand_right": {"8": [x, y], "16": [x, y, 0.5]}}}`

- Coordinates are pixels of the original image (= `overlay.png`). Zoom in to measure small parts such as hands.
- Parts: `pose`, `foot`, `face`, `hand_right`, `hand_left`. Sides are the character's: the script swaps the hands
  first if SDPose named them by screen side.
- Confidence defaults to 0.9. Use 0.5 for hidden points placed by guess.
- Hand points: 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky (tip last). Check the finger
  order too: SDPose can reverse it.

Always compare the pose with the image before trusting it. A joint measured from the outline can override it in `measures.json`. Points with confidence below 0.25,
hidden by clothes or outside the picture are guesses, and left/right can be swapped. It gives joint positions only,
not body width or face shape.

## Shared skeleton: from the image to the model

The character and the model both have a human skeleton. Use it as the common reference: compare the same segment in
both, joint to joint, before looking at outlines. Pose points are OpenPose 18; every model joint is the *head* of its bone.

| Joint | Pose point (R / L) | Model bone |
|---|---|---|
| Shoulder | 2 / 5 | `upperarm.r` / `.l` |
| Elbow | 3 / 6 | `forearm.r` / `.l` |
| Wrist | 4 / 7 | `hand.r` / `.l` |
| Hip | 8 / 11 | `thigh.r` / `.l` |
| Knee | 9 / 12 | `shin.r` / `.l` |
| Ankle | 10 / 13 | `foot.r` / `.l` |

- Pose point 1 (neck) is about the midpoint of the shoulders, not the `kneck` bone. For torso length, use shoulder midpoint to
  hip midpoint in both.
- Compare ratios to the same segment (e.g. hip to ankle), since pixels and meters don't share a scale.
- Lengths come from the skeleton, widths and volumes from the outline.
- Shoulder and hip widths shrink in the image when the body is turned: correct for that before narrowing the model.

## Working in Blender

- Blender must be open with the MCP add-on enabled. Inspect the scene before changing it.
- Check which file is open and whether it has unsaved changes before editing. Don't save unless the user asks.
- Keep the topology, bone names and skin weights usable: check that the mesh still deforms well after a change.
- Character-specific values are data, not constants inside a generic script.

## Git

The remote is `https://github.com/Meromer0/img_to_blender.git`. Don't delete files without asking: the models, `refs/` and
`temp/` aren't in git, so they can't be recovered from it.
