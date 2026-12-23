# img2Blender: match a base model to a reference image

Take one reference image of a character and modify the rigged base model in Blender to match it.
Early stage: the scripts extract the pose, measure, compare and apply the body proportions, render
a check image and test for clipping. The skin color is set by hand. `apply_face.py`
does the face and eye color. `apply_hair.py` builds the hair and head
accessories, `apply_clothes.py` the clothes, and `apply_pose.py` the pose. Step 6 adds options to
those last two. Update this file as steps get built and tested.

## Files

| What | Where |
|---|---|
| Reference images (input) | `refs/<name>_ref.jpg` (not committed) |
| Base model | `female_model.blend` (third-party, not committed), measured in `base_measures.json` |
| Character models (output) | `assets/models/<name>.blend` (not committed) |
| Working files: values, results, renders, comparisons, backups | `temp/<name>/` (not committed) |
| ComfyUI workflows | `utility_*.json`. `utility_remove_background.json` removes the background of a reference image (see "Reading a reference image") |
| Blender MCP config | `.mcp.json` (not committed) |

## Base model

**Never commit or upload the model.** It was made by a third party and we assume we can't redistribute it. This covers
`female_model.blend`, the copies in `assets/models/` and any export (`.fbx`, `.glb`, `.obj`...). Don't use `git add -f` on them.

- Hierarchy: `Rigged Anime Female Base Mesh` (empty) > `armature` > `BaseMesh`. To move the whole model, move the empty.
- Origin at (0, 0, 0), on the floor between the feet. About 1.82 m tall, in T-pose.
- `BaseMesh`: about 33,000 vertices, weighted to the armature. Materials: `Skin`, `Teeth`, `Tongue`,
  `Sclera_Cornea`, `Iris`. No shape keys, no hair, no clothes.
- The eyes, teeth and tongue have no weights in the base model, so they don't follow the armature.
  `apply_measures.py` attaches them to the `head` bone in the character's copy.
- `armature`: 65 bones. Sides are `.l` / `.r`. The neck bone is spelled `kneck`. No facial bones.
- The Jiggle Physics add-on is installed, but the model doesn't use it.

## Process for each step

- **Read the image**: view `refs/<name>_ref.jpg` directly. List the features, and mark each one as *visible*,
  *estimated* (hidden by clothes, foreshortened, or in depth) or *unknown* (outside the picture).
- **Agree on the values**: show the list to the user before changing the model. Ask about estimated features that
  matter; leave unknown ones at the base model's value. **When information is missing** (e.g. the back of the outfit),
  ask the user for another reference first. If there isn't one, make a simple version that matches what's visible.
- **Apply**: before the first change, run `python scripts/new_model.py refs/<name>_ref.jpg`. It copies the base model
  to `assets/models/<name>.blend` and refuses to overwrite an existing copy. Open the copy in Blender and check that it's
  the open file before editing. Never work on `female_model.blend` itself unless the user asks for it.
  For body proportions, use `scripts/apply_measures.py` (see "Applying the proportions").
- **Verify**: check the body with measurements (`scripts/measure_model.py`) and leave the user an image of each step in
  `temp/<name>/<step>.png` (e.g. `step1_body`). **Until the model is dressed, only render and open it with the body
  covered**, using `scripts/render_check.py`:

  `blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/render_check.py -- refs/<name>_ref.jpg <step>`

  It shows the reference and the front, side and back, with everything but the head and hands in a flat dark color. It
  never saves the `.blend`. Creases inside the outline don't show, and the reference isn't at the same scale (its
  margins count). Once dressed, also compare from the image's angle. Iterate.
- **Each step image is the record of that step's final result.** If a step is redone, even after a later one was started
  (e.g. the user asks for other arms during step 6), render its image again with the new result, and without the details of
  later steps. Don't touch it otherwise: never render old step images from a model that's further along.
- **Every step needs the user's approval before the next one starts**, even if they asked for all the steps at once. Step 4 needs
  it once per group. See "Approval after each step".
- **No typed-in facts in the scripts**: what describes the base model is measured into `base_measures.json`, and what describes the
  character goes in its files in `temp/<name>/`. Only tolerances can be defaults, and a character's file can override them.

## The six steps

The README uses the same numbers: change both together.

1. **Body proportions and skin color**: limb, torso and head size, shoulder and hip width; `Skin` material.
2. **Face and eyes**: eye, nose, mouth and jaw shape, with a shape key, since there are no facial bones; lips and `Iris` color.
3. **Hair and head accessories**: new geometry.
4. **Clothes and accessories**: new geometry.
5. **Pose**: pose the armature like the image. Keep the rest pose as the T-pose: don't apply the pose to the mesh.
6. **Details (optional)**: only if the user wants more detail once the rest is done. Ask which parts, e.g. modeling the lace or
   trims that were painted as textures, or finer hair.

Finish and verify one before starting the next: hair and clothes have to fit the final body.

Rules for steps 3 and 4:
- **Keep details simple**: paint lace, patterns and trims as textures instead of modeling them. Once everything is done, offer
  step 6 to add detail.
- **Accessories can change the pose**: if one changes how the body stands (e.g. heels), build it for the changed position (feet
  tilted, model raised), and keep that position in the final pose. `apply_clothes.py` stores it in the armature's `standing`
  property; start every pose from it with `set_pose` in `clip_test.py`.
- Build step 4 in groups, and check each one before the next: dress, sleeves and gloves, legs.

## Tests for each step

In this order.

| Step | Measure | Look (body covered until dressed) | Clipping |
|---|---|---|---|
| 1. Body and skin color | **Required: `compare_body.py`, with every row it can check passing.** Table printed by `apply_measures.py`; `Skin` color against the image's lit skin | **Required: `step1_outline.png`**, the model's outline over the image. `step1_body.png`, with the side view for the bust and other depths | `clip_test.py` |
| 2. Face and eyes | **Required: `compare_face.py`**, with every row passing or shown to the user with the reason. Table printed by `apply_face.py`, against the agreed list; `Iris` color, visible through the cornea; repeat the step 1 measures: only `head_d` may change (it includes the nose) | **Required: `step2_face_outline.png`**, the lines of the face over the image. `step2_face.png`: head close-up, front, 3/4 and side | `clip_test.py`, plus skin against eyes, teeth and tongue, with the `face` shape key at 0 and at 1 (by hand: no script yet) |
| 3. Hair and head accessories | **Required: `compare_hair.py`**, with every row passing or shown to the user with the reason. Heights and widths printed by `apply_hair.py`, against the image | **Required: `step3_hair_outline.png`**, the line of the hair over the image. `step3_hair.png`: head close-up, with the back. Also from both sides, both 3/4 views and from above (by hand: no script yet): no bare scalp above or behind the ears or at the crown, which the outline can't see | `clip_test.py`, after every change of the hair, plus what `apply_hair.py` prints: skin and blindfold, all 0. Also look at the arms of the image's pose, e.g. a raised hand through long hair |
| 4. Clothes and accessories | **Required for every group: `compare_clothes.py`**, with every row passing or shown to the user with the reason. Heights and widths printed by `apply_clothes.py`, against the image's landmarks; body and hair meshes unchanged; no vertex without weights | **Required: `step4_clothes_outline.png`**, the line of the clothes over the image. `step4_<group>.png`, one per group. The last one isn't covered, so skin coming through shows. Also close-ups of the feet, armpits and slit (by hand: no script yet) | `clip_test.py`: lists every piece against the skin and the other pieces. Judge it with the image (see "Building the clothes") |
| 5. Pose | **Required: `compare_pose.py`**, which runs the four other outline scripts, with every row passing or shown to the user with the reason. Joint positions printed by `apply_pose.py`, against the pose points (within 3 cm on the first character); both feet level, lowest point at 0 | **Required: `step5_all_outline.png`**, the lines of the body, face, hair and clothes together. `step5_pose.png`: the front view is the image's angle. Also from both sides at 45 degrees (by hand: no script yet) | `clip_test.py`, which adds the saved pose as `final_pose`: hands and cuffs against the skirt should be 0 |
| 6. Details (optional) | Tables printed by the script that was run again; every other mesh unchanged | `step6_details.png`. Also close-ups of each detail, e.g. both hands and the skirt, from two angles (by hand: no script yet) | `clip_test.py`: compare every pose with the counts from before. In `final_pose`, hands and cuffs against the skirt still 0 |

`scripts/clip_test.py` poses the model (arms down, legs bent), counts faces that go through each other, and writes
`temp/<name>/clip_<pose>.png` with the body covered until it's dressed. It never saves the `.blend`:

`blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/clip_test.py -- refs/<name>_ref.jpg`

Compare with the base model, since some contact is normal behind a bent knee. Base result: 0 faces in the T-pose, 0 with
the arms down, 60 with the legs bent. Contact between faces less than 5 cm apart in the T-pose isn't counted.

### Compare with the image, not with our own values

The tables printed by the `apply_*.py` scripts only prove that the values were applied, not that they were right. Compare every step
with the image. **Every step has its own outline script, and isn't finished without running it and showing its image:**

| Step | Script | Reads from `temp/<name>/` | Image | Lines |
|---|---|---|---|---|
| 1. Body | `compare_body.py` | `outline.json` | `step1_outline.png` | body magenta, arms blue, legs green |
| 2. Face | `compare_face.py` | `face_outline.json` | `step2_face_outline.png` | one color per feature |
| 3. Hair | `compare_hair.py` | `hair_outline.json` | `step3_hair_outline.png` | hair cyan |
| 4. Clothes | `compare_clothes.py` | `clothes_outline.json` | `step4_clothes_outline.png` | clothes yellow |
| 5. Pose | `compare_pose.py`: runs the other four | all of them | `step5_all_outline.png`, plus one from each script | all of them, together |

All of them run like this one. The next points are about the body:

`blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/compare_body.py -- refs/<name>_ref.jpg <step>`

- It reads `temp/<name>/outline.json` (format in its docstring), never `measures.json`. Write that file before the measures table,
  because `compare_measures.py` takes its second scale from it.
- It compares widths and joint heights as fractions of the total height, writes `<step>_outline.png` with the model's outline over the
  image, never saves the `.blend`, and exits with an error if a row fails.
- The arms and legs are drawn over the body in their own colors, so a hand on the face or the hip can be checked. They're always on top,
  even if the limb is really behind (e.g. a hand behind the head).
- **Give it `breasts`** in both steps: the circle that fits the breast that shows best, as a sphere sitting on the ribs. **Assume both breasts are the same size**: measure
  only the most visible one, and use it for the other, even if that one looks smaller because it's hidden or turned away. **Fit the circle to the lines on the skin**
  (the curve on the chest, the edge near the armpit), not to the edge of the clothes: a bikini or a neckline covers only part of the breast. It checks `breast_w`,
  `breast_h` and their height; half-depth width is 1.73 times the radius. The depth it prints is a guess: judge it from the side. If an arm hides one edge
  of the bust, leave out that width row and use the sphere.
- **A failed row stops the work**: fix it, or show it to the user with the reason. Don't loosen a limit to make it pass.
- **Give `outline.json` a `pose`** (rows of `stance.json`): in step 1 the check turns the hips, chest and head like the image, and the
  limbs follow the pose points, only for the comparison. Without it, a turned body fails rows that are right (a bust read -27%, really
  -5%), and fixing those ruins the body. Read the angles from the image first; never adjust them to make a row pass.
- Known differences in step 1: the body is compared with a dressed image, and the pose is only a rough one (or the T-pose with
  its arms lowered, without a `pose`), so foreshortened limbs change the thighs and knee height. Say which rows this affects. In step 5
  there's no such excuse, and the rows that waited for the hair and the clothes are checked for the first time: if one fails, the fix may
  be in an earlier step.
- It doesn't check colors, the face or the depth. Compare the skin with the image in light and in shadow. The face has its own check, next.

### Compare the face with the image

In step 2, after every run of `apply_face.py`:

`blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/compare_face.py -- refs/<name>_ref.jpg step2`

- It compares the eyes, irises, brows, nose, mouth, ears and the edge of the cheeks and chin, as fractions of the head height. It writes
  `step2_face_outline.png`: the image, the image with the model's lines, and the model turned like the image with the image's lines in white.
- Write `temp/<name>/face_outline.json` first (format in its docstring), from a close-up of the image with a pixel grid. Don't use SDPose's face
  points: on a drawn face the chin and the eyes come out wrong. Leave out what hair or a hand hides: the face is symmetric.
- **Use the same head angles as the `pose` of `outline.json`**, and don't adjust them to make a row pass.
- Work in three passes:
  1. **Outline**: correct the face with the check at that angle.
  2. **Angles**: run the check again on a copy outside the project, with the same angle and small variations (`turn`, `tilt` and `nod`, 3 or 4 degrees
     each way). A row that fails at all of them is a real difference in the shape; one that comes and goes is only the angle.
  3. **Does it look like a human?** The outline is a guide, and this pass wins over it. Look at the front, 3/4 and side views next to the face with the
     key at 0: the eyes sit in the head, the far lid doesn't push past the temple, and there's no rim around the eyes or fold beside the mouth.
     Rows that fail because of this pass are fine: tell the user which ones.
- A drawing doesn't follow perspective, so some rows may not pass (usually the nose sideways, or very big eyes). Don't deform the face for
  them: show them to the user with the reason. It can't show depth: judge the nose and the cheeks from the side.

### Compare the hair and the clothes with the image

After every run of `apply_hair.py` (step 3) or of a group of `apply_clothes.py` (step 4), with `compare_hair.py` or `compare_clothes.py`:

- Trace the image first, in `hair_outline.json` or `clothes_outline.json` (format in the docstring of `compare_hair.py`): closed lines around what
  can be seen of the hair, or of each garment. Put what covers them and isn't built yet (e.g. a staff) in `hidden`.
- They compare the four edges and the overlap of the two shapes. **The overlap matters most**: thin, separate locks passed the four edges with an
  overlap of 48%.
- The hair is matched by the face, and the clothes by the shoulders, so a rough pose affects the clothes more. Say which rows it affects.
- As with the face, try small angle variations before blaming the shape, and then check that it makes sense in 3D from the side and the back.

### Approval after each step

1. Run **all** the step's tests from the table, and again after the last change. Steps 1 to 5 aren't finished without their outline image.
2. Look at the step image next to the reference (in steps 1 and 5, also the overlay). Describe the model's shape in a few words, then
   the image's, and compare them.
3. Show the user the step image (and the overlay, if there is one), the rows that failed or couldn't be checked, and **the three worst differences from the
   image, even if everything passed**. "Looks right" isn't a result.
4. Wait for the answer. Write what they accepted in `results.md`.

### Results

Write each character's results in `temp/<name>/results.md`: status of the six steps, values that matter, test results, what the
user accepted and what was simplified. Read it before continuing a character. Don't name characters in this file, the README,
the scripts or commit messages: they're often copyrighted, and the repository is public.

## Reading a reference image

- If the background gets in the way (busy, or close in color to the character), remove it first with
  `utility_remove_background.json` in ComfyUI. Put the image in node 110 (`LoadImage`). It gives two versions to choose from,
  RMBG-2.0 (node 108) and BiRefNet (node 111), each with its mask. No script runs it yet. Never overwrite the original in `refs/`.
- Compare proportions as ratios to the leg length (hip to knee to ankle), not pixels: images have different sizes and crops.
- Measure a limb where it is closest to parallel to the picture. A foreshortened limb only gives a minimum length.
- Compare left and right: the less foreshortened side is the better measurement.
- Don't take clothes for body: puffed sleeves, skirts, wide trousers and heels change the outline and the height.
- Don't copy the picture's pose into the proportions. The model stays in its rest pose until step 5.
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
4. **Solve the scale warnings first.** They compare the raw readings with the total height. If many rows are off the same way, or most
   lengths grow or shrink together, the leg is the wrong scale: set `"scale": "sole"` in `outline.json` to measure from the hip to
   the sole (with `heel` for heels), and choose every `change` again, because they win over the pixels.
   **A foot that points to the viewer hangs far below the ankle in the picture and isn't leg**: then `sole` is the ankle point plus the
   model's own ankle height (heels included), not the lowest pixel. With the lowest pixel the legs came out 8% too long, and
   the outline check passed because it uses the same `sole`. Check each segment too (shin against head height).
5. Show it to the user before changing the model.

Body mass and clipping:
- Depth follows width by default, so a wider limb also gets thicker. Override a `*_d` row if the character needs it.
- Fix target warnings (thighs overlapping, hips too narrow, chest into the arms) before applying. They only check ratios:
  after applying, also run `scripts/clip_test.py` (see "Tests for each step").
- **Ribcage and breasts are separate**: `underbust_w` / `underbust_d` are the ribcage right below the breasts, `breast_out` is how far the
  breasts stand out from it (the cup), `breast_w` the width of one breast, and `breast_h` its height from the fold up. `bust_w` is only the front outline at their height. Never use `bust_w` to make a character bustier: the back grows too. In the front view `breast_out` can't be measured: estimate it from the sphere (`breasts` in `outline.json`), and
  let the user judge it from the side. The base model's is small (2 cm), so its changes are big percentages.
- If `torso_length` changes, read `bust_height` and `waist_height` from the image too, or they stay at the base model's height.
- `high_hip_w` is halfway between the waist and the hip joints: raise it if the hips flare right below the waist.
- **The bare body has to look right on its own.** Never shape it after folded or loose cloth, and never accept a dent or a bump because
  the clothes will cover it. Where clothes hide the body, estimate a smooth, natural curve between the parts that show, and mark the row in
  `outline.json` with `"clothes": true`: it's compared in step 5, once the model is dressed.
- `breast_h` lifts the upper half and leaves the fold where it is. Without it, big `breast_out` changes look pointy and flat on top.
  Tested up to +20%, with a round top and underside. An older version made a shelf on top that the numbers didn't show: check the side view.
- Fuller breasts work well (tested up to +150%). Smaller ones flatten in the middle first, so `breast_w` misses its target.
- Blend changes between neighboring sections; don't scale one ring of the body on its own.
- The model's ankle joint is very low (about 5 cm from the floor), so its shin looks long next to an image's. Don't take
  a small thigh/shin difference as a feature of the character.

## Applying the proportions

`scripts/apply_measures.py` reshapes the mesh and the armature together to the targets of `compare_measures.py`. Run it
after the user agrees on the table, with the copy closed in Blender (use the full path if `blender` isn't in PATH):

`blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/apply_measures.py -- refs/<name>_ref.jpg`

- **It saves the copy**, and refuses any file other than `assets/models/<name>.blend`. If the copy was open in Blender,
  reload it afterwards: saving the old session would undo the result.
- It attaches every vertex without weights (the eyes, teeth and tongue) to the `head` bone with weight 1, so they move and
  scale with the head. The other weights don't change.
- The ratios stay relative to the base model's leg, so `thigh_length` and `shin_length` can both shrink to shorten the legs. The body
  moves down with them: lower the heights in `clothes.json` and the earrings in `hair.json` by the same amount.
- To change a proportion, edit `measures.json` and run it again. The original shape is stored in the copy (`base_shape` in
  the mesh, `base_bones` in the armature), and each run starts from it. **A new run discards any other edit to the
  vertices or bones**, so finish the proportions before the face.
- It stops if the mesh has shape keys, and doesn't save if the result folds over itself. The outline check can't see that: look at the
  side view too.
- **Crease alarms**: it saves, but prints an `ALARM` for every place, anywhere on the body, where the skin bends over 15 degrees more than in
  the base model. It can be a dent (like in the hips) or a fold that belongs there (between and under full breasts, a heavier body).
  For each one, look at it up close with the body covered, from the front and the side. Fix it if it's a flaw; if you keep it, tell the
  user where it is and why, and let them judge. The hint in brackets isn't a verdict: "natural fold" is never a reason to skip looking.
  No alarms doesn't mean no dents: wide, shallow ones don't trigger it.
- It prints base, target and result, marks rows off by more than 3%, and counts vertices that crossed to the other side of
  the body (should be 0). To check the saved file, run `measure_model.py` on it.
- `hips_height` isn't supported, and `hips_w` / `hips_d` only guide the pelvis, because the thighs make most of the hip
  outline. Expect those three to be marked: on the first character they ended at -15%, +4% and +9% from the target, and every other row
  within 1.5%.

## Applying the face

Step 2. Write the agreed values in `temp/<name>/face.json` (rows in the script's docstring), close the copy in
Blender and run:

`blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/apply_face.py -- refs/<name>_ref.jpg`

- **It saves the copy.** The shape goes into a shape key called `face`, so it can be run again or switched off. It warps the
  space around the face, so eyes, teeth and skin move together, and it stops if a body vertex would move.
- `apply_measures.py` refuses a mesh with shape keys: to change the proportions, remove the shape keys first (with the
  mesh going back to `Basis`), then run both again.
- `eye_w`, `eye_h` and `smile` shape visible eyes and the mouth. Compare the eye with the image as a fraction of the head height.
- The base face is already soft and young. Big changes of `nose_size`, `smile`, `eye_h` or `chin_w` pinch the nose, hollow the
  cheeks and stretch the lower lids, which looks older: keep them small, compare with the key at 0, and add `soft`.
- Big eyes pop out of the head: at `eye_h` 0.64, `eye_w` 0.37 and `eye_out` 0.008 they had a rim like goggles. About 0.3, 0.18 and 0 still look natural.
- Compare the eye spacing too (middle of one iris to the other, over the head height): `eye_out` moves the eyes apart. Then the
  width of the jaw at the mouth: `jaw_w` tapers the whole lower face, mouth included (at -0.2 it starts to pinch below the ears).
  `chin_w` only narrows the chin, and past about -0.15 it dents the jaw.
- `brow_line` traces the visible brow and paints it on both sides.
- For a softer nose use `nose_bridge`, `nose_out` and `nostrils` instead of `nose_size`, which pinches it past about -0.15. Only its width,
  height and marks show in a front view: judge the depth from the side. For a natural profile stop at about -0.5, where the
  bridge starts to look scooped. For characters drawn with almost no bridge go down to -0.8 (`nose_out` -0.4), or -1 (-0.65) for
  almost only nostrils. `nostrils` at 0 keeps the real ones.
- A line beside the mouth or on the cheek is a flaw: look at the 3/4 and side views. Lower `soft` first, then `mouth_w` and `smile`.
- For visible eyes use `iris_size` (the upper lid should cover the top of the iris, or she looks startled) and `gaze`.
- Lips, mole, brows, lashes, navel and the detail of the iris are painted by nodes in the `Skin` material that read `base_shape`. They won't survive an export: bake
  them to a texture first.
- In the base model an opaque layer hides the irises. With an `iris` color, the script makes its center clear (`Cornea`)
  and adds a `Pupil`.
- The chin, nose and mouth positions are constants of the base model in the script: redo them if it changes.
- For the check image add `head` to `render_check.py`: `... -- refs/<name>_ref.jpg step2_face head`. Here the reference is
  at the model's scale.

## Building the hair and head accessories

Step 3. Write the values in `temp/<name>/hair.json` (format in the script's docstring), close the copy in Blender
and run:

`blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/apply_hair.py -- refs/<name>_ref.jpg`

- It builds `Hair`, `HairUnder` (darker layer below), `Headband` and `Blindfold` as separate objects, fully weighted to the
  head bone. Running it again replaces them. Run it again after changing the face or the proportions.
- **It saves the copy**, and prints how many faces go through the skin and the blindfold: all should be 0. It doesn't test the
  hair against the shoulders when the head turns.
- Long hair (`rows`): trace the locks from the image, and set the third value of each point from the depth you want (in front of the chest or
  behind the arms). Start the front locks along the parting, with `"front": false` in `fill`. Judge it with the arms down, in `clip_arms_down.png`.
  `curl` bends the tips: only the last bit of each lock, or the hair flares out like a bob. Its clipping isn't 0: what matters is that no scalp shows and that it stays out of the chest.
- For an open forehead raise `hairline`, and add a short lock where the parting ends.
- `render_check.py` shows every mesh on the armature, and still covers the body.

## Building the clothes

Step 4. Write the values in `temp/<name>/clothes.json` (format in the script's docstring), close the copy in Blender and run
it for one group at a time, checking each one before the next. Without a group it builds all of them:

`blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/apply_clothes.py -- refs/<name>_ref.jpg [group]`

- To get the heights, convert the image's pixels to meters with the joints both have (shoulder, hip, knee, ankle).
- Tight pieces (`shell`) copy the body's surface and its weights, so they bend with it. Loose ones (`skirt`, `sleeve`) follow the
  nearest skin, evened out. Each piece is its own object, and running it again replaces it. Run it again after changing the
  proportions: the values are in meters, so check them first.
- **It saves the copy**, in the standing pose if there are heels. The rest pose is still the T-pose with flat feet.
- `outline` cuts a shell along any shape (armholes, fingerless gloves, boot tops), and `loose` with `wrinkles` makes baggy cloth.
- For a strapless or halter top use `rim`, a smooth top edge around the torso: `outline` leaves it ragged near the armpits. Keep it below the
  fold of the arm (about 4 cm under the armpit on the third character), or skin comes through with the arms down.
- A tight skirt: `slit` with 0 `open` closes it at the back, `ruches` makes the folds across it, and `gap` keeps it over the pieces below.
  Thin straps that climb over the shoulders use `via`, not `path`.
- `taut` stretches a tight top straight across the chest. A collar is a closed `strap` around the neck, with the top's neckline
  reaching up under it.
- Belts are `strap` pieces and buckles hang on them (`on`). A loose belt has to follow the thighs a bit (`bones`, `even`), or
  they push through it when the legs open. With the legs bent 80 degrees it still touches the trousers.
- Drawings (`paint`) are textures packed in the `.blend`, so they survive an export.
- Once every group is built it marks the armature as `dressed`, and `render_check.py` stops covering the body.
- Clipping counts are never all 0: hidden edges count too (the end of a sleeve inside the dress, the top of the heel inside
  the shoe). What matters is that no skin shows in the images, and that the counts don't grow after a change.
- The skirt has no physics: with the legs bent it opens stiffly around the thighs.

## Applying the pose

Step 5. Run the pose extraction first if it hasn't been done. Write the turns in `temp/<name>/stance.json` (format in the script's
docstring), close the copy in Blender and run:

`blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/apply_pose.py -- refs/<name>_ref.jpg`

- **It saves the copy** posed. The rest pose is still the T-pose. Run it again after `apply_clothes.py`, which removes the pose.
- The pose points give each limb's direction in the picture, and the lean of the torso. Turns and depth aren't in the points: read
  them from the image (collar, chest and feet for the turns) and adjust them with the check image.
- It bends the longer leg until both feet are level. If the bend looks too big, tilt the hips a little (`hips`, `tilt`).
- A step: `nod` on the back foot lifts its heel and keeps the toes on the floor. A back shin that looks short is mostly perspective:
  don't bend the knee to explain it. Give both legs some `depth` until the printed knee bend is small.
- If the wrists look bent, check hand points 0 and 9: on curled fingers the knuckles land too far in. Fix them in `corrections.json`.
- If a tight skirt splits between the legs like shorts, raise its `even` (150 on the third character; at 400 the back thigh came through).
- If a hand goes into the clothes, change the `depth` of that arm: the front view barely changes.
- **A hand that touches the head**: use `reach`, not `depth`. Zoom into the image first and decide which way the palm faces and
  where the fingers point, then give the wrist, hand and palm directions. The script solves the elbow and twists the arm so the
  elbow bends the right way. Add `shrug` for raised arms and check the armpits up close: `roll` on the shoulder shares the twist.
- `elbows` smooths the crease of sharp elbows with a modifier on the body. It has to be applied or baked before an export.
- To compare several stances, pose a copy without saving and render them side by side: much faster than applying each one.
- An opening in the skirt turns with the hips, so check its place again after posing.
- The fingers keep the base model's relaxed shape until step 6.

## Adding details

Step 6. Ask which parts first. Try the values on a copy of the model named `models/<name>.blend` outside the project, then run
the same scripts on the real one. These details have options, all described in the scripts' docstrings:

| Detail | Values | Run |
|---|---|---|
| Fingers and wrists | `fingers`, `roll` and finger rows of `depth`, in `stance.json` | `apply_pose.py` |
| Iris gradient and highlights, navel and abdomen | `iris_dark` and `navel`, in `face.json` | `apply_face.py` |
| Lash flicks, fuller cheeks | `lash_flicks` and `cheeks`, in `face.json` | `apply_face.py`, then hair, clothes and pose |
| One earring, or hanging ones | `side` and `drop` of `earrings`, in `hair.json` | `apply_hair.py` |
| Breasts held together by the dress | a `press` piece, first in its group, in `clothes.json` | `apply_clothes.py`, then `apply_pose.py` |
| Sewn thread with relief | `"thread": true` in a dashed `paint` line, in `clothes.json` | `apply_clothes.py` with the group, then `apply_pose.py` |
| Fine hair strands in two tones | `streaks`, in `hair.json` | `apply_hair.py` |
| Folds in tight cloth, stitches | `folds`, and `dash` in a `paint` line, in `clothes.json` | `apply_clothes.py` with the group, then `apply_pose.py` |
| Wind in the skirt, folds gathered at the slit | `blow` and `gathers` of the skirt, in `clothes.json` | `apply_clothes.py` with the skirt's group, then `apply_pose.py` |

- Check the hand points in the overlay first: the fingers follow them. Turn the wrist before judging the fingers, and share the
  turn between `forearm` and `hand` so the wrist doesn't pinch.
- Wind is part of the skirt's shape, not physics: it stays in every pose. It can push the cloth into a hand, so fix that with
  the arm's or the thumb's `depth`.
- `press` is a shape key of the body (`pressed`), so the bare body doesn't change. `apply_face.py` removes it: run the clothes again.
  The bodice then touches the skin inside the closed cleft (about 50 faces): check that nothing shows. Don't add `taut` there, it puckers.
- A face that looks thin may only have hollow cheeks: compare the width of its front part before raising `jaw_w`, and use `cheeks`.
- Don't paint the crease of the eyelid: the mesh already has one, and a second line looks like a wrinkle.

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
- Check which file is open and whether it has unsaved changes before editing. Don't save unless the user asks
  (the `apply_*.py` scripts always save the copy).
- Keep the topology, bone names and skin weights usable: check that the mesh still deforms well after a change.
- Character-specific values are data, not constants inside a generic script.

## Git

The remote is `https://github.com/Meromer0/img_to_blender.git`. Don't delete files without asking: the models, `refs/` and
`temp/` aren't in git, so they can't be recovered from it.
