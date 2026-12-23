"""Compare the finished, posed character with the reference image: every outline of the other steps, together. Never saves the .blend.

Usage (step 5, after apply_pose.py):
  blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/compare_pose.py -- refs/<name>_ref.jpg <step>

Runs compare_body.py (body), compare_face.py, compare_hair.py and compare_clothes.py, which print their rows and write their own images,
and draws all their lines in one: temp/<name>/<step>_all_outline.png. Body magenta, arms blue, legs green, face red, hair cyan, clothes yellow.
Exits with an error if a row of any of them fails.
"""
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_clothes
import compare_face
import compare_hair
import compare_body


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not bpy.app.background or len(args) != 2:
        raise SystemExit(__doc__)
    if not any(abs(x) > 1e-4 for b in bpy.data.objects["armature"].pose.bones for x in b.matrix_basis.to_euler()):
        raise SystemExit("Run apply_pose.py first: this one compares the final pose")
    bad = []
    for title, run in (("Body", compare_body.main), ("Face", compare_face.main), ("Hair", compare_hair.main),
                       ("Clothes", lambda: compare_clothes.main("clothes", compare_clothes.__doc__))):
        print(f"\n{title}")
        try:
            run()
        except SystemExit as error:
            print(error)
            bad.append(title.lower())
    print("\nAll together")
    compare_hair.compare(*args, "all")
    if bad:
        raise SystemExit(f"FAILED against the image: {', '.join(bad)}")
    print("Every checked row matches the image")


if __name__ == "__main__":
    main()
