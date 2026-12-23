"""Compare the outline of the clothes with the reference image, piece by piece. Never saves the .blend.

Usage (step 4, after every group of apply_clothes.py):
  blender --background assets/models/<name>.blend --python-exit-code 1 --python scripts/compare_clothes.py -- refs/<name>_ref.jpg <step>

Reads temp/<name>/clothes_outline.json, with one layer per garment, in the format of hair_outline.json (see compare_hair.py):
  {"trousers": {"pieces": ["Trousers", "Belt"], "shapes": [[[x, y], ...], ...]}, "hidden": [...]}
The garments that aren't built yet are left out. They're matched by the shoulders and the floor, in the rough pose of outline.json until step 5.
Writes temp/<name>/<step>_clothes_outline.png: the image, the image with the model's clothes (yellow), and the model with the image's
clothes (white). Exits with an error if a row fails.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_hair import main

if __name__ == "__main__":
    main("clothes", __doc__)
