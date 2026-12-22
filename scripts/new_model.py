"""Copy the base model to work on a character. Never overwrites an existing copy.

Usage: python scripts/new_model.py refs/<name>_ref.jpg
Copies female_model.blend to assets/models/<name>.blend. It copies the file on disk: save it in Blender first.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if len(sys.argv) != 2 or not Path(sys.argv[1]).is_file():
    sys.exit(__doc__)
target = ROOT / "assets" / "models" / f"{Path(sys.argv[1]).stem.removesuffix('_ref')}.blend"
if target.exists():
    sys.exit(f"{target} already exists: delete or rename it to start over")
target.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(ROOT / "female_model.blend", target)
print(target)
