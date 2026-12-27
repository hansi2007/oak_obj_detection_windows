"""Moves identical copies of .jpg files into duplicate_images/ (nothing is deleted).
Run inside the project folder: python remove_duplicate_images.py"""
import hashlib
from pathlib import Path

root, bin_ = Path("."), Path("duplicate_images")
seen, moved = {}, 0
files = [p for p in root.rglob("*.jpg")
         if not {".venv", bin_.name} & set(p.parts)]
files.sort(key=lambda p: (p.parts[0] != "dataset", str(p)))   # keep the dataset copy
for p in files:
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if digest not in seen:
        seen[digest] = p
        continue
    target = bin_ / p
    target.parent.mkdir(parents=True, exist_ok=True)
    p.rename(target)
    moved += 1
print(f"Kept {len(seen)} images, moved {moved} duplicates to {bin_}")
