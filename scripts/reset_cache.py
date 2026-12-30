"""Clean local runtime caches, uploaded videos, rendered Shorts, and scene memory.

Keeps ONNX models, Phonk music, SFX WAVs, and fonts completely intact.
"""

from __future__ import annotations

import pathlib

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
CLEAN_DIRS = (
    BASE_DIR / "storage" / "uploads",
    BASE_DIR / "storage" / "renders",
    BASE_DIR / "storage" / "previews",
)


def main() -> None:
    removed = 0
    freed_mb = 0.0
    for d in CLEAN_DIRS:
        if not d.exists():
            continue
        for f in list(d.iterdir()):
            if f.name == ".gitkeep" or not f.is_file():
                continue
            freed_mb += f.stat().st_size / 1_048_576
            f.unlink(missing_ok=True)
            removed += 1
    print(f"Fresh start complete: removed {removed} file(s), freed {freed_mb:.1f} MB.")
    print("Models, Phonk music, SFX, and fonts were kept intact.")


if __name__ == "__main__":
    main()
