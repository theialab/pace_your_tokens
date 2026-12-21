"""Check out the MSGNav and 3D-Mem submodules at their upstream commits and apply the patches.

Run from the repository root; running it again changes nothing.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import baselines  # noqa: E402

SOURCES = (ROOT / "baselines/msgnav/MSGNav", ROOT / "baselines/mem3d/3D-Mem")


def main() -> None:
    subprocess.run(
        ["git", "-C", str(ROOT), "submodule", "update", "--init", *(str(s) for s in SOURCES)],
        check=True,
    )
    for source in SOURCES:
        baselines.apply_patch(source)
        print(f"{source.name}: patched")


if __name__ == "__main__":
    main()
