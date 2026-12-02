"""Construit data/processed/gan_train_reduced_64_v2.zip depuis train_reduced.csv uniquement."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.gan_dataset import build_train_zip


def main() -> int:
    info = build_train_zip(
        REPO_ROOT / "data/splits/v2/train_reduced.csv",
        REPO_ROOT / "data/processed/gan_train_reduced_64_v2.zip",
    )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
