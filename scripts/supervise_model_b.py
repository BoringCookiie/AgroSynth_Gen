"""Superviseur du run complet de B (copie de scripts/supervise_model_a.py adaptée au dossier de B).

Relance scripts/train_model_b.py après un plantage : le lanceur reprend automatiquement depuis le
dernier checkpoint complet de experiments/model_b_cls_seed42/checkpoints/ (même config exigée).
S'arrête sur code 0 (fin), 3 (divergence numérique) ou après trop d'échecs sans nouveau checkpoint.
N'écrit que dans experiments/model_b_cls_seed42/ (supervisor.txt, train_console.txt, supervisor_exit.txt).
Usage : python scripts/supervise_model_b.py
"""

from __future__ import annotations

import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = REPO_ROOT / "experiments" / "model_b_cls_seed42"
MAX_FAILS_WITHOUT_PROGRESS = 5


def main() -> int:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    log = RUN_DIR / "supervisor.txt"
    cmd = [sys.executable, str(REPO_ROOT / "scripts/train_model_b.py"), "--allow-reference-fallback", *sys.argv[1:]]
    ck_dir = RUN_DIR / "checkpoints"

    def progress() -> int:
        return len(list(ck_dir.glob("ckpt-*.pt")))

    def say(msg: str) -> None:
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}\n")

    fails, last = 0, progress()
    while True:
        say("démarrage : " + " ".join(cmd))
        with (RUN_DIR / "train_console.txt").open("a", encoding="utf-8") as out:
            code = subprocess.run(cmd, cwd=REPO_ROOT, stdout=out, stderr=subprocess.STDOUT).returncode
        say(f"fin du processus, code {code}")
        if code in (0, 3):
            (RUN_DIR / "supervisor_exit.txt").write_text(str(code), encoding="utf-8")
            return code
        now = progress()
        fails = 0 if now > last else fails + 1
        last = now
        if fails >= MAX_FAILS_WITHOUT_PROGRESS:
            say("abandon : trop d'échecs sans nouveau checkpoint")
            (RUN_DIR / "supervisor_exit.txt").write_text("1", encoding="utf-8")
            return 1
        time.sleep(min(30 * (fails + 1), 180))


if __name__ == "__main__":
    raise SystemExit(main())
