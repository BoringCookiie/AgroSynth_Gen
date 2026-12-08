"""Lance B avec la même boucle que A et la configuration B par défaut."""

from pathlib import Path

from train_model_a import main


if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).resolve().parents[1] / "configs/model_b.yaml"))
