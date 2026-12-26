"""Save/restore non-git project state between Colab and Google Drive."""
import shutil
import sys
from pathlib import Path

DRIVE_DIR = Path("/content/drive/MyDrive/ticketrouter_state")
ITEMS = ["mlflow.db", "mlruns", "mlartifacts", "models", "data/prepared", ".dvc/cache", "metrics", "reports"]


def sync_item(src: Path, dst: Path):
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)
    print(f"copied {src} -> {dst}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "save"
    if mode == "save":
        for item in ITEMS:
            sync_item(Path(item), DRIVE_DIR / item)
    elif mode == "restore":
        for item in ITEMS:
            sync_item(DRIVE_DIR / item, Path(item))
    else:
        raise SystemExit("Usage: python scripts/colab_state.py [save|restore]")


if __name__ == "__main__":
    main()
