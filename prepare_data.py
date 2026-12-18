"""Verify the seven benchmark CSVs or copy them into this standalone checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(output, source=None):
    manifest = json.loads((ROOT / "data_manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest.items():
        origin = (source or output) / name
        if digest(origin) != expected:
            raise ValueError(f"Wrong benchmark CSV checksum: {origin}")
        target = output / name
        if target.exists() and origin.resolve() != target.resolve() and digest(target) != expected:
            raise ValueError(f"Refusing to overwrite a different CSV: {target}")
    if source is not None:
        for name in manifest:
            target = output / name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / name, target)
    print(f"Verified {len(manifest)} benchmark CSVs: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--from", dest="source", type=Path)
    args = parser.parse_args()
    prepare(args.data, args.source)
