#!/usr/bin/env python3
"""Pack one verified model plus its runtime Python source for another application."""
import argparse
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference.bundle import file_sha256


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    bundle = Path(args.bundle).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz", compresslevel=1) as archive:
        for package in ["dhc", "inference"]:
            for path in sorted((ROOT / package).rglob("*.py")):
                archive.add(path, arcname=str(path.relative_to(ROOT)))
        for path in sorted((ROOT / "examples").glob("*.py")):
            archive.add(path, arcname=str(path.relative_to(ROOT)))
        archive.add(ROOT / "inference/tool_schema.json", arcname="inference/tool_schema.json")
        archive.add(ROOT / "tools/verify_inference_bundle.py", arcname="tools/verify_inference_bundle.py")
        for path in sorted(bundle.iterdir()):
            if path.is_file():
                archive.add(path, arcname="model/" + path.name)
        archive.add(ROOT / "requirements-inference.txt", arcname="requirements.txt")
        archive.add(ROOT / "pyproject.toml", arcname="pyproject.toml")
        archive.add(ROOT / "DEPLOYMENT.md", arcname="DEPLOYMENT.md")
    digest = file_sha256(output)
    output.with_suffix(output.suffix + ".sha256").write_text(digest + "  " + output.name + "\n")
    print(f"Created {output} ({output.stat().st_size} bytes), sha256={digest}")


if __name__ == "__main__":
    main()
