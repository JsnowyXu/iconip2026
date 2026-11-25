"""Run with: python examples/application_inference.py --bundle models/TASK."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference import DHCTool


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    tool = DHCTool.from_bundle(args.bundle, device=args.device)
    request = json.loads((Path(args.bundle) / "example_request.json").read_text())
    print(json.dumps(tool.rank_links(**request), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
