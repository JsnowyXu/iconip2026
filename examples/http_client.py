"""Send a bundled example query to a running inference.server process."""
import argparse
import json
from pathlib import Path
import urllib.request


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    args = parser.parse_args()
    query = json.loads((Path(args.bundle) / "example_request.json").read_text())
    req = urllib.request.Request(args.url.rstrip("/") + "/rank_links",
                                 data=json.dumps(query).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as response:
        print(response.read().decode())


if __name__ == "__main__":
    main()
