#!/usr/bin/env python3
"""Exercise bundle loading in a separate process and the actual HTTP adapter."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Thread
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference import DHCTool
from inference.server import make_server


def request(url, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as response:
        return response.status, json.load(response)


def verify(directory, device="cpu"):
    tool = DHCTool.from_bundle(directory, device)
    info = getattr(tool, "entity_info", {})
    relation_map = info.get("relation_map", {})
    if "org_codeIII" in relation_map:
        source = next(row["node_id"] for row in info["entities"].values() if row["type"] == "org")
        candidates = [row["node_id"] for row in info["entities"].values() if row["type"] == "codeIII"][:20]
        relation = int(relation_map["org_codeIII"])
    else:
        source, candidates, relation = 0, list(range(1, min(21, tool.model.num_nodes))), 0
    example = Path(directory) / "example_request.json"
    query = (json.loads(example.read_text()) if example.exists() else
             {"source_id": source, "candidate_ids": candidates, "relation_id": relation,
              "timestamp": tool.watermark, "top_k": 5})
    first = tool.rank_links(**query)
    assert first == tool.rank_links(**query), "Read-only inference changed state"
    with tempfile.TemporaryDirectory(prefix="iconip-deployment-") as temporary:
        isolated = Path(temporary)
        for package in ["dhc", "inference"]:
            shutil.copytree(ROOT / package, isolated / package, ignore=shutil.ignore_patterns("__pycache__", "*.md"))
        # Only runtime Python packages and the bundle are present. No data/ or results/ directory.
        cli = subprocess.run([sys.executable, "-m", "inference.cli", "--bundle", str(Path(directory).resolve()),
                              "--device", device], input=json.dumps(query) + "\n", capture_output=True,
                             text=True, cwd=isolated, env=dict(os.environ, PYTHONPATH=str(isolated)),
                             check=True, timeout=300)
    separate = json.loads(cli.stdout)
    assert separate["ok"] and separate["result"] == first, "Separate-process result differs"
    server = make_server(tool, port=0)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        assert request(base + "/health")[1]["ok"]
        assert request(base + "/rank_links", query)[1]["result"] == first
        try:
            request(base + "/rank_links", dict(query, source_id=tool.model.num_nodes))
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        else:
            raise AssertionError("HTTP accepted invalid node ID")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    return {"status": "PASS", "metadata": tool.metadata(), "query": query, "result": first,
            "checks": ["strict_parameter_and_buffer_load", "checksums", "no_dataset_dependency",
                       "repeatable_readonly_query", "separate_process_cli", "http_rank", "http_invalid_id"]}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = verify(args.bundle, args.device)
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
