"""Dependency-free local HTTP adapter: python -m inference.server --bundle PATH."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys

from .agent_tool import DHCTool


def make_server(tool, host="127.0.0.1", port=8765, allow_observe=False):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, payload):
            body = json.dumps(payload, allow_nan=False, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in {"/health", "/metadata"}:
                self.send_json(200, {"ok": True, "model": tool.metadata()})
            else:
                self.send_json(404, {"ok": False, "error": "Unknown endpoint"})

        def do_POST(self):
            methods = {"/rank_links": tool.rank_links, "/rank_entities": tool.rank_entities}
            if allow_observe:
                methods["/observe"] = tool.observe
            if self.path not in methods:
                self.send_json(404, {"ok": False, "error": "Unknown or disabled endpoint"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024 * 1024:
                    raise ValueError("Request body must be between 1 byte and 1 MiB")
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("Request must be a JSON object")
                result = methods[self.path](**request)
                self.send_json(200, {"ok": True, "result": result})
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                self.send_json(400, {"ok": False, "error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--allow-observe", action="store_true")
    args = parser.parse_args()
    tool = DHCTool.from_bundle(args.bundle, device=args.device)
    server = make_server(tool, args.host, args.port, args.allow_observe)
    print(f"DHC ready at http://{args.host}:{server.server_port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
