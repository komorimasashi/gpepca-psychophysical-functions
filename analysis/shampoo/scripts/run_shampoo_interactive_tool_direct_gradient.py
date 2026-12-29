from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAYLOAD_JSON = (
    PROJECT_ROOT.parents[1]
    / "results/shampoo/tool_payload"
    / "shampoo_gppca_interactive_payload_direct_gradient.json"
)
DEFAULT_INDEX = (
    PROJECT_ROOT / "tools" / "shampoo_interactive" / "index_direct_gradient_paper.html"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve the interactive shampoo-bottle GP-ePCA visualization tool."
    )
    parser.add_argument("--payload-json", type=Path, default=DEFAULT_PAYLOAD_JSON)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def make_handler(index_path: Path, payload_json_path: Path):
    class ShampooToolHandler(BaseHTTPRequestHandler):
        server_version = "ShampooInteractiveTool/1.0"
        _payload_json: bytes | None = None

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_file(index_path, "text/html; charset=utf-8")
                return
            if path == "/api/payload":
                self._send_payload()
                return
            self.send_error(404, "Not found")

        def log_message(self, format: str, *args) -> None:
            return

        def _send_file(self, path: Path, content_type: str) -> None:
            if not path.exists():
                self.send_error(404, f"Missing file: {path}")
                return
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_payload(self) -> None:
            if ShampooToolHandler._payload_json is None:
                ShampooToolHandler._payload_json = payload_json_path.read_bytes()
            data = ShampooToolHandler._payload_json
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return ShampooToolHandler


def main() -> None:
    args = parse_args()
    index_path = args.index.resolve()
    payload_json_path = args.payload_json.resolve()
    handler = make_handler(
        index_path=index_path,
        payload_json_path=payload_json_path,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}"
    print(f"Serving shampoo interactive tool at {url}")
    print(f"Payload: {payload_json_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
