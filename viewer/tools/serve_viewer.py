from __future__ import annotations

import argparse
import http.server
import socketserver
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def safe_print(message: str) -> None:
    if sys.stdout is not None:
        try:
            print(message)
        except Exception:
            pass


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def log_message(self, format: str, *args: object) -> None:
        safe_print("%s - %s" % (self.address_string(), format % args))


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the KGC-ABM animation viewer.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    handler = lambda *params, **kwargs: QuietHandler(*params, directory=str(PROJECT_ROOT), **kwargs)
    with socketserver.TCPServer(("127.0.0.1", args.port), handler) as server:
        safe_print(f"Serving {PROJECT_ROOT}")
        safe_print(f"Open http://127.0.0.1:{args.port}/viewer/")
        server.serve_forever()


if __name__ == "__main__":
    main()
