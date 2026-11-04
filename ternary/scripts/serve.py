"""Serve the dependency-free local model playground."""

from __future__ import annotations

import argparse
import http.server
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    handler = lambda *values, **kwargs: http.server.SimpleHTTPRequestHandler(
        *values, directory=str(Path("app").resolve()), **kwargs
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"http://127.0.0.1:{args.port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
