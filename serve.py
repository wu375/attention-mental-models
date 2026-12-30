#!/usr/bin/env python3
"""Local dev server: like `python3 -m http.server`, but tells the browser not to cache.

Without this, a browser can keep an old index.html while loading newly edited JS
modules, and the page breaks in confusing ways (missing elements the new code expects).

    python3 serve.py [port]      # default 8765
"""
import http.server
import sys


class NoCache(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"serving on http://localhost:{port}")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), NoCache).serve_forever()
