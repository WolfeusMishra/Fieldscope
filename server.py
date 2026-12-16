"""Serve the camera UI and EagleOne on localhost."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen
from shutil import copyfileobj
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "Yolo" / "yolov3.weights"
WEIGHTS_SIZE = 248007048
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


def prepare_weights():
    if WEIGHTS.exists() and WEIGHTS.stat().st_size == WEIGHTS_SIZE:
        return
    url = (WEIGHTS.parent / "Download yolov3.weights.txt").read_text().strip()
    temporary = WEIGHTS.with_suffix(".part")
    print("Downloading pretrained YOLOv3 weights (248 MB)…", flush=True)
    try:
        with urlopen(url, timeout=60) as source, temporary.open("wb") as target:
            copyfileobj(source, target)
        if temporary.stat().st_size != WEIGHTS_SIZE:
            raise ValueError("The downloaded weights have an unexpected size")
        temporary.replace(WEIGHTS)
    finally:
        temporary.unlink(missing_ok=True)


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content, mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def json_reply(self, status, body):
        self.reply(status, json.dumps(body).encode())

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/model":
            self.json_reply(200, {"name": "EagleOne", "architecture": "YOLOv3"})
        elif path in STATIC:
            filename, mime = STATIC[path]
            self.reply(200, (ROOT / filename).read_bytes(), mime)
        else:
            self.send_error(404)

    def do_POST(self):
        request = urlsplit(self.path)
        if request.path != "/api/detect":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            threshold = float(parse_qs(request.query).get("threshold", ["0.55"])[0])
            if not 0 < size <= 2_000_000 or not 0.25 <= threshold <= 0.90:
                raise ValueError("Invalid frame size or confidence threshold")
            detections = self.server.model.detect(self.rfile.read(size), threshold)
        except ValueError as error:
            self.json_reply(400, {"error": str(error)})
            return
        self.json_reply(200, detections)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    from EagleOne import EagleOne

    prepare_weights()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.model = EagleOne()
        print(f"EagleOne is ready at http://localhost:{args.port}", flush=True)
        server.serve_forever()
