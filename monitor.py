"""Live dashboard: plays a test recording as if a sensor were sending it.

python monitor.py    then open http://localhost:8360
"""
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import joblib

from ecg.data import CLASSES, FS, TEST, read_beats, read_signal
from ecg.detect import match
from ecg.live import LiveMonitor

HERE = Path(__file__).parent
MODEL = joblib.load(HERE / "results" / "model.joblib")["model"]
CHUNK = FS // 4  # a quarter of a second


def play(record, speed):
    """Yield one message per chunk, at the pace of a real sensor times speed."""
    signal, (truth, labels) = read_signal(record), read_beats(record)
    monitor, start = LiveMonitor(MODEL), time.monotonic()
    for i in range(0, len(signal) - CHUNK, CHUNK):
        samples = signal[i: i + CHUNK]
        beats = []
        for position, guess in monitor.add(samples):
            pair = match([position], truth)
            label = int(labels[pair[0][1]]) if len(pair) else -1
            beats.append({"t": round(position / FS, 3), "model": guess, "label": label})
        yield {"t": i / FS, "wave": [round(float(v), 3) for v in samples[::2]],
               "beats": beats, "rate": monitor.heart_rate()}
        time.sleep(max(0, start + (i + CHUNK) / FS / speed - time.monotonic()))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, kind, body=None):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if body is not None:
            self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            self.send("text/html; charset=utf-8", (HERE / "web" / "index.html").read_bytes())
        elif url.path == "/info":
            self.send("application/json", json.dumps({"classes": CLASSES, "records": TEST}).encode())
        elif url.path == "/stream":
            query = parse_qs(url.query)
            record, speed = query.get("record", [""])[0], query.get("speed", ["1"])[0]
            if record not in map(str, TEST) or speed not in ("1", "4", "8"):
                return self.send_error(400, "Unknown recording or speed")
            self.send("text/event-stream")
            try:
                for message in play(int(record), int(speed)):
                    self.wfile.write(f"data: {json.dumps(message)}\n\n".encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionError):
                pass  # the page was closed
        else:
            self.send_error(404)


if __name__ == "__main__":
    print("Open http://localhost:8360", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8360), Handler).serve_forever()
