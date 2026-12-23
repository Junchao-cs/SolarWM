"""Private CLI for the Lite UI. Only these named application operations are available."""

import http.client
import json
import re
import struct
import sys
from urllib.parse import urlencode

GET = {"status", "clock", "delivery-clock", "preparation-progress", "health"}
POST = {"start", "stop", "prepare", "pause", "resume", "navigation", "control"}


def run():
    emit = sys.stdout.buffer.write
    for line in sys.stdin.buffer:
        if len(line) > 12 * 1024 * 1024:
            return
        req = json.loads(line)
        action = req["op"]
        path = "/" + action
        data = None
        if action == "scenes_upload":
            path = "/scenes"
            data = json.dumps(req["payload"]).encode()
        elif action in POST:
            data = json.dumps(req["payload"]).encode()
        elif action == "scenes":
            path = "/gallery/manifest.json"
        elif action == "image":
            scene = req["scene"]
            if not re.fullmatch("[A-Za-z0-9_-]{1,80}", scene):
                return
            path = "/gallery/" + scene + ".png"
        elif action == "stream":
            path = "/stream?" + urlencode({k: req[k] for k in ("scene", "session", "cursor")})
        elif action not in GET and action != "video":
            return
        conn = http.client.HTTPConnection(
            "127.0.0.1", 8917 if action == "stream" else 8916, timeout=12
        )
        try:
            conn.request("POST" if data else "GET", path, body=data)
            result = conn.getresponse()
            emit(struct.pack("!I", result.status))
            while True:
                b = result.read1(128 * 1024)
                emit(struct.pack("!I", len(b)))
                if not b:
                    break
                emit(b)
            sys.stdout.buffer.flush()
        finally:
            conn.close()


if __name__ == "__main__":
    run()
