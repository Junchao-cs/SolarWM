"""Loopback Lite player, using the job's fixed application commands, not a public listener."""

import argparse
import contextlib
import json
import mimetypes
import queue
import re
import struct
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .client import GET, POST

STATIC = Path(__file__).parent / "static"
ORIGIN = "http://127.0.0.1:8916"


class Lane:
    """Separate persistent command per traffic class; never replay lost button events."""

    def __init__(self, command):
        self.command = command
        self.proc = None
        self.lock = threading.Lock()

    def call(self, obj, handle, blocking=True):
        if not self.lock.acquire(blocking):
            return
        try:
            if not self.proc or self.proc.poll() is not None:
                self.proc = subprocess.Popen(
                    self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
                )
            p = self.proc
            timeout = threading.Timer(
                180 if obj["op"] in {"stream", "video", "scenes_upload"} else 15, p.terminate
            )
            timeout.start()
            try:
                p.stdin.write(json.dumps(obj).encode() + b"\n")
                p.stdin.flush()

                def read(n):
                    val = p.stdout.read(n)
                    if len(val) != n:
                        raise ConnectionError("incomplete reply")
                    return val

                def integer():
                    return struct.unpack("!I", read(4))[0]

                def chunks():
                    while True:
                        size = integer()
                        if not size:
                            return
                        if size > 131072:
                            raise ValueError("oversized fragment")
                        yield read(size)

                return handle(integer(), chunks())
            except BaseException:
                p.terminate()
                p.stdin.close()
                p.stdout.close()
                self.proc = None
                raise
            finally:
                timeout.cancel()
        finally:
            self.lock.release()


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--config", required=True)
    arg.add_argument("--remote", required=True)
    arg.add_argument("--namespace", required=True)
    arg.add_argument("--pod", required=True)
    arg.add_argument("--container", required=True)
    args = arg.parse_args()
    command = [
        "kubectl",
        "--kubeconfig",
        args.config,
        "-n",
        args.namespace,
        "exec",
        "-i",
        args.pod,
        "-c",
        args.container,
        "--",
        args.remote + "/../venv/bin/python",
        "-IBu",
        args.remote + "/deploy/solar_wm_audio/web/client.py",
    ]
    lanes = {
        name: Lane(command) for name in ("state", "clock", "events", "stream", "gallery", "video")
    }
    # One stream per reader. A paused or hidden tab must not take the visible tab's pipe.
    streams = queue.LifoQueue(maxsize=4)
    for _ in range(3):
        streams.put(Lane(command))
    streams.put(lanes["stream"])
    lanes["upload"] = Lane(command)
    lanes["stop"] = Lane(command)
    state = {}
    pictures = {}

    def collect(code, parts):
        data = b"".join(parts)
        if code == 200:
            state.update(json.loads(data))
        return data

    def warm(lane):
        while True:
            with contextlib.suppress(OSError):
                lane.call({"op": "status"}, collect, blocking=False)
            threading.Event().wait(35)

    for name in ("events", "stop", "stream", "clock", "state", "gallery"):
        threading.Thread(target=warm, args=(lanes[name],), daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def headers_for(self, code, kind, size=None):
            self.sent = True
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", ORIGIN)
            self.send_header("Access-Control-Expose-Headers", "X-Deployment")
            if state.get("deployment_id"):
                self.send_header("X-Deployment", state["deployment_id"])
            if size is not None:
                self.send_header("Content-Length", str(size))
            self.end_headers()

        def reply(self, data, kind="application/json", code=200):
            self.headers_for(code, kind, len(data))
            self.wfile.write(data)

        def dispatch(self):
            port = self.server.server_port
            if (
                self.headers.get("Host") != "127.0.0.1:" + str(port)
                or self.headers.get("Origin", ORIGIN) != ORIGIN
            ):
                return self.send_error(403)
            target = urlsplit(self.path)
            name = target.path[1:]
            if (port == 8917) != (name == "stream"):
                return self.send_error(404)
            req = {"op": name}
            kind = "application/json"
            if self.command == "POST":
                length = int(self.headers.get("Content-Length", 0))
                upload = name == "scenes"
                limit = 12 * 1024**2 if upload else 4096
                if (
                    (not upload and name not in POST)
                    or not 0 < length <= limit
                    or self.headers.get("Origin") != ORIGIN
                ):
                    return self.send_error(403)
                req["payload"] = json.loads(self.rfile.read(length))
                lane = "stop" if name == "stop" else "events"
                if upload:
                    lane = "upload"
                    req["op"] = "scenes_upload"
            elif name == "runtime-config.js":
                if "dit_backend" not in state:
                    lanes["state"].call({"op": "status"}, collect)
                js = (
                    "window.LITE_BACKEND="
                    + json.dumps(state.get("dit_backend", "Lite"))
                    + ';window.SOLARWM_MEDIA_ORIGIN="http://127.0.0.1:8917";'
                    + "window.SOLARWM_CONTROL_ORIGIN=location.origin;"
                )
                return self.reply(js.encode(), "text/javascript")
            elif name == "gallery/manifest.json":
                req["op"] = "scenes"
                lane = "gallery"
            elif name == "first.png" or re.fullmatch(r"gallery/[a-zA-Z0-9_-]+\.png", name):
                scene = state.get("scene_id", "snow") if name == "first.png" else name[8:-4]
                kind = "image/png"
                if scene in pictures:
                    return self.reply(pictures[scene], kind)
                req = {"op": "image", "scene": scene}
                lane = "gallery"
            elif name in GET:
                lane = "state" if name in {"health", "status"} else "clock"
            elif name == "stream":
                query = parse_qs(target.query)
                req.update(
                    scene=query["scene"][0],
                    session=int(query["session"][0]),
                    cursor=int(query["cursor"][0]),
                )
                lane, kind = "stream", "application/x-h3-fragments"
            elif name == "video":
                lane, kind = "video", "video/mp4"
            else:
                file = STATIC / (name or "index.html")
                if file.parent != STATIC or not file.is_file():
                    return self.send_error(404)
                return self.reply(file.read_bytes(), mimetypes.guess_type(file.name)[0])

            def respond(code, parts):
                if code == 200 and lane in {"stream", "video"}:
                    self.headers_for(code, kind)
                    for part in parts:
                        self.wfile.write(part)
                    return
                data = b"".join(parts)
                if code == 200 and lane == "state":
                    state.update(json.loads(data))
                if code == 200 and req["op"] == "image":
                    pictures[scene] = data
                self.reply(data, kind if code == 200 else "application/json", code)

            if lane == "stream":
                try:
                    reader = streams.get_nowait()
                except queue.Empty:
                    return self.reply(b'{"error":"Too many viewers"}', code=503)
                try:
                    reader.call(req, respond)
                finally:
                    streams.put(reader)
            else:
                lanes[lane].call(req, respond)

        def do_GET(self):
            self.sent = False
            self.connection.settimeout(8)
            try:
                self.dispatch()
            except (OSError, ValueError, KeyError) as exc:
                if not self.sent:
                    self.reply(json.dumps({"error": str(exc)}).encode(), code=503)

        do_POST = do_GET

    control = ThreadingHTTPServer(("127.0.0.1", 8916), Handler)
    media = ThreadingHTTPServer(("127.0.0.1", 8917), Handler)
    threading.Thread(target=media.serve_forever, daemon=True).start()
    control.serve_forever()


if __name__ == "__main__":
    main()
