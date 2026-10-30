"""The Space's front door: lets in only the owner's Hugging Face key, then hands each request to the brain it names.

Speaks the OpenAI chat API, so IMPERIAL uses it like any other server brain."""

import json, os, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OWNER = os.environ.get("OWNER", "Chawtin01")
BRAINS = dict(line.split() for line in open("brains.txt") if line.strip())
DEFAULT = "Opal-2" if "Opal-2" in BRAINS else next(iter(BRAINS))
allowed, lock = {}, threading.Lock()  # key -> time it was last confirmed as the owner's


def is_owner(key):
    if not key:
        return False
    with lock:
        if time.time() - allowed.get(key, 0) < 3600:
            return True
    try:
        req = urllib.request.Request("https://huggingface.co/api/whoami-v2", headers={"Authorization": f"Bearer {key}"})
        ok = json.load(urllib.request.urlopen(req, timeout=10)).get("name", "").lower() == OWNER.lower()
    except Exception:
        ok = False
    if ok:
        with lock:
            allowed[key] = time.time()
    return ok


class Door(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def allowed(self):
        if is_owner(self.headers.get("Authorization", "").removeprefix("Bearer ").strip()):
            return True
        self.reply(401, {"error": {"message": "This server only answers its owner's Hugging Face key."}})
        return False

    def do_GET(self):
        if self.path in ("/", "/health"):
            return self.reply(200, {"brains": list(BRAINS)})
        if not self.allowed():
            return
        if self.path.rstrip("/") == "/v1/models":
            return self.reply(200, {"object": "list", "data": [{"id": b, "object": "model", "owned_by": OWNER} for b in BRAINS]})
        self.reply(404, {"error": {"message": "Not here."}})

    def do_POST(self):
        if not self.allowed():
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            ask = json.loads(body)
        except ValueError:
            return self.reply(400, {"error": {"message": "That wasn't JSON."}})
        model = ask.get("model") if ask.get("model") in BRAINS else DEFAULT
        ask["model"] = model
        req = urllib.request.Request(f"http://127.0.0.1:{BRAINS[model]}{self.path}", data=json.dumps(ask).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            res = urllib.request.urlopen(req, timeout=600)
        except urllib.error.HTTPError as e:
            res = e
        except Exception as e:
            return self.reply(503, {"error": {"message": f"{model} is still waking up: {e}"}})
        self.send_response(res.status)
        self.cors()
        self.send_header("Content-Type", res.headers.get("Content-Type", "application/json"))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        while chunk := res.read1(4096) if hasattr(res, "read1") else res.read(4096):
            self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")

    def log_message(self, *args):
        pass  # never log what's asked


ThreadingHTTPServer(("0.0.0.0", 7860), Door).serve_forever()
