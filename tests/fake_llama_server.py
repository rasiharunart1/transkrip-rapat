"""Pengganti llama-server untuk tes: python fake_llama_server.py --port N --mode MODE"""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

p = argparse.ArgumentParser()
p.add_argument("--port", type=int)
p.add_argument("--mode", default="ok")
args, _ = p.parse_known_args()

if args.mode == "crash":
    sys.stderr.write("loading model\nggml_vulkan: out of memory\n")
    sys.exit(1)

ANSWER = {"poin": ["uji"], "keputusan": [], "action_items": []}


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        code = 503 if args.mode == "never-ready" else 200
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = "{tidak json" if args.mode == "badjson" else json.dumps(
            dict(ANSWER, echo_max_tokens=body.get("max_tokens"),
                 echo_format=body.get("response_format", {}).get("type")))
        out = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


HTTPServer(("127.0.0.1", args.port), H).serve_forever()
