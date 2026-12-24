"""Stand-in for Ollama so the pipeline can be tested without a model.

Its replies are canned, so it tests the plumbing around the model, not Qwen's quality.
"""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from zlib import crc32

from paperqa.store import STOP, words


def stems(s):
    return {w[:5] for w in words(s) if w not in STOP}


def vector(text):
    v = [0.001] * 256
    for w in stems(text):
        v[crc32(w.encode()) % 256] += 1
    return v


FACTS = {   # question keyword -> (reply, words that identify the right passage)
    "routing packets": ("The network layer routes packets between networks.", "OSI"),
    "size of the UDP": ("The UDP header is only 8 bytes.", "UDP"),
    "phishing": ("Phishing is an attack in which a criminal pretends to be a trusted organisation to trick a person "
                 "into revealing passwords or bank details.", "Phishing"),
    "three-way": ("The client sends SYN, the server replies with SYN-ACK, and the client sends ACK.", "SYN-ACK"),
    "unreliable": ("UDP is connectionless and does not guarantee delivery. It is used for live streaming and voice "
                   "calls.", "UDP"),
    "asymmetric": ("Symmetric encryption uses the same key for both steps, for example AES. Asymmetric encryption "
                   "uses a public key and a private key, for example RSA.", "RSA"),
}


def canned(prompt):
    """A well-behaved model: right answer, citing whichever passage holds the fact."""
    q = prompt[prompt.index("<question>"):]
    for key, (text, clue) in FACTS.items():
        if key in q:
            ids = [int(i) for i, p in re.findall(r'<passage id="(\d+)">\n(.*?)\n</passage>', prompt, re.S) if clue in p]
            r = {"found": bool(ids), "answer": text if ids else "", "sources": ids}
            break
    else:
        r = {"found": False, "answer": "", "sources": []}
    if "Options:" in q:
        r["choice"] = "c"
    return json.dumps(r)


class Fake:
    """replies: list of strings served first; afterwards `respond(prompt)` is used."""

    def __init__(self, replies=(), respond=canned, models=("qwen3.5:9b", "qwen3-embedding:0.6b"), status=200):
        self.replies, self.prompts, fake = list(replies), [], self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, obj, code=200):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                self.send({"models": [{"name": m} for m in models]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if status != 200:
                    return self.send({"error": "model not found"}, status)
                if self.path == "/api/embed":
                    return self.send({"embeddings": [vector(t) for t in body["input"]]})
                prompt = body["messages"][0]["content"]
                fake.prompts.append(prompt)
                r = fake.replies.pop(0) if fake.replies else respond(prompt)
                r = r if isinstance(r, dict) else {"content": r}
                self.send({"message": {"content": r["content"]}, "done_reason": r.get("reason", "stop")})

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_port}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
