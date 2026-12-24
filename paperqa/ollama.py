"""Small Ollama client. Everything stays on the machine running Ollama."""
import json
import os
import re
import urllib.error
import urllib.request

from . import PipelineError


class Ollama:
    def __init__(self, model, embed_model, host=None, num_ctx=8192, timeout=600):
        host = host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
        self.host = (host if "://" in host else "http://" + host).rstrip("/")
        self.model, self.embed_model, self.num_ctx, self.timeout = model, embed_model, num_ctx, timeout

    def _call(self, path, body=None):
        req = urllib.request.Request(self.host + path, headers={"Content-Type": "application/json"},
                                     data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            hint = f" Run: ollama pull {body['model']}" if e.code == 404 and body else ""
            raise PipelineError(f"Ollama error {e.code}: {detail}{hint}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise PipelineError(f"no reply from Ollama at {self.host} ({getattr(e, 'reason', e)}). Is it running?")
        except json.JSONDecodeError:
            raise PipelineError("Ollama sent a reply that is not JSON")

    def missing_models(self, embed=True):
        have = {m["name"] for m in self._call("/api/tags").get("models", [])}
        need = [self.model] + ([self.embed_model] if embed else [])
        return [m for m in need if m not in have and m + ":latest" not in have]

    def embed(self, texts):
        out = []
        for i in range(0, len(texts), 16):
            batch = texts[i:i + 16]
            got = self._call("/api/embed", {"model": self.embed_model, "input": batch}).get("embeddings", [])
            if len(got) != len(batch):
                raise PipelineError("Ollama returned the wrong number of embeddings")
            out += got
        return out

    def json(self, prompt, schema, tries=3):
        """Ask for JSON. `format` constrains the output, but the reply is still checked, because
        some model and version combinations ignore it or wrap the JSON in other text."""
        prompt += "\n\nReply with JSON only, matching this schema:\n" + json.dumps(schema)
        problem = ""
        for attempt in range(tries):
            r = self._call("/api/chat", {
                "model": self.model, "stream": False, "think": False, "format": schema,
                "messages": [{"role": "user", "content": prompt + problem}],
                "options": {"temperature": 0, "seed": attempt, "num_ctx": self.num_ctx, "num_predict": 2048}})
            text = re.sub(r"<think>.*?</think>", "", r.get("message", {}).get("content", ""), flags=re.S)
            if r.get("done_reason") == "length":
                problem = "\n\nYour last reply was cut off. Be shorter."
                continue
            try:
                data = json.loads(text[text.index("{"):text.rindex("}") + 1])
                missing = [k for k in schema["required"] if k not in data]
                wrong = [k for k, v in data.items() if k in schema["properties"] and not isinstance(
                    v, {"string": str, "boolean": bool, "array": list}[schema["properties"][k]["type"]])]
                if not missing and not wrong:
                    return data
                problem = f"\n\nYour last reply had missing or wrongly typed fields: {missing + wrong}."
            except ValueError:
                problem = "\n\nYour last reply was not valid JSON."
        raise PipelineError(f"the model gave no usable JSON after {tries} tries")
