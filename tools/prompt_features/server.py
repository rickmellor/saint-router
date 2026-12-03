"""saint-features: tiny local sidecar for SAINT's embedding head.

SAINT itself stays torch-free; this runs in any torch env and answers
    POST /v1/embeddings  OpenAI-compatible; nomic-embed-text-v1.5 (mean-pooled, L2-normalized) — the same model the
                         CPU `embed` seat served, ~10-20 ms on a GPU instead of seconds
    POST /features       {"input": ["prompt", ...]}  ->  {"features": [[32 floats], ...], "dim": 32}
                         NVIDIA prompt-task-and-complexity-classifier probabilities — RETIRED 2026-09-26 (Laya replaced
                         the feature-augmented head); only served with --features, otherwise 410 Gone
    GET  /health, /v1/models
Usage:  python server.py [--port 8005] [--device cuda|xpu|cpu] [--features [--model DIR]]
"""
from __future__ import annotations

import argparse, json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "classifier_eval"))
import nvidia_features as nv  # noqa: E402

LOCK = threading.Lock()


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8005); ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--model", default=None)
    ap.add_argument("--embed-model", default="/mnt/data/models/nomic-ai/nomic-embed-text-v1.5"); ap.add_argument("--embed-max-tokens", type=int, default=2048); ap.add_argument("--embed-batch", type=int, default=8)
    ap.add_argument("--features", action="store_true", help="also load the NVIDIA prompt classifier and serve POST /features (retired 2026-09-26)"); a = ap.parse_args()
    features = None
    if a.features:
        if a.model: nv.MODEL = Path(a.model)
        _, tok, net = nv.load(a.device)

        def features(texts: list[str]) -> list[list[float]]:
            with LOCK, torch.no_grad():
                enc = tok([t[:6000] for t in texts], return_tensors="pt", max_length=512, padding=True, truncation=True).to(a.device)
                return np.concatenate([p.float().cpu().numpy() for p in net(enc["input_ids"], enc["attention_mask"])], 1).round(5).tolist()

    from transformers import AutoModel, AutoTokenizer
    etok = AutoTokenizer.from_pretrained(a.embed_model)
    enet = AutoModel.from_pretrained(a.embed_model, trust_remote_code=True, torch_dtype=torch.float16 if a.device in ("cuda", "xpu") else torch.float32).to(a.device).eval()

    def embed(texts: list[str]) -> tuple[list[list[float]], int]:
        out, ntok = [], 0
        with LOCK, torch.no_grad():
            for i in range(0, len(texts), a.embed_batch):
                enc = etok(texts[i:i + a.embed_batch], return_tensors="pt", padding=True, truncation=True, max_length=a.embed_max_tokens).to(a.device)
                m = enc["attention_mask"].unsqueeze(-1); h = enet(**enc)[0].float(); v = (h * m).sum(1) / m.sum(1)
                out += torch.nn.functional.normalize(v, dim=-1).cpu().tolist(); ntok += int(enc["attention_mask"].sum())
            if a.device == "xpu": torch.xpu.empty_cache()   # shared 16 GB card (rerank, Laya, watch seat): hand the batch's cache back
        return out, ntok

    if features: features(["warm up"])
    embed(["warm up"])

    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode(); self.send_response(code); self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path.startswith("/v1/models"):
                return self._send(200, {"object": "list", "data": [{"id": "nomic-embed", "object": "model"}]})
            self._send(200, {"status": "ok", "device": a.device, "embed": "nomic-embed", "features": bool(features), "dim": 32 if features else 0})

        def do_POST(self):  # noqa: N802
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
                if self.path.startswith("/v1/embeddings"):
                    inp = req["input"]; vecs, ntok = embed([inp] if isinstance(inp, str) else list(inp))
                    return self._send(200, {"object": "list", "model": "nomic-embed", "usage": {"prompt_tokens": ntok, "total_tokens": ntok},
                                            "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)]})
                if features is None:
                    return self._send(410, {"error": "the NVIDIA prompt classifier is retired (2026-09-26); start with --features to serve it"})
                f = features(list(req["input"]))
                self._send(200, {"features": f, "dim": len(f[0])})
            except Exception as e:  # noqa: BLE001
                self._send(400, {"error": str(e)[:200]})

        def log_message(self, *_):
            pass

    print(f"saint-features on {a.host}:{a.port} ({a.device}; embed=nomic, features={'on' if features else 'off'})", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
