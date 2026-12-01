#!/usr/bin/env python3
"""HTTP-сервис разметки строк сценария.

Живёт отдельным процессом: на share-хостинге нельзя держать свой демон, а веса
в браузере — плохая идея. Клиент шлёт сюда списки строк, получает типы и сам
решает, что с ними делать.

    python integration/service.py --ckpt models/rubert-base-v2 --port 8500

Контракт:
    POST /classify
    {"scenes": [["ИНТ. КОМНАТА — ДЕНЬ", "Он входит.", "МАРИЯ", "Привет."], ...]}
    ->
    {"scenes": [[{"type": "scene_heading", "confidence": 0.999}, ...], ...]}

Типы совпадают с обычным словарём редактора сценариев: scene_heading, action,
character, parenthetical, dialogue, note. OTHER из модели уходит в note —
клиент сам решает, титр это, переход или служебная пометка.
"""

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train_line_tagger import LABELS, LineTagger, encode_block  # noqa: E402

# метка модели → тип строки в клиенте
TYPE_MAP = {
    "SCENE": "scene_heading",
    "ACTION": "action",
    "CHARACTER": "character",
    "PARENTHETICAL": "parenthetical",
    "DIALOGUE": "dialogue",
    "OTHER": "note",
}


# Очередь: на 2 ядрах считать две сцены одновременно — значит замедлить обе.
# Запросы встают в очередь на этом замке, а не конкурируют за процессор.
INFER_LOCK = threading.Lock()
WAITING = 0


class Tagger:
    def __init__(self, checkpoint, device=None):
        from transformers import AutoTokenizer

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        self.meta = torch.load(f"{checkpoint}/head.pt", map_location="cpu", weights_only=False)
        # Веса могут лежать в fp16 (вдвое меньше по размеру) — LineTagger сам
        # поднимает их в float32: на CPU половина точности только мешает.
        self.model = LineTagger(checkpoint).to(self.device)
        self.model.head.load_state_dict(self.meta["head"])
        self.model.eval()

    @torch.no_grad()
    def scene(self, texts):
        ids, tok2line = encode_block(
            self.tokenizer, texts, self.meta["max_line"], self.meta["max_tokens"]
        )
        input_ids = torch.tensor([ids], device=self.device)
        attention = torch.ones_like(input_ids)
        mapping = torch.tensor([tok2line], device=self.device)
        n_lines = torch.tensor([max(tok2line) + 1], device=self.device)

        logits = self.model(input_ids, attention, mapping, n_lines)[0, : n_lines[0].item()]
        probs = logits.softmax(-1)
        confidences, indices = probs.max(-1)

        out = [
            {"type": TYPE_MAP[LABELS[i]], "confidence": round(float(c), 4)}
            for i, c in zip(indices.tolist(), confidences.tolist())
        ]
        # строки, не влезшие в лимит токенов, отдаём с нулевой уверенностью:
        # клиент оставит на них своё правило
        out.extend({"type": "action", "confidence": 0.0} for _ in range(len(texts) - len(out)))
        return out


class Handler(BaseHTTPRequestHandler):
    tagger = None

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _allowed(self):
        """Ключ: сервис слушает публичный адрес, без ключа в него может стучаться кто угодно."""
        expected = os.environ.get("CLASSIFIER_KEY", "")
        if not expected:
            return True
        return self.headers.get("X-Classifier-Key", "") == expected

    def do_GET(self):
        if not self._allowed():
            self._send(403, {"error": "key"})
            return
        if self.path == "/health":
            self._send(200, {"ok": True})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._allowed():
            self._send(403, {"error": "key"})
            return
        if self.path != "/classify":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            scenes = payload.get("scenes") or []
            if not isinstance(scenes, list):
                raise ValueError("scenes должен быть списком")
        except (ValueError, json.JSONDecodeError) as error:
            self._send(400, {"error": str(error)})
            return

        global WAITING
        try:
            WAITING += 1
            try:
                waited = time.time()
                with INFER_LOCK:
                    queue_ms = int((time.time() - waited) * 1000)
                    result = [self.tagger.scene([str(t) for t in scene]) for scene in scenes if scene]
            finally:
                WAITING -= 1
            self._send(200, {"scenes": result, "queue_ms": queue_ms})
        except Exception as error:  # noqa: BLE001 — сервис не должен падать от одного запроса
            self._send(500, {"error": f"{type(error).__name__}: {error}"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="models/rubert-base-v2")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8500)
    args = parser.parse_args()

    Handler.tagger = Tagger(args.ckpt)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"разметчик слушает http://{args.host}:{args.port} (устройство {Handler.tagger.device})")
    server.serve_forever()


if __name__ == "__main__":
    main()
