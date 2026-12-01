#!/usr/bin/env python3
"""Самодостаточный разметчик строк сценария: ruBert-base + голова по строкам.

Нужен, чтобы модель можно было запустить, скачав только этот репозиторий:

    pip install torch transformers
    python scene_tagger.py --ckpt . --input scene.txt

Или из кода:

    from scene_tagger import SceneTagger
    tagger = SceneTagger(".")                 # папка с весами
    labels = tagger.tag_scene(["ИНТ. КОМНАТА — ДЕНЬ", "Он входит.", "МАРИЯ", "Привет."])
    # ['SCENE', 'ACTION', 'CHARACTER', 'DIALOGUE']

Как это работает: сцена целиком упаковывается в одну последовательность
[CLS] строка [SEP] строка [SEP] …, кодируется ruBert-base, токены каждой строки
усредняются (mean-pool), линейная голова даёт распределение по меткам. Метки
строки декодируются по отдельности (argmax) — грамматика сценария в этом файле
оставлена опциональной, потому что на замерах она ничего не добавляет.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import torch

LABELS = ["SCENE", "ACTION", "CHARACTER", "PARENTHETICAL", "DIALOGUE", "OTHER"]
L2I = {label: i for i, label in enumerate(LABELS)}

# Переходы, которые встречаются в реальных сценариях. Всё остальное при
# декодировании с --viterbi запрещается.
ALLOWED = {
    ("SCENE", "SCENE"), ("SCENE", "ACTION"), ("SCENE", "CHARACTER"), ("SCENE", "OTHER"),
    ("ACTION", "SCENE"), ("ACTION", "ACTION"), ("ACTION", "CHARACTER"), ("ACTION", "OTHER"),
    ("CHARACTER", "DIALOGUE"), ("CHARACTER", "PARENTHETICAL"), ("CHARACTER", "OTHER"),
    ("PARENTHETICAL", "DIALOGUE"), ("PARENTHETICAL", "OTHER"),
    ("DIALOGUE", "SCENE"), ("DIALOGUE", "ACTION"), ("DIALOGUE", "CHARACTER"),
    ("DIALOGUE", "DIALOGUE"), ("DIALOGUE", "PARENTHETICAL"), ("DIALOGUE", "OTHER"),
    ("ACTION", "PARENTHETICAL"), ("CHARACTER", "CHARACTER"), ("SCENE", "PARENTHETICAL"),
    ("PARENTHETICAL", "CHARACTER"), ("PARENTHETICAL", "PARENTHETICAL"),
    ("PARENTHETICAL", "ACTION"), ("ACTION", "DIALOGUE"),
}
ALLOWED |= {(other, "OTHER") for other in LABELS}
ALLOWED |= {("OTHER", label) for label in LABELS}

HEADING = re.compile(r"^\s*(ИНТ|НАТ|ЭКСТ|ИНТЕРЬЕР|НАТУРА|INT|EXT)[\s./—–-]", re.IGNORECASE)
PREFIX = {"SCENE": "СЦЕНА", "ACTION": "ДЕЙСТВ", "CHARACTER": "ПЕРС",
          "PARENTHETICAL": "РЕМ", "DIALOGUE": "ДИАЛ", "OTHER": "ПРОЧ"}


class SceneTagger:
    """Энкодер сцены с линейной головой на 6 меток строк."""

    def __init__(self, checkpoint, device=None):
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        # fp16-веса экономия на диске; считаем всё равно в float32
        self.encoder = AutoModel.from_pretrained(checkpoint).to(self.device).float().eval()
        meta = torch.load(Path(checkpoint) / "head.pt", map_location="cpu", weights_only=False)
        self.max_line = meta.get("max_line", 64)
        self.max_tokens = meta.get("max_tokens", 512)
        hidden = self.encoder.config.hidden_size
        self.head = torch.nn.Linear(hidden, len(LABELS)).to(self.device)
        self.head.load_state_dict(meta["head"])
        self.head.eval()

        mask = torch.full((len(LABELS), len(LABELS)), -1e4)
        for first, second in ALLOWED:
            mask[L2I[first], L2I[second]] = 0.0
        self.transition = mask.to(self.device)

    def encode(self, lines):
        """[CLS] строка [SEP] … -> (input_ids, tok2line)"""
        ids, tok2line = [self.tokenizer.cls_token_id], [-1]
        used = 0
        for index, text in enumerate(lines):
            piece = self.tokenizer(text, add_special_tokens=False, truncation=True,
                                   max_length=self.max_line)["input_ids"]
            piece = piece or [self.tokenizer.unk_token_id]
            if used + len(piece) + 1 > self.max_tokens - 2:
                break
            ids.extend(piece)
            tok2line.extend([index] * len(piece))
            ids.append(self.tokenizer.sep_token_id)
            tok2line.append(-1)
            used += len(piece) + 1
        ids.append(self.tokenizer.sep_token_id)
        tok2line.append(-1)
        return ids[: self.max_tokens], tok2line[: self.max_tokens]

    @torch.no_grad()
    def logits(self, lines):
        ids, tok2line = self.encode(lines)
        input_ids = torch.tensor([ids], device=self.device)
        attention = torch.ones_like(input_ids)
        mapping = torch.tensor([tok2line], device=self.device)
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention).last_hidden_state[0]

        batch, max_lines = 0, max(tok2line) + 1 if tok2line else 0
        sums = torch.zeros(max_lines, hidden.shape[-1], device=self.device)
        counts = torch.zeros(max_lines, device=self.device)
        for position, line in enumerate(tok2line):
            if line >= 0:
                sums[line] += hidden[position]
                counts[line] += 1
        pooled = sums / counts.clamp(min=1).unsqueeze(-1)
        return self.head(pooled)

    def viterbi(self, logits):
        length, n_labels = logits.shape
        score = logits[0].clone()
        back = torch.zeros(length, n_labels, dtype=torch.long)
        for step in range(1, length):
            candidates = score.unsqueeze(1) + self.transition
            back[step] = candidates.argmax(0)
            score = candidates.max(0).values + logits[step]
        best = int(score.argmax())
        path = [best]
        for step in range(length - 1, 0, -1):
            best = int(back[step][best])
            path.append(best)
        return list(reversed(path))

    def tag_scene(self, lines, use_viterbi=False):
        logits = self.logits(lines)
        path = self.viterbi(logits) if use_viterbi else logits.argmax(-1).tolist()
        labels = [LABELS[i] for i in path]
        # хвост, не влезший в 512 токенов, помечаем OTHER: не гадаем вслепую
        labels.extend(["OTHER"] * (len(lines) - len(labels)))
        return labels


def split_scenes(lines, window=25):
    """Режем по заголовкам сцен; если заголовков нет — окнами по `window` строк."""
    starts = [i for i, line in enumerate(lines) if HEADING.match(line)]
    if not starts:
        return [lines[i:i + window] for i in range(0, len(lines), window)]
    if starts[0] != 0:
        starts.insert(0, 0)
    starts.append(len(lines))
    return [lines[starts[i]:starts[i + 1]] for i in range(len(starts) - 1)]


def main():
    parser = argparse.ArgumentParser(description="Разметка строк сценария")
    parser.add_argument("--ckpt", default=".", help="папка с весами (по умолчанию эта)")
    parser.add_argument("--input", required=True, help="текст сценария")
    parser.add_argument("--jsonl", action="store_true", help="выдать JSONL вместо текста")
    parser.add_argument("--viterbi", action="store_true", help="включить грамматику сцен")
    parser.add_argument("--window", type=int, default=25, help="окно, если нет заголовков")
    args = parser.parse_args()

    lines = [line.rstrip("\n") for line in open(args.input, encoding="utf-8")]
    lines = [line for line in lines if line.strip()]
    if not lines:
        sys.exit("пустой файл")

    tagger = SceneTagger(args.ckpt)
    labels = []
    for block in split_scenes(lines, args.window):
        labels.extend(tagger.tag_scene(block, args.viterbi))

    if args.jsonl:
        print(json.dumps({"lines": [{"text": t, "label": l} for t, l in zip(lines, labels)]},
                         ensure_ascii=False))
        return
    for text, label in zip(lines, labels):
        print(f"{PREFIX[label]:<6}| {text}")


if __name__ == "__main__":
    main()
