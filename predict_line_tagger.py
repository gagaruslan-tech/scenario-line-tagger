#!/usr/bin/env python3
"""Разметка плэйн-текста сценария обученной моделью.

    python predict_line_tagger.py --ckpt checkpoints/line-tagger --input scene.txt
    python predict_line_tagger.py --ckpt checkpoints/line-tagger --input film.txt --jsonl

Сегментация на сцены делается регуляркой по заголовкам (это самое надёжное, что
есть в плоском тексте), а метки строк ставит модель совместным декодированием.
Выход — исходные строки с префиксом метки или JSONL в формате обучения.
"""

import argparse
import json
import re
import sys

import torch

from train_line_tagger import (
    LABELS, L2I, LineTagger, build_start_mask, build_transition_mask, encode_block, viterbi,
)

HEADING = re.compile(
    r"^\s*(ИНТ|НАТ|ЭКСТ|ИНТЕРЬЕР|НАТУРА|ИНТ/НАТ|НАТ/ИНТ|int|ext)[\s./—–-]", re.IGNORECASE
)
PREFIX = {"SCENE": "СЦЕНА", "ACTION": "ДЕЙСТВ", "CHARACTER": "ПЕРС", "PARENTHETICAL": "РЕМ",
          "DIALOGUE": "ДИАЛ", "OTHER": "ПРОЧ"}


def split_scenes(lines, window):
    """Режем по заголовкам сцен; если заголовков нет — фиксированными окнами."""
    starts = [i for i, line in enumerate(lines) if HEADING.match(line)]
    if not starts:
        return [lines[i : i + window] for i in range(0, len(lines), window)]
    if starts[0] != 0:
        starts.insert(0, 0)
    starts.append(len(lines))
    return [lines[starts[i] : starts[i + 1]] for i in range(len(starts) - 1)]


@torch.no_grad()
def tag(model, tokenizer, lines, device, transition, start, max_line=64, max_tokens=512,
        use_viterbi=False):
    ids, tok2line = encode_block(tokenizer, lines, max_line, max_tokens)
    input_ids = torch.tensor([ids], device=device)
    attention = torch.ones_like(input_ids)
    mapping = torch.tensor([tok2line], device=device)
    n_lines = torch.tensor([max(tok2line) + 1], device=device)

    logits = model(input_ids, attention, mapping, n_lines)[0, : n_lines[0].item()]
    path = (viterbi(logits.float(), transition, start) if use_viterbi
            else logits.argmax(-1).tolist())
    # хвост, не влезший в лимит токенов, отдаём как OTHER, чтобы не терять строки
    return [LABELS[i] for i in path] + ["OTHER"] * (len(lines) - len(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--jsonl", action="store_true", help="выдать JSONL вместо текста")
    parser.add_argument("--window", type=int, default=25, help="окно, если нет заголовков")
    parser.add_argument("--viterbi", action="store_true",
                        help="включать ограничения грамматики (по умолчанию — просто argmax)")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.ckpt)
    model = LineTagger(args.ckpt).to(device)
    head = torch.load(f"{args.ckpt}/head.pt", map_location=device, weights_only=False)
    model.head.load_state_dict(head["head"])
    model.eval()

    transition = build_transition_mask().to(device)
    start = build_start_mask(tuple(LABELS)).to(device)  # в окне может не быть заголовка

    lines = [line.rstrip("\n") for line in open(args.input, encoding="utf-8")]
    lines = [line for line in lines if line.strip()]
    if not lines:
        sys.exit("пустой файл")

    labels = []
    for block in split_scenes(lines, args.window):
        labels.extend(tag(model, tokenizer, block, device, transition, start,
                          head["max_line"], head["max_tokens"], args.viterbi))

    if args.jsonl:
        print(json.dumps({"lines": [{"text": t, "label": l} for t, l in zip(lines, labels)]},
                         ensure_ascii=False))
    else:
        for text, label in zip(lines, labels):
            print(f"{PREFIX[label]:<6}| {text}")


if __name__ == "__main__":
    main()
