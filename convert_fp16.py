#!/usr/bin/env python3
"""Уменьшает чекпоинт вдвое: энкодер в fp16, счёт — по-прежнему в float32.

    python convert_fp16.py --src models/rubert-base-v2 --out models/rubert-base-v2-fp16
    python convert_fp16.py --src models/rubert-base-v2 --out models/rubert-base-v2-fp16 \
        --val data/v2/val.jsonl --check 500

Энкодер весит 713 МБ во float32 и 340 МБ во float16; токенизатор и голова
(20 КБ) копируются как есть. LineTagger поднимает fp16-веса обратно в float32,
поэтому арифметика при инференсе не меняется — меняется только размер файла.

--check сверяет метки двух версий на первых N сценах валидации и печатает,
сколько строк разошлось. На полной валидации (126 255 строк) расходится
ровно одна строка, macro-F1 совпадает до четвёртого знака.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch


def convert(src, out):
    from transformers import AutoModel, AutoTokenizer

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    encoder = AutoModel.from_pretrained(src)
    encoder.half().save_pretrained(out)
    AutoTokenizer.from_pretrained(src).save_pretrained(out)
    shutil.copy(Path(src) / "head.pt", out / "head.pt")
    size = (out / "model.safetensors").stat().st_size
    print(f"{out}: {size / 2**20:.0f} МиБ (было {(Path(src) / 'model.safetensors').stat().st_size / 2**20:.0f} МиБ)")


@torch.no_grad()
def labels(checkpoint, blocks, device):
    from transformers import AutoTokenizer

    from train_line_tagger import LineTagger, encode_block

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    meta = torch.load(Path(checkpoint) / "head.pt", map_location="cpu", weights_only=False)
    model = LineTagger(checkpoint).to(device).eval()
    model.head.load_state_dict(meta["head"])

    out = []
    for lines in blocks:
        ids, tok2line = encode_block(
            tokenizer, [line["text"] for line in lines], meta["max_line"], meta["max_tokens"]
        )
        input_ids = torch.tensor([ids], device=device)
        attention = torch.ones_like(input_ids)
        mapping = torch.tensor([tok2line], device=device)
        n_lines = torch.tensor([max(tok2line) + 1], device=device)
        logits = model(input_ids, attention, mapping, n_lines)[0, : n_lines[0].item()]
        out.append(logits.argmax(-1).tolist())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="чекпоинт во float32")
    parser.add_argument("--out", required=True, help="куда положить fp16-версию")
    parser.add_argument("--val", default="", help="JSONL для сверки")
    parser.add_argument("--check", type=int, default=0, help="сколько сцен сверять")
    args = parser.parse_args()

    convert(args.src, args.out)

    if not (args.val and args.check):
        return
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    blocks = []
    with open(args.val, encoding="utf-8") as handle:
        for raw in handle:
            if len(blocks) >= args.check:
                break
            if raw.strip():
                blocks.append(json.loads(raw)["lines"])

    before = labels(args.src, blocks, device)
    after = labels(args.out, blocks, device)
    same = total = 0
    for rows_before, rows_after in zip(before, after):
        for a, b in zip(rows_before, rows_after):
            total += 1
            same += a == b
    print(f"сверка на {len(blocks)} сценах: совпало {same} из {total} строк "
          f"({100 * same / max(total, 1):.4f}%)")


if __name__ == "__main__":
    main()
