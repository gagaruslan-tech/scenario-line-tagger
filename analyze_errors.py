#!/usr/bin/env python3
"""Разбор ошибок обученной модели: матрица путаницы и примеры.

    python analyze_errors.py --ckpt checkpoints/rubert-base-lines --val data/val.jsonl
"""

import argparse
import json
import random
from collections import Counter

import torch

from train_line_tagger import LABELS, LineTagger, encode_block


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--pair", nargs=2, default=["ACTION", "DIALOGUE"])
    parser.add_argument("--max-scenes", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.ckpt)
    meta = torch.load(f"{args.ckpt}/head.pt", map_location="cpu", weights_only=False)
    model = LineTagger(args.ckpt).to(device)
    model.head.load_state_dict(meta["head"])
    model.eval()

    confusions = Counter()
    examples = []
    scenes = 0

    with open(args.val, encoding="utf-8") as handle:
        for raw in handle:
            record = json.loads(raw)
            lines = record["lines"]
            if args.max_scenes and scenes >= args.max_scenes:
                break
            scenes += 1

            ids, tok2line = encode_block(tokenizer, [l["text"] for l in lines],
                                         meta["max_line"], meta["max_tokens"])
            input_ids = torch.tensor([ids], device=device)
            attention = torch.ones_like(input_ids)
            mapping = torch.tensor([tok2line], device=device)
            n_lines = torch.tensor([max(tok2line) + 1], device=device)
            logits = model(input_ids, attention, mapping, n_lines)[0, : n_lines[0].item()]
            preds = logits.argmax(-1).tolist()

            for index, (line, pred) in enumerate(zip(lines, preds)):
                gold = line["label"]
                got = LABELS[pred]
                if gold != got:
                    confusions[(gold, got)] += 1
                    if len(examples) < 4000:
                        examples.append((gold, got, line["text"], lines, index))

    total = sum(confusions.values())
    print(f"сцен: {scenes}, ошибок: {total}\n")
    print("топ-15 путаниц:")
    for (gold, got), count in confusions.most_common(15):
        print(f"  {gold:<14} -> {got:<14} {count:>6}")

    random.seed(0)
    interesting = [e for e in examples if {e[0], e[1]} == set(args.pair)]
    print(f"\nпримеры путаницы {' <-> '.join(args.pair)} (всего таких {len(interesting)}):")
    for gold, got, text, lines, index in random.sample(interesting, min(args.samples, len(interesting))):
        prev = lines[index - 1]["label"] if index else "-"
        print(f"\n  [{gold} -> {got}]  (предыдущая строка: {prev})")
        print(f"   {text[:150]}")


if __name__ == "__main__":
    main()
