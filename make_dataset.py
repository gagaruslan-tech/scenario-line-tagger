#!/usr/bin/env python3
"""Чистит извлечённый корпус и делит его на train/val по документам.

    python make_dataset.py --in data/scenes_full.jsonl --out-dir data

Что делает:
    * убирает дубли документов (одни и те же серии лежат в нескольких папках);
    * делит по документам, а не по сценам (иначе утечка контекста);
    * пишет train.jsonl / val.jsonl в формате, который ест train_line_tagger.py.
"""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def content_key(lines):
    return hashlib.md5("␟".join(line["text"] for line in lines).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="src", default="data/scenes_full.jsonl")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    by_file = defaultdict(list)
    with open(args.src, encoding="utf-8") as handle:
        for raw in handle:
            record = json.loads(raw)
            by_file[record["file"]].append(record)

    # документ = набор сцен одного файла; дубли склеиваем по содержимому
    unique = {}
    for path, scenes in by_file.items():
        key = hashlib.md5("|".join(content_key(s["lines"]) for s in scenes).encode()).hexdigest()
        unique.setdefault(key, (path, scenes))

    docs = sorted(unique.items())
    print(f"файлов: {len(by_file)} | уникальных документов: {len(docs)}")

    random.Random(args.seed).shuffle(docs)
    cut = int(len(docs) * (1 - args.val_fraction))
    splits = {"train": docs[:cut], "val": docs[cut:]}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        scenes = lines = 0
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as out:
            for _, (path, records) in items:
                for record in records:
                    out.write(json.dumps({"lines": record["lines"]}, ensure_ascii=False) + "\n")
                    scenes += 1
                    lines += len(record["lines"])
        print(f"{name:<5} документов {len(items):>4} | сцен {scenes:>6} | строк {lines:>8}")


if __name__ == "__main__":
    main()
