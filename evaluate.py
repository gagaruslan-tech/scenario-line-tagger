#!/usr/bin/env python3
"""Метрики чекпоинта на отложенной выборке: по классам, матрица путаницы, скорость.

    python evaluate.py --ckpt models/rubert-base-v2 --val data/v2/val.jsonl
    python evaluate.py --ckpt models/rubert-base-v2 --val data/v2/val.jsonl --limit 500

Считает два режима сразу — независимый argmax по строке и совместное
декодирование (Витерби под грамматикой сценария), — потому что на инференсе
по умолчанию работает первый, а второй нужен, чтобы видеть цену грамматики.
Пишет JSON и markdown-таблицу: их можно вставлять в карточку модели как есть.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support,
)

from train_line_tagger import (
    LABELS, LineTagger, build_start_mask, build_transition_mask, encode_block, viterbi,
)


def load_model(checkpoint, device):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    meta = torch.load(Path(checkpoint) / "head.pt", map_location="cpu", weights_only=False)
    model = LineTagger(checkpoint).to(device)
    model.head.load_state_dict(meta["head"])
    model.eval()
    return model, tokenizer, meta


def read_blocks(path, limit=0):
    blocks = []
    with open(path, encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            if limit and len(blocks) >= limit:
                break
            blocks.append(json.loads(raw)["lines"])
    return blocks


@torch.no_grad()
def predict_block(model, tokenizer, texts, device, meta):
    ids, tok2line = encode_block(tokenizer, texts, meta["max_line"], meta["max_tokens"])
    input_ids = torch.tensor([ids], device=device)
    attention = torch.ones_like(input_ids)
    mapping = torch.tensor([tok2line], device=device)
    n_lines = torch.tensor([max(tok2line) + 1], device=device)
    logits = model(input_ids, attention, mapping, n_lines)[0, : n_lines[0].item()].float()
    return logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 — вся выборка")
    parser.add_argument("--device", default="", help="cuda / mps / cpu, по умолчанию — что есть")
    parser.add_argument("--no-viterbi", action="store_true")
    parser.add_argument("--out", default="", help="куда писать JSON с метриками")
    parser.add_argument("--report", default="", help="куда писать markdown-таблицу")
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )
    model, tokenizer, meta = load_model(args.ckpt, device)

    blocks = read_blocks(args.val, args.limit)
    transition = build_transition_mask().to(device)
    start = build_start_mask(tuple(LABELS)).to(device)

    gold_all, plain_all, viterbi_all = [], [], []
    started = time.time()
    for number, lines in enumerate(blocks, 1):
        texts = [line["text"] for line in lines]
        logits = predict_block(model, tokenizer, texts, device, meta)
        count = logits.shape[0]
        gold_all.extend(LABELS.index(line["label"]) for line in lines[:count])
        plain_all.extend(logits.argmax(-1).tolist())
        if not args.no_viterbi:
            viterbi_all.extend(viterbi(logits, transition, start))
        if number % 200 == 0:
            print(f"  {number}/{len(blocks)} сцен, {time.time() - started:.0f} c", flush=True)
    elapsed = time.time() - started

    n_lines = len(gold_all)
    report = {
        "checkpoint": str(args.ckpt),
        "val": str(args.val),
        "scenes": len(blocks),
        "lines": n_lines,
        "device": str(device),
        "seconds": round(elapsed, 1),
        "lines_per_second": round(n_lines / max(elapsed, 1e-6), 1),
    }

    def block_of(preds, name):
        precision, recall, f1, support = precision_recall_fscore_support(
            gold_all, preds, labels=range(len(LABELS)), zero_division=0
        )
        # OTHER в валидации почти нет (доли процента), и его нулевой F1 на мелких
        # срезах утягивает macro-F1 вниз — считаем ещё и macro по встречающимся классам.
        present = [i for i in range(len(LABELS)) if support[i] > 0]
        out = {
            "macro_f1": round(f1_score(gold_all, preds, average="macro", zero_division=0), 4),
            "macro_f1_present": round(
                f1_score(gold_all, preds, labels=present, average="macro", zero_division=0), 4
            ),
            "classes_present": [LABELS[i] for i in present],
            "weighted_f1": round(f1_score(gold_all, preds, average="weighted", zero_division=0), 4),
            "accuracy": round(accuracy_score(gold_all, preds), 4),
            "per_class": {
                label: {
                    "precision": round(float(precision[i]), 4),
                    "recall": round(float(recall[i]), 4),
                    "f1": round(float(f1[i]), 4),
                    "support": int(support[i]),
                }
                for i, label in enumerate(LABELS)
            },
            "confusion": {
                gold: {got: int(value) for got, value in zip(LABELS, row)}
                for gold, row in zip(LABELS, confusion_matrix(
                    gold_all, preds, labels=range(len(LABELS))).tolist())
            },
        }
        report[name] = out
        return out

    plain = block_of(plain_all, "argmax")
    viterbi_out = None if args.no_viterbi else block_of(viterbi_all, "viterbi")

    lines = [
        f"# {Path(args.ckpt).name} на {Path(args.val).name}",
        "",
        f"сцен {len(blocks)}, строк {n_lines}, устройство {device}, "
        f"{report['lines_per_second']} строк/с",
        "",
        "| Режим | macro-F1 | weighted-F1 | accuracy |",
        "|---|---:|---:|---:|",
        f"| argmax по строке | {plain['macro_f1']:.4f} | {plain['weighted_f1']:.4f} | {plain['accuracy']:.4f} |",
    ]
    if viterbi_out:
        lines.append(
            f"| Витерби (грамматика) | {viterbi_out['macro_f1']:.4f} | "
            f"{viterbi_out['weighted_f1']:.4f} | {viterbi_out['accuracy']:.4f} |"
        )
    for title, part in (("argmax", plain), ("viterbi", viterbi_out)):
        if not part:
            continue
        lines += [
            "",
            f"## По классам ({title})",
            "",
            "| Метка | precision | recall | F1 | support |",
            "|---|---:|---:|---:|---:|",
        ]
        for label in LABELS:
            row = part["per_class"][label]
            lines.append(
                f"| {label} | {row['precision']:.3f} | {row['recall']:.3f} | "
                f"{row['f1']:.3f} | {row['support']} |"
            )
    text = "\n".join(lines)
    print(text)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n-> {args.out}")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text + "\n", encoding="utf-8")
        print(f"-> {args.report}")


if __name__ == "__main__":
    main()
