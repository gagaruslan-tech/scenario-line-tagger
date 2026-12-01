#!/usr/bin/env python3
"""Дообучение энкодера на разметку строк сценария.

Запуск:
    pip install torch transformers scikit-learn
    python train_line_tagger.py --train train.jsonl --val val.jsonl
    python train_line_tagger.py --train train.jsonl --val val.jsonl \
        --model cointegrated/rubert-tiny2 --batch 32        # CPU / быстро
    python train_line_tagger.py --train train.jsonl --val val.jsonl \
        --model BAAI/bge-m3 --lr 1e-5 --batch 2 --accum 8   # если очень нужен bge-m3

Формат данных (JSONL, один блок = одна сцена = одна строка файла):
    {"lines": [{"text": "ИНТ. КВАРТИРА — ДЕНЬ", "label": "SCENE"},
               {"text": "Она стоит у окна.",      "label": "ACTION"},
               {"text": "МАРИЯ",                  "label": "CHARACTER"},
               {"text": "— Я больше не могу.",    "label": "DIALOGUE"}]}

Метки:
    SCENE          заголовок сцены
    ACTION         описание действия
    CHARACTER      строка персонажа (спикер)
    PARENTHETICAL  ремарка
    DIALOGUE       реплика
    OTHER          всё, что не влезло в пятёрку: титры, переходы, мусор, обрывки

Блок = сцена целиком (начинается с заголовка). Слишком длинные сцены режутся
по --max-tokens; для них стартовое ограничение Витерби не применяется.

Как это работает: одна строка сама по себе часто неразрешима ("Я не могу" —
диалог или действие?), решает пара со следующей строкой. Поэтому модель видит
сцену целиком, а на выходе — совместное декодирование всех строк (Витерби) под
грамматикой сценария, а не независимая классификация каждой строки.
"""

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

LABELS = ["SCENE", "ACTION", "CHARACTER", "PARENTHETICAL", "DIALOGUE", "OTHER"]
L2I = {label: i for i, label in enumerate(LABELS)}

# Грамматика сценария: какие переходы между соседними строками допустимы.
# Всё, что не перечислено, при декодировании запрещается (цена -1e4).
ALLOWED = {
    ("SCENE", "SCENE"), ("SCENE", "ACTION"), ("SCENE", "CHARACTER"), ("SCENE", "OTHER"),
    ("ACTION", "SCENE"), ("ACTION", "ACTION"), ("ACTION", "CHARACTER"), ("ACTION", "OTHER"),
    ("CHARACTER", "DIALOGUE"), ("CHARACTER", "PARENTHETICAL"), ("CHARACTER", "OTHER"),
    ("PARENTHETICAL", "DIALOGUE"), ("PARENTHETICAL", "OTHER"),
    ("DIALOGUE", "SCENE"), ("DIALOGUE", "ACTION"), ("DIALOGUE", "CHARACTER"),
    ("DIALOGUE", "DIALOGUE"), ("DIALOGUE", "PARENTHETICAL"), ("DIALOGUE", "OTHER"),
}
# Переходы, которые реально встречаются в корпусе, хотя выглядят неканонично:
# ремарка после действия, реплика с ремаркой в начале, строчное имя персонажа.
ALLOWED |= {
    ("ACTION", "PARENTHETICAL"), ("CHARACTER", "CHARACTER"), ("SCENE", "PARENTHETICAL"),
    ("PARENTHETICAL", "CHARACTER"), ("PARENTHETICAL", "PARENTHETICAL"),
    ("PARENTHETICAL", "ACTION"), ("ACTION", "DIALOGUE"),
}
ALLOWED |= {(other, "OTHER") for other in LABELS}          # OTHER не ломает сцену
ALLOWED |= {("OTHER", label) for label in LABELS}          # и после себя не ломает


def build_transition_mask(texts_allowed=ALLOWED):
    mask = torch.full((len(LABELS), len(LABELS)), -1e4)
    for a, b in texts_allowed:
        mask[L2I[a], L2I[b]] = 0.0
    return mask


def build_start_mask(allow=("SCENE", "OTHER")):
    mask = torch.full((len(LABELS),), -1e4)
    for label in allow:
        mask[L2I[label]] = 0.0
    return mask


def load_encoder(model_name):
    """Энкодер всегда в float32.

    fp16-веса экономят диск и память при загрузке, но считаем мы в fp32: на CPU
    и на MPS половинная точность ничего не ускоряет, а голову приходится держать
    в том же dtype, что и энкодер, — иначе падает на первом же матемуле.
    """
    return AutoModel.from_pretrained(model_name).float()


class LineTagger(nn.Module):
    """Энкодер сцены + mean-pool по токенам каждой строки + линейная голова."""

    def __init__(self, model_name, n_labels=len(LABELS), dropout=0.1):
        super().__init__()
        self.encoder = load_encoder(model_name)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.encoder.config.hidden_size, n_labels)

    def forward(self, input_ids, attention_mask, tok2line, n_lines):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        batch, _, dim = hidden.shape
        max_lines = int(max(n_lines.max().item(), 1))

        valid = tok2line >= 0
        flat_hidden = hidden[valid]
        flat_batch = torch.arange(batch, device=hidden.device).unsqueeze(1).expand_as(tok2line)[valid]
        flat_line = tok2line[valid]
        flat_index = flat_batch * max_lines + flat_line

        sums = torch.zeros(batch * max_lines, dim, device=hidden.device, dtype=hidden.dtype)
        sums.index_add_(0, flat_index, flat_hidden)
        counts = torch.zeros(batch * max_lines, device=hidden.device, dtype=hidden.dtype)
        counts.index_add_(0, flat_index, torch.ones_like(flat_index, dtype=hidden.dtype))

        pooled = sums / counts.clamp(min=1).unsqueeze(-1)
        return self.head(self.dropout(pooled.view(batch, max_lines, dim)))


def encode_block(tokenizer, texts, max_line=64, max_tokens=512):
    """[CLS] line1 [SEP] line2 [SEP] ... -> (input_ids, tok2line)."""
    ids, tok2line = [tokenizer.cls_token_id], [-1]
    used = 0
    for index, text in enumerate(texts):
        sub = tokenizer(
            text, add_special_tokens=False, truncation=True, max_length=max_line
        )["input_ids"]
        if not sub:
            sub = [tokenizer.unk_token_id]
        if used + len(sub) + 1 > max_tokens - 2:   # -2: [CLS] и финальный [SEP]
            break
        ids.extend(sub)
        tok2line.extend([index] * len(sub))
        ids.append(tokenizer.sep_token_id)
        tok2line.append(-1)
        used += len(sub) + 1
    ids.append(tokenizer.sep_token_id)
    tok2line.append(-1)
    return ids[:max_tokens], tok2line[:max_tokens]


class SceneDataset(Dataset):
    def __init__(self, path, tokenizer, max_line=64, max_tokens=512):
        self.tokenizer = tokenizer
        self.max_line = max_line
        self.max_tokens = max_tokens
        self.blocks = []
        with open(path, encoding="utf-8") as handle:
            for raw in handle:
                raw = raw.strip()
                if not raw:
                    continue
                item = json.loads(raw)
                lines = item["lines"]
                if not lines:
                    continue
                self.blocks.append(
                    (self._encode([line["text"] for line in lines]),
                     [L2I[line["label"]] for line in lines])
                )

    def _encode(self, texts):
        return encode_block(self.tokenizer, texts, self.max_line, self.max_tokens)

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, index):
        (ids, tok2line), labels = self.blocks[index]
        kept = len({line for line in tok2line if line >= 0})
        return ids, tok2line, labels[:kept]  # строки, не влезшие в лимит, не учитываем


def collate(batch, pad_id=0):
    max_tokens = max(len(item[0]) for item in batch)
    max_lines = max(len(item[2]) for item in batch)
    size = len(batch)

    input_ids = torch.full((size, max_tokens), pad_id, dtype=torch.long)
    attention = torch.zeros((size, max_tokens), dtype=torch.long)
    tok2line = torch.full((size, max_tokens), -1, dtype=torch.long)
    labels = torch.full((size, max_lines), -100, dtype=torch.long)

    for row, (ids, mapping, labs) in enumerate(batch):
        input_ids[row, : len(ids)] = torch.tensor(ids)
        attention[row, : len(ids)] = 1
        tok2line[row, : len(mapping)] = torch.tensor(mapping)
        labels[row, : len(labs)] = torch.tensor(labs)

    return input_ids, attention, tok2line, labels


def viterbi(emissions, transition, start):
    """Совместное декодирование меток блока с учётом допустимых переходов."""
    length, n_labels = emissions.shape
    score = emissions[0] + start
    back = torch.zeros(length, n_labels, dtype=torch.long)
    for step in range(1, length):
        candidates = score.unsqueeze(1) + transition
        back[step] = candidates.argmax(0)
        score = candidates.max(0).values + emissions[step]
    best = int(score.argmax())
    path = [best]
    for step in range(length - 1, 0, -1):
        best = int(back[step][best])
        path.append(best)
    return list(reversed(path))


@torch.no_grad()
def evaluate(model, loader, device, transition, start, use_viterbi=True):
    model.eval()
    gold_all, pred_plain, pred_viterbi = [], [], []

    for input_ids, attention, tok2line, labels in loader:
        input_ids, attention = input_ids.to(device), attention.to(device)
        tok2line, labels = tok2line.to(device), labels.to(device)
        n_lines = (labels != -100).sum(dim=1)
        logits = model(input_ids, attention, tok2line, n_lines)

        for row in range(labels.shape[0]):
            count = int(n_lines[row])
            gold = labels[row, :count].tolist()
            plain = logits[row, :count].argmax(-1).tolist()
            gold_all.extend(gold)
            pred_plain.extend(plain)
            if use_viterbi:
                path = viterbi(logits[row, :count].float(), transition, start)
                pred_viterbi.extend(path)

    report = {}
    report["macro_f1_plain"] = f1_score(gold_all, pred_plain, average="macro", zero_division=0)
    text = f"[без Витерби] macro-F1 = {report['macro_f1_plain']:.4f}\n"
    text += classification_report(
        gold_all, pred_plain, labels=list(range(len(LABELS))), target_names=LABELS, zero_division=0
    )
    if use_viterbi:
        report["macro_f1_viterbi"] = f1_score(gold_all, pred_viterbi, average="macro", zero_division=0)
        text = (
            f"[с Витерби] macro-F1 = {report['macro_f1_viterbi']:.4f}\n"
            + classification_report(
                gold_all, pred_viterbi, labels=list(range(len(LABELS))),
                target_names=LABELS, zero_division=0,
            )
            + "\n" + text
        )
    return report, text


def class_weights(dataset, cap=10.0):
    counts = torch.zeros(len(LABELS))
    for _, labels in dataset.blocks:
        for label in labels:
            counts[label] += 1
    weights = counts.sum() / counts.clamp(min=1)
    weights = weights.clamp(max=cap)
    return weights / weights.mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--model", default="ai-forever/ruBert-base")
    parser.add_argument("--out", default="checkpoints/line-tagger")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--accum", type=int, default=1, help="шагов накопления градиента")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-line", type=int, default=64)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")   # Apple Silicon
    else:
        device = torch.device("cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_set = SceneDataset(args.train, tokenizer, args.max_line, args.max_tokens)
    val_set = SceneDataset(args.val, tokenizer, args.max_line, args.max_tokens)
    print(f"train blocks: {len(train_set)}, val blocks: {len(val_set)}, device: {device}")

    collate_fn = lambda batch: collate(batch, pad_id=tokenizer.pad_token_id or 0)
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=args.batch, shuffle=False, collate_fn=collate_fn)

    model = LineTagger(args.model).to(device)
    weights = class_weights(train_set).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, len(train_loader) * args.epochs // args.accum)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * args.warmup), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and device.type == "cuda")
    transition = build_transition_mask().to(device)
    start = build_start_mask().to(device)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        optimizer.zero_grad()

        for step, (input_ids, attention, tok2line, labels) in enumerate(train_loader, 1):
            input_ids, attention = input_ids.to(device), attention.to(device)
            tok2line, labels = tok2line.to(device), labels.to(device)
            n_lines = (labels != -100).sum(dim=1)

            with torch.amp.autocast("cuda", enabled=args.fp16 and device.type == "cuda"):
                logits = model(input_ids, attention, tok2line, n_lines)
                loss = F.cross_entropy(
                    logits.reshape(-1, len(LABELS)),
                    labels.reshape(-1),
                    weight=weights,
                    ignore_index=-100,
                    label_smoothing=args.label_smoothing,
                )
                loss = loss / args.accum

            scaler.scale(loss).backward()
            if step % args.accum == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
            running += loss.item() * args.accum

        report, text = evaluate(model, val_loader, device, transition, start)
        score = report["macro_f1_plain"]   # по ней же и декодируем на инференсе
        print(f"\n=== эпоха {epoch} | loss {running / max(len(train_loader), 1):.4f} ===")
        print(text)

        if score > best:
            best = score
            Path(args.out).mkdir(parents=True, exist_ok=True)
            model.encoder.save_pretrained(args.out)
            tokenizer.save_pretrained(args.out)
            torch.save(
                {"head": model.head.state_dict(), "labels": LABELS,
                 "max_line": args.max_line, "max_tokens": args.max_tokens},
                Path(args.out) / "head.pt",
            )
            print(f"сохранено в {args.out} (macro-F1 {best:.4f})")

    print(f"\nлучший macro-F1: {best:.4f}")


if __name__ == "__main__":
    main()
