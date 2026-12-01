#!/usr/bin/env python3
"""Собирает реальные сценарии из каталога Проекты в размеченный JSONL.

    python extract_corpus.py --root "/path/Проекты" --out data/scenes.jsonl --limit 300

Извлекает .docx, отбирает файлы, похожие на сценарии (есть нумерованные
заголовки сцен и капсовые строки персонажей), режет на сцены и размечает
строки правилами — это silver-разметка, она нужна как стартовый датасет.

Правила намеренно простые и повторяют то, что видно в корпусе:
    * нумерованный заголовок "13-2. НАТ. ..."        -> SCENE
    * капсовая строка 1-5 слов без точки в конце     -> CHARACTER
    * строка целиком в скобках                       -> PARENTHETICAL
    * служебные пометки (НОВЫЙ ДЕНЬ, КОНЕЦ, ...)     -> OTHER
    * первый абзац после CHARACTER/PARENTHETICAL     -> DIALOGUE
    * всё остальное                                  -> ACTION
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from docx import Document

HEAD = re.compile(
    r"^\s*(?:\d+(?:[-.]\d+)*\.?\s*)?(НАТ|ИНТ|ЭКСТ|ИНТЕРЬЕР|НАТУРА|INT|EXT)\b\.?", re.IGNORECASE
)
SERVICE = re.compile(
    r"^(НОВЫЙ ДЕНЬ|ПРОДОЛЖЕНИЕ|КОНЕЦ|КОНЕЦ СЕРИИ|КОНЕЦ ФИЛЬМА|ТИТРЫ)\s*$"
)
# "Актеры: Марина, Кузнецов" — служебная шапка сцены, а не действие и не персонаж
CAST_LIST = re.compile(r"^(Актеры|В кадре|Персонажи|Реквизит|Локации)\s*:", re.IGNORECASE)
# Ремарка в начале реплики: "(улыбаясь) Ну, возможно, мне это удастся."
LEADING_PAREN = re.compile(r"^\(([^)]*)\)\s*(.+)$")
# Признаки прямой речи в остатке строки
SPEECH = re.compile(
    r"\b(я|ты|вы|мне|меня|тебе|тебя|мы|нас|вас|мой|моя|твой|твоя|ваш|ваша|"
    r"себя|меня|нам|вам)\b", re.IGNORECASE
)
PAREN = re.compile(r"^\(.+\)$")
CYR = re.compile(r"[А-ЯЁа-яё]")
LOWER = re.compile(r"[а-яё]")

LABELS = ["SCENE", "ACTION", "CHARACTER", "PARENTHETICAL", "DIALOGUE", "OTHER"]


def read_paragraphs(path):
    try:
        doc = Document(path)
    except Exception:
        return None
    return [p.text.strip() for p in doc.paragraphs if p.text.strip()]


def is_heading(text):
    return bool(HEAD.match(text)) and len(text) < 200


def is_character(text):
    if len(text.split()) > 5 or len(text) > 60:
        return False
    if not CYR.search(text) or LOWER.search(text):
        return False
    if text.endswith(".") or text.endswith("?") or text.endswith("!"):
        return False
    return text.upper() == text


def looks_like_screenplay(paras):
    heads = sum(1 for p in paras if is_heading(p))
    cues = sum(1 for p in paras if is_character(p))
    return heads >= 5 and cues >= 15


def _speech_like(rest):
    """Остаток строки после ремарки похож на реплику, а не на описание."""
    return bool(SPEECH.search(rest)) or rest.rstrip().endswith(("?", "..."))


def label_paragraphs(paras):
    """Возвращает список (text, label) и режет на сцены по заголовкам."""
    # В части проектов персонажи написаны строчными ("даша"). Собираем имена,
    # которые где-то в документе встретились капсом, и узнаём их в нижнем регистре.
    caps_names = {p.casefold() for p in paras if is_character(p)}
    # имена из шапки "Актеры: Марина, Кузнецов" — чтобы узнать их в нижнем регистре
    for paragraph in paras:
        if CAST_LIST.match(paragraph):
            for name in paragraph.split(":", 1)[1].split(","):
                name = name.strip().casefold()
                if name:
                    caps_names.add(name)
    scenes, current, prev = [], [], None
    for text in paras:
        if is_heading(text):
            if current:
                scenes.append(current)
            current = [(text, "SCENE")]
            prev = "SCENE"
            continue
        if not current:
            current = []
        if SERVICE.match(text.upper()) or CAST_LIST.match(text):
            label = "OTHER"
        elif PAREN.match(text) and len(text) < 120:
            label = "PARENTHETICAL"
        elif LEADING_PAREN.match(text) and _speech_like(LEADING_PAREN.match(text).group(2)):
            label = "DIALOGUE"
        elif is_character(text):
            label = "CHARACTER"
        elif (
            len(text.split()) <= 3
            and not text.endswith((".", "?", "!", ",", ";"))
            and text.casefold() in caps_names
        ):
            label = "CHARACTER"
        elif prev in ("CHARACTER", "PARENTHETICAL"):
            label = "DIALOGUE"  # ровно один абзац речи после персонажа/ремарки
        else:
            label = "ACTION"
        current.append((text, label))
        prev = label
    if current:
        scenes.append(current)
    return scenes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", default="data/scenes.jsonl")
    parser.add_argument("--limit", type=int, default=0, help="0 — все файлы")
    parser.add_argument("--min-lines", type=int, default=8)
    args = parser.parse_args()

    root = Path(args.root)
    files = sorted(
        f for f in root.rglob("*.docx") if not f.name.startswith("~$") and not f.name.startswith(".")
    )
    print(f"найдено .docx: {len(files)}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    stats, label_counts = Counter(), Counter()
    written, checked = 0, 0

    with open(args.out, "w", encoding="utf-8") as out:
        for path in files:
            if args.limit and checked >= args.limit:
                break
            checked += 1
            paras = read_paragraphs(path)
            if not paras or not looks_like_screenplay(paras):
                continue
            for scene in label_paragraphs(paras):
                if len(scene) < args.min_lines:
                    continue
                out.write(json.dumps(
                    {"file": str(path.relative_to(root)),
                     "lines": [{"text": t, "label": l} for t, l in scene]},
                    ensure_ascii=False) + "\n")
                written += 1
                for _, label in scene:
                    label_counts[label] += 1
            stats["files"] += 1

    total = sum(label_counts.values())
    print(f"проверено файлов: {checked}")
    print(f"сценарных файлов: {stats['files']}")
    print(f"сцен: {written}, строк: {total}")
    for label in LABELS:
        count = label_counts[label]
        print(f"  {label:<14} {count:>7}  {100 * count / max(total, 1):5.1f}%")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
