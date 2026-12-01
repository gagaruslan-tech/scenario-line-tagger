#!/usr/bin/env python3
"""Публикует модель на Hugging Face: карточка + веса + самодостаточный загрузчик.

    export HF_TOKEN="$(cat ~/.dsh/hf.token)"
    python publish/publish_hf.py --dry-run     # показать, что уедет
    python publish/publish_hf.py               # залить

Репозиторий на Hub собирается из трёх частей:
    * publish/hf/README.md       — карточка модели с YAML-заголовком
    * publish/hf/scene_tagger.py — загрузчик, работающий без этого репозитория
    * models/scenario-line-tagger-fp16/ — веса, голова, токенизатор

Токен берётся из переменной окружения HF_TOKEN и никогда не передаётся
аргументом командной строки — иначе он осядет в истории оболочки и в логах.
"""

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARD = ROOT / "publish" / "hf"
WEIGHTS = ROOT / "models" / "scenario-line-tagger-fp16"
REQUIRED = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "head.pt"]


def stage(target):
    """Раскладывает файлы во временную папку — ровно то, что уедет на Hub."""
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(CARD / "README.md", target / "README.md")
    shutil.copy(CARD / "scene_tagger.py", target / "scene_tagger.py")
    for name in REQUIRED:
        source = WEIGHTS / name
        if not source.exists():
            sys.exit(f"нет файла {source} — соберите чекпоинт (см. README)")
        shutil.copy(source, target / name)
    return target


def main():
    parser = argparse.ArgumentParser(description="Публикация на Hugging Face")
    parser.add_argument("--repo", default="paushu/scenario-line-tagger")
    parser.add_argument("--message", default="обновление карточки и весов")
    parser.add_argument("--dry-run", action="store_true", help="только собрать и показать")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        target = stage(Path(tmp))
        total = 0
        for path in sorted(target.iterdir()):
            size = path.stat().st_size
            total += size
            print(f"  {size / 2**20:8.2f} МиБ  {path.name}")
        print(f"  итого {total / 2**20:.1f} МиБ -> {args.repo}")

        if args.dry_run:
            print("\nэто проверка: ничего не отправлено")
            return 0

        token = os.environ.get("HF_TOKEN")
        if not token:
            sys.exit("нужен токен: export HF_TOKEN=\"$(cat ~/.dsh/hf.token)\"")

        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=args.repo, repo_type="model", exist_ok=True, private=False)
        commit = api.upload_folder(
            folder_path=str(target), repo_id=args.repo, repo_type="model",
            commit_message=args.message,
        )
        print(f"\nготово: https://huggingface.co/{args.repo}")
        print(f"коммит: {getattr(commit, 'commit_url', commit)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
