#!/usr/bin/env python3
"""Догружает веса модели с Hugging Face в папку чекпоинта.

    python fetch_weights.py                 # в models/scenario-line-tagger-fp16
    python fetch_weights.py --to /tmp/ckpt  # в другое место

Веса (357 МБ) живут на Hugging Face и в git-репозиторий не входят: Git LFS
требует стабильного канала до хранилища, а у нас он рвётся. Здесь остаются
конфиг, токенизатор и голова (20 КБ) — их хватает, чтобы докачать модель и
сразу запустить разметку:

    python fetch_weights.py
    python predict_line_tagger.py --ckpt models/scenario-line-tagger-fp16 --input scene.txt
"""

import argparse
import shutil
import sys
from pathlib import Path

REPO = "paushu/scenario-line-tagger"
FILES = ["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "head.pt"]


def main():
    parser = argparse.ArgumentParser(description="Скачать веса с Hugging Face")
    parser.add_argument("--to", default="models/scenario-line-tagger-fp16")
    parser.add_argument("--repo", default=REPO)
    args = parser.parse_args()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit("нужен huggingface_hub: pip install huggingface_hub")

    target = Path(args.to)
    target.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        print(f"  качаю {name}…", flush=True)
        cached = hf_hub_download(repo_id=args.repo, filename=name, repo_type="model")
        shutil.copyfile(cached, target / name)

    size = (target / "model.safetensors").stat().st_size
    print(f"\nготово: {target} ({size / 2**20:.0f} МиБ)")


if __name__ == "__main__":
    main()
