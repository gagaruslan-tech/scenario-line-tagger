#!/usr/bin/env bash
# Запуск на арендованной GPU-машине. Один раз:
#   bash deploy_gpu.sh
set -euo pipefail

MODEL="${1:-ai-forever/ruBert-base}"
EPOCHS="${2:-3}"
BATCH="${3:-64}"
NAME="$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')-lines"

echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "GPU не видно"
python3 -V

echo "=== зависимости ==="
python3 -m venv .venv-gpu
source .venv-gpu/bin/activate
pip install -q --upgrade pip
pip install -q torch transformers scikit-learn

echo "=== обучение: $MODEL, эпох $EPOCHS ==="
date
python -m train_line_tagger \
  --train data/train.jsonl \
  --val data/val.jsonl \
  --model "$MODEL" \
  --epochs "$EPOCHS" \
  --batch "$BATCH" \
  --lr 3e-5 \
  --fp16 \
  --out "checkpoints/$NAME" 2>&1 | tee "train-$NAME.log"
date
echo "=== готово: checkpoints/$NAME ==="
