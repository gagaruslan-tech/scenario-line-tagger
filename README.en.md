# scenario-line-tagger

<p align="center">
  <img src="assets/banner.png" alt="scenario-line-tagger: разметка строк сценария" width="100%">
</p>

Line-level tagging for Russian-language screenplays: every line of flat text gets
a type — `SCENE`, `ACTION`, `CHARACTER`, `PARENTHETICAL`, `DIALOGUE`, `OTHER`.
A fine-tuned `ruBert-base` with a per-line head and joint decoding of the whole
scene under a screenplay grammar.

Built for the case where layout is gone: text exported from Word, copied out of a
PDF, pasted from an email. The model never sees indents or styles — it decides by
meaning where the character cue is, where the dialogue starts, and where the
author's parenthesis belongs.

Weights, model card and a self-contained `scene_tagger.py` also live on
Hugging Face: [paushu/scenario-line-tagger](https://huggingface.co/paushu/scenario-line-tagger).

**In short:** macro-F1 **0.982** on a held-out set of 4,433 scenes / 126,255 lines,
340 MiB fp16 weights, CPU-friendly, ≈70 ms per scene. See
[honest caveats](#honest-caveats) — that number measures agreement with a
rule-based teacher, not with a human annotator.

## Results

Held-out split, documents disjoint from training, evaluated on the published
fp16 weights:

| Decoding | macro-F1 | weighted-F1 | accuracy |
|---|---:|---:|---:|
| per-line argmax (default) | **0.9823** | 0.9716 | 0.9717 |
| Viterbi under screenplay grammar | 0.9823 | 0.9717 | 0.9718 |

| Label | precision | recall | F1 | support |
|---|---:|---:|---:|---:|
| `SCENE` | 1.000 | 1.000 | 1.000 | 4,424 |
| `ACTION` | 0.958 | 0.933 | 0.946 | 32,857 |
| `CHARACTER` | 0.974 | 0.983 | 0.979 | 41,915 |
| `PARENTHETICAL` | 0.997 | 1.000 | 0.999 | 4,102 |
| `DIALOGUE` | 0.974 | 0.985 | 0.980 | 42,897 |
| `OTHER` | 0.984 | 1.000 | 0.992 | 60 |

Full reports with confusion matrices: [`eval/main.md`](eval/main.md).

## How it works

A scene is packed into one sequence — `[CLS] line1 [SEP] line2 [SEP] …` up to 512
tokens, each line truncated to 64 — encoded by `ai-forever/ruBert-base` (12
layers, 768 hidden, uncased), mean-pooled per line, and classified by a linear
head into 6 labels. Optional Viterbi decoding across the scene forbids label
transitions that do not occur in screenplays. Training: 3 epochs, batch 64,
lr 3e-5, fp16 autocast, label smoothing 0.05, class weights capped at 10.

Training data: 37,336 scenes / 1,150,529 lines of production screenplays with
**automatic (silver) labels** produced by layout rules. The screenplays are not
redistributed; only the weights trained on their markup are published.

## Honest caveats

- The metrics above measure **agreement with the rule-based teacher**, not with a
  human. A manual audit of 46 random disagreements (2.4% of lines) found that
  ≈67% of them are teacher mistakes, 28% are model mistakes, 4% both — but that
  is 46 examples and a judgment call, not a blind annotation study.
- Flat text only: indents, styles and capitalisation are invisible to the model.
- Six labels only: no `cast_list`, `transition` or `title`.
- Scenes longer than 512 tokens are truncated; ≈9% of validation lines are
  affected.

See [`docs/quality-audit.md`](docs/quality-audit.md) for the full audit table.

## Usage

```bash
pip install -r requirements.txt
git clone https://github.com/gagaruslan-tech/scenario-line-tagger.git   # GitVerse mirror
cd scenario-line-tagger
python fetch_weights.py        # 357 MB weights come from Hugging Face

python predict_line_tagger.py --ckpt models/scenario-line-tagger-fp16 --input examples/demo.txt
python evaluate.py --ckpt models/scenario-line-tagger-fp16 --val path/to/val.jsonl
python integration/service.py --ckpt models/scenario-line-tagger-fp16 --port 8500
```

On `examples/demo.txt` the output matches `examples/demo_gold.txt` line for line
(25/25). The scene is written for the example — it is not an excerpt of a real
screenplay.

## Derived model

Weights are a fp16 copy of the fp32 checkpoint, made by `convert_fp16.py`
(file-size halved, inference still in float32). On the full validation set fp16
changes the label of **one line out of 126,255**; macro-F1 is identical. Base
model: [`ai-forever/ruBert-base`](https://huggingface.co/ai-forever/ruBert-base).

## Licence

Code and weights: **Apache-2.0** ([LICENSE](LICENSE)). Training screenplays are
not redistributed. The labels are automatic (silver), not human. See the Russian
[README](README.md) for the full model card.
