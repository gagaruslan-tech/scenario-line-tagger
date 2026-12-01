# Как опубликовать

Модель живёт в трёх местах, и у каждого своя роль:

| Площадка | Что там лежит | Размер |
|---|---|---|
| [Hugging Face](https://huggingface.co/paushu/scenario-line-tagger) | веса, карточка, самодостаточный `scene_tagger.py` | 357 МБ |
| [GitHub](https://github.com/gagaruslan-tech/scenario-line-tagger) | код, карточка, отчёты, оформление | ~5 МБ |
| [GitVerse](https://gitverse.ru/Paushu/scenario-line-tagger) | то же зеркало | ~5 МБ |

**Весов в git-репозиториях нет.** Не из экономии — из-за канала: Git LFS
требует стабильного соединения с хранилищем, а отсюда соединения до
`github-cloud.s3.amazonaws.com` и до Xet-хранилища HF висят без трафика.
Загрузка на Hugging Face при этом проходит, поэтому каноническая копия весов
одна — там, а в репозитории лежит команда `python fetch_weights.py`, которая
докачивает их в `models/scenario-line-tagger-fp16`.

Так даже лучше: у модели один источник весов, у кода — два зеркала.

## Шаг 0. Проверить, что веса докачиваются

```bash
pip install -r requirements.txt
python fetch_weights.py
python predict_line_tagger.py --ckpt models/scenario-line-tagger-fp16 --input examples/demo.txt
```

Вывод должен совпасть с `examples/demo_predicted.txt`.

## Шаг 1. GitHub

```bash
git remote add origin git@github.com:gagaruslan-tech/scenario-line-tagger.git
git push -u origin main --tags
```

Ключ `~/.ssh/github_paushu_ed25519` прописан в `~/.ssh/config` под `github.com`.
Бесплатный план: LFS не используется вовсе, поэтому квоты не тратятся.

## Шаг 2. GitVerse

Пуш только по SSH: по HTTPS GitVerse ограничивает размер файла 100 МБ, а с
ключами лимит 1 ГБ. Веса сюда не идут, так что ограничение не мешает.

```bash
git remote add gitverse git@gitverse.ru:Paushu/scenario-line-tagger.git
git push gitverse main --tags
```

## Шаг 3. Проверить, что чужой человек сможет повторить

```bash
cd /tmp && rm -rf check && git clone https://github.com/gagaruslan-tech/scenario-line-tagger.git check
cd check && pip install -r requirements.txt && python fetch_weights.py
python predict_line_tagger.py --ckpt models/scenario-line-tagger-fp16 --input examples/demo.txt
```

Если вывод совпал с `examples/demo_predicted.txt` — опубликовано.

## Шаг 4. После публикации

- Проверить, что тег `v1.0.0` доехал до обеих площадок: `git ls-remote --tags origin`.
- Новую версию выпускать тегом, чтобы веса не менялись незаметно:

```bash
git tag -a v1.1.0 -m "что изменилось и почему"
git push origin v1.1.0 && git push gitverse v1.1.0
```

- На GitHub заполнить описание и топики (**Settings → General**, справа).
- Обложку ссылки поставить вручную: **Settings → Social preview** →
  `assets/social-preview.png`; аватар — `assets/logo.png`.

## Оформление

Все картинки рисуются кодом из `assets/make_assets.py`, без генеративных
сервисов, поэтому текст на них настоящий и повторяемый:

```bash
python assets/make_assets.py
```

| Файл | Что это | Куда идёт |
|---|---|---|
| `assets/banner.png` (1600×640) | верх карточки | первая строка README и карточки HF |
| `assets/social-preview.png` (1280×640) | превью ссылки | GitHub → Settings → Social preview |
| `assets/logo.png` (512×512) | аватар проекта | GitVerse, GitHub, HF → аватар |
| `assets/labels.png` (1200×220) | схема шести меток | README в разделе «Цифры» |

Палитра меток задана в `LABELS` в том же скрипте: `SCENE` — янтарный,
`ACTION` — голубой, `CHARACTER` — сиреневый, `PARENTHETICAL` — розовый,
`DIALOGUE` — изумрудный, `OTHER` — серый.

## Если захочется вернуть веса в git

```bash
git lfs install --local
git lfs track "*.safetensors" "*.pt"
python fetch_weights.py
git add .gitattributes models/scenario-line-tagger-fp16
git commit -m "веса в Git LFS"
```

Перед этим стоит убедиться, что канал до `github-cloud.s3.amazonaws.com`
держится минутами, а не секундами: иначе `git lfs push` повиснет на первом же
объекте. Квоты: GitHub — 1 ГБ LFS-хранилища и 1 ГБ трафика в месяц, GitVerse —
2 ГБ в месяц и 100 МБ на файл по HTTP (по SSH — 1 ГБ).
