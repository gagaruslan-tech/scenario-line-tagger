#!/usr/bin/env python3
"""Рисует баннер, аватар и схему меток для карточки модели.

    python assets/make_assets.py

Всё композитится кодом (Pillow), без генеративных сервисов: текст должен быть
настоящим шрифтом, а не «нарисованным». Файлы кладутся рядом:

    assets/banner.png          1600×640  — верх карточки на HF и GitHub
    assets/social-preview.png  1280×640  — превью ссылки в соцсетях и мессенджерах
    assets/logo.png             512×512  — аватар проекта
    assets/labels.png          1200×280  — схема шести меток

Шрифты — системные (Avenir Next для текста, Menlo для «сценарных» строк).
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent
TEXT = "/System/Library/Fonts/Avenir Next.ttc"
MONO = "/System/Library/Fonts/Menlo.ttc"

# индексы начертаний в коллекции Avenir Next
BOLD, DEMIBOLD, MEDIUM, REGULAR, HEAVY = 0, 2, 5, 7, 8

BG_TOP = (10, 16, 31)
BG_BOTTOM = (19, 31, 54)
CARD = (14, 23, 41)
CARD_BORDER = (34, 49, 77)
INK = (230, 237, 247)
INK_SOFT = (147, 164, 191)
INK_MUTED = (100, 116, 139)

LABELS = [
    ("SCENE", "сцена", (245, 158, 11)),
    ("ACTION", "действие", (56, 189, 248)),
    ("CHARACTER", "персонаж", (167, 139, 250)),
    ("PARENTHETICAL", "ремарка", (251, 113, 133)),
    ("DIALOGUE", "реплика", (52, 211, 153)),
    ("OTHER", "прочее", (148, 163, 184)),
]


def font(size, weight=REGULAR, mono=False):
    path = MONO if mono else TEXT
    return ImageFont.truetype(path, size, index=0 if mono else weight)


def gradient(size, top=BG_TOP, bottom=BG_BOTTOM):
    width, height = size
    image = Image.new("RGB", (1, height))
    for y in range(height):
        k = y / max(height - 1, 1)
        image.putpixel((0, y), tuple(int(a + (b - a) * k) for a, b in zip(top, bottom)))
    return image.resize(size, Image.BILINEAR)


def glow(size, center, radius, color, strength=70):
    """Мягкое цветное пятно под контентом."""
    layer = Image.new("RGB", size, (0, 0, 0))
    draw = ImageDraw.Draw(layer)
    x, y = center
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    layer = layer.filter(ImageFilter.GaussianBlur(radius * 0.55))
    return Image.blend(Image.new("RGB", size, (0, 0, 0)), layer, strength / 255)


def add_glows(base):
    for center, radius, color, strength in (
        ((base.width * 0.12, base.height * 0.05), base.width * 0.42, (37, 99, 235), 60),
        ((base.width * 0.95, base.height * 1.02), base.width * 0.34, (34, 211, 238), 34),
    ):
        base = Image.blend(base, glow(base.size, center, radius, color, strength), 0.55)
    return base


def grid(base, step, color=(148, 163, 184), alpha=14):
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for x in range(0, base.width, step):
        draw.line((x, 0, x, base.height), fill=color + (alpha,))
    for y in range(0, base.height, step):
        draw.line((0, y, base.width, y), fill=color + (alpha,))
    return Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")


def spaced(draw, xy, text, text_font, fill, spacing=0):
    """Текст с разрядкой — для мелких капсовых подписей."""
    x, y = xy
    for char in text:
        draw.text((x, y), char, font=text_font, fill=fill)
        x += draw.textlength(char, font=text_font) + spacing
    return x


def pill(draw, xy, text, color, text_font, padding=(14, 7), spacing=1.4):
    x, y = xy
    width = sum(draw.textlength(c, font=text_font) + spacing for c in text) - spacing
    height = text_font.size + padding[1] * 2
    bright = tuple(min(255, int(c + (255 - c) * 0.35)) for c in color)
    draw.rounded_rectangle((x, y, x + width + padding[0] * 2, y + height),
                           radius=height // 2, fill=color + (30,), outline=color + (120,), width=2)
    spaced(draw, (x + padding[0], y + padding[1] - 1), text, text_font, bright, spacing)
    return height


def label_pill(draw, xy, label, text_font):
    names = dict((name, (ru, color)) for name, ru, color in LABELS)
    ru, color = names[label]
    return pill(draw, xy, label, color, text_font)


def banner(width=1600, height=640, compact=False):
    """Баннер: слева заголовок и метрики, справа карточка разметки сцены."""
    s = 2  # суперсэмплинг
    W, H = width * s, height * s
    base = add_glows(gradient((W, H)))
    base = grid(base, 32 * s)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    margin = 96 * s
    col_w = 760 * s if not compact else 700 * s

    eyebrow = font(15 * s, MEDIUM)
    spaced(draw, (margin, margin), "RUBERT-BASE · 6 МЕТОК · APACHE-2.0", eyebrow, INK_MUTED, 2.6 * s)

    title_size = (66 if not compact else 58) * s
    title_font = font(title_size, BOLD)
    draw.text((margin, margin + 44 * s), "scenario-line-tagger", font=title_font, fill=INK)

    sub_font = font(25 * s, REGULAR)
    subtitle = ["Разметка строк сценария: где заголовок сцены,",
                "где действие, где имя персонажа и где реплика."]
    for index, line in enumerate(subtitle):
        draw.text((margin, margin + (58 if not compact else 50) * s + title_size + (index * 38) * s),
                  line, font=sub_font, fill=INK_SOFT)

    # метрики
    stats = [("0,982", "macro-F1"), ("4 433", "сцены в валидации"), ("340 МиБ", "веса fp16")]
    stats_y = H - margin - 96 * s
    stats_x = margin
    for value, caption in stats:
        value_font = font(40 * s, DEMIBOLD)
        caption_font = font(16 * s, MEDIUM)
        draw.text((stats_x, stats_y), value, font=value_font, fill=INK)
        spaced(draw, (stats_x, stats_y + 50 * s), caption.upper(), caption_font, INK_MUTED, 1.6 * s)
        value_w = draw.textlength(value, font=value_font)
        caption_w = sum(draw.textlength(c, font=caption_font) + 1.6 * s for c in caption.upper())
        stats_x += max(value_w, caption_w) + 52 * s

    # карточка сцены
    card_w = (width - 96 * 2 - 700) * s if not compact else (width - 96 * 2 - 640) * s
    card_x = W - margin - card_w
    rows = [
        ("SCENE", "НАТ. У РЕСТОРАНА – НОЧЬ"),
        ("ACTION", "Возле ресторана припаркован лимузин."),
        ("CHARACTER", "ВОДИТЕЛЬ"),
        ("PARENTHETICAL", "(рассуждает)"),
        ("DIALOGUE", "Только спокойно. Ты любишь девушку."),
    ]
    pill_font = font(12 * s, DEMIBOLD, mono=False)
    line_font = font(19 * s, REGULAR, mono=True)
    probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    pill_row_h = pill_font.size + 7 * 2
    card_h = 82 * s + len(rows) * (pill_row_h + 26 * s) + 44 * s
    card_y = (H - card_h) / 2
    draw.rounded_rectangle((card_x, card_y, card_x + card_w, card_y + card_h),
                           radius=26 * s, fill=CARD + (235,), outline=CARD_BORDER + (255,), width=2 * s)

    head_font = font(14 * s, MEDIUM)
    spaced(draw, (card_x + 32 * s, card_y + 26 * s), "ВХОД · ПЛОСКИЙ ТЕКСТ", head_font, INK_MUTED, 2.2 * s)
    spaced(draw, (card_x + card_w - 32 * s - draw.textlength("ВЫХОД · МЕТКИ", font=head_font)
                  - 2.2 * s * 12, card_y + 26 * s), "ВЫХОД · МЕТКИ", head_font, INK_MUTED, 2.2 * s)
    draw.line((card_x + 32 * s, card_y + 56 * s, card_x + card_w - 32 * s, card_y + 56 * s),
              fill=CARD_BORDER + (255,), width=s)

    row_y = card_y + 82 * s
    pill_w = 214 * s
    for label, text in rows:
        pill_h = label_pill(draw, (card_x + 32 * s, row_y), label, pill_font)
        draw.text((card_x + 32 * s + pill_w, row_y + 4 * s), text, font=line_font, fill=INK)
        row_y += pill_h + 26 * s

    draw.text((card_x + 32 * s, card_y + card_h - 44 * s),
              "Модель видит сцену целиком и решает по контексту",
              font=font(15 * s, MEDIUM), fill=INK_MUTED)

    merged = Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")
    return merged.resize((width, height), Image.LANCZOS)


def social_preview(width=1280, height=640):
    """Превью для мессенджеров и соцсетей: без тяжёлой карточки, только суть."""
    s = 2
    W, H = width * s, height * s
    base = add_glows(gradient((W, H)))
    base = grid(base, 28 * s)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    margin = 80 * s
    spaced(draw, (margin, margin), "RUBERT-BASE · 6 МЕТОК · APACHE-2.0",
           font(15 * s, MEDIUM), INK_MUTED, 2.6 * s)
    title_font = font(84 * s, BOLD)
    draw.text((margin, margin + 40 * s), "scenario-line-tagger", font=title_font, fill=INK)
    sub_font = font(26 * s, REGULAR)
    draw.text((margin, margin + 156 * s), "Разметка строк сценария по смыслу строки,",
              font=sub_font, fill=INK_SOFT)
    draw.text((margin, margin + 194 * s), "а не по вёрстке документа.",
              font=sub_font, fill=INK_SOFT)

    # ряд меток
    chip_font = font(14 * s, DEMIBOLD)
    named = {name: (ru, color) for name, ru, color in LABELS}
    x = margin
    chip_y = H - margin - 168 * s
    for name, ru, color in LABELS:
        width_chip = pill(draw, (x, chip_y), name, color, chip_font)
        x += draw.textlength(name, font=chip_font) + 60 * s

    # метрики
    stats_y = H - margin - 96 * s
    stats_x = margin
    for value, caption in (("0,982", "macro-F1"), ("4 433", "сцены в валидации"), ("340 МиБ", "веса fp16")):
        value_font = font(40 * s, DEMIBOLD)
        caption_font = font(16 * s, MEDIUM)
        draw.text((stats_x, stats_y), value, font=value_font, fill=INK)
        spaced(draw, (stats_x, stats_y + 50 * s), caption.upper(), caption_font, INK_MUTED, 1.6 * s)
        value_w = draw.textlength(value, font=value_font)
        caption_w = sum(draw.textlength(c, font=caption_font) + 1.6 * s for c in caption.upper())
        stats_x += max(value_w, caption_w) + 52 * s

    merged = Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")
    return merged.resize((width, height), Image.LANCZOS)


def logo(size=512):
    s = 4
    S = size * s
    bg = add_glows(gradient((S, S)))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, S, S), radius=S * 0.22, fill=255)

    layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.rounded_rectangle((2 * s, 2 * s, S - 2 * s, S - 2 * s), radius=S * 0.22 - 2 * s,
                           outline=(255, 255, 255, 26), width=2 * s)

    rows = [((245, 158, 11), 0.56), ((56, 189, 248), 0.44), ((52, 211, 153), 0.64)]
    y = S * 0.29
    for color, length in rows:
        draw.rounded_rectangle((S * 0.165, y, S * 0.165 + S * 0.052, y + S * 0.052),
                               radius=S * 0.026, fill=color + (255,))
        draw.rounded_rectangle((S * 0.255, y + S * 0.011, S * 0.255 + S * length, y + S * 0.041),
                               radius=S * 0.015, fill=INK + (255,))
        y += S * 0.155

    merged = Image.alpha_composite(bg.convert("RGBA"), layer)
    merged.putalpha(mask)
    return merged.resize((size, size), Image.LANCZOS)


def labels_scheme(width=1200, height=220):
    s = 2
    W, H = width * s, height * s
    base = add_glows(gradient((W, H)))
    base = grid(base, 28 * s)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    margin = 56 * s
    spaced(draw, (margin, margin - 8 * s), "ШЕСТЬ МЕТОК", font(13 * s, MEDIUM), INK_MUTED, 2.4 * s)

    card_gap = 12 * s
    cards = 6
    card_w = (W - margin * 2 - card_gap * (cards - 1)) / cards
    card_h = 104 * s
    top = margin + 26 * s
    name_font = font(15 * s, BOLD)
    ru_font = font(14 * s, REGULAR)
    for index, (name, ru, color) in enumerate(LABELS):
        x = margin + index * (card_w + card_gap)
        draw.rounded_rectangle((x, top, x + card_w, top + card_h), radius=16 * s,
                               fill=CARD + (235,), outline=CARD_BORDER + (255,), width=2 * s)
        draw.rounded_rectangle((x, top, x + card_w, top + 6 * s), radius=3 * s, fill=color + (255,))
        draw.text((x + 18 * s, top + 22 * s), name, font=name_font, fill=INK)
        draw.text((x + 18 * s, top + 48 * s), ru, font=ru_font, fill=INK_MUTED)
    merged = Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")
    return merged.resize((width, height), Image.LANCZOS)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    targets = {
        "banner.png": banner(),
        "social-preview.png": social_preview(),
        "logo.png": logo(),
        "labels.png": labels_scheme(),
    }
    for name, image in targets.items():
        path = OUT / name
        image.save(path, optimize=True)
        print(f"{name:<22} {image.width}×{image.height}  {path.stat().st_size / 1024:.0f} КБ")


if __name__ == "__main__":
    main()
