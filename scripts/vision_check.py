"""Synthetic image questions with exact answers (text, chart, table, counting).

  uv run --with pillow python scripts/vision_check.py --base-url URL --model NAME --out out.json
"""

import argparse
import base64
import io
import json
import random

from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont


def font(size):
    for p in ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def receipt():
    items = [("Coffee beans", 14.50), ("Oat milk", 3.25), ("Bagels (6)", 6.80), ("Blueberries", 4.99)]
    im = Image.new("RGB", (520, 420), "white"); d = ImageDraw.Draw(im); f = font(24)
    d.text((20, 15), "CORNER MARKET  #0417", fill="black", font=f)
    y = 70
    for n, p in items:
        d.text((20, y), n, fill="black", font=f); d.text((380, y), f"{p:.2f}", fill="black", font=f); y += 45
    d.line((20, y, 500, y), fill="black", width=2)
    d.text((20, y + 15), "TOTAL", fill="black", font=f); d.text((380, y + 15), f"{sum(p for _, p in items):.2f}", fill="black", font=f)
    return im, "What is the TOTAL on this receipt? Reply with only the number.", "29.54"


def chart():
    vals = {"Mon": 12, "Tue": 31, "Wed": 22, "Thu": 47, "Fri": 18}
    im = Image.new("RGB", (600, 420), "white"); d = ImageDraw.Draw(im); f = font(20)
    for i, (k, v) in enumerate(vals.items()):
        x = 60 + i * 105; d.rectangle((x, 360 - v * 6, x + 60, 360), fill=(70, 110, 200))
        d.text((x + 8, 368), k, fill="black", font=f); d.text((x + 15, 330 - v * 6), str(v), fill="black", font=f)
    return im, "Which day has the tallest bar, and what is its labeled value? Reply as Day:value, e.g. Mon:12.", "Thu:47"


def table():
    rows = [("Name", "City", "Age"), ("Ava", "Denver", "34"), ("Ben", "Ogden", "29"), ("Cleo", "Provo", "41"), ("Dan", "Boise", "37")]
    im = Image.new("RGB", (520, 300), "white"); d = ImageDraw.Draw(im); f = font(22)
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            d.rectangle((20 + c * 160, 20 + r * 50, 180 + c * 160, 70 + r * 50), outline="black")
            d.text((30 + c * 160, 32 + r * 50), cell, fill="black", font=f)
    return im, "In this table, what city does the person aged 41 live in? Reply with only the city.", "Provo"


def shapes():
    rng = random.Random(4); im = Image.new("RGB", (600, 400), "white"); d = ImageDraw.Draw(im)
    spots = rng.sample([(x, y) for x in range(40, 560, 80) for y in range(40, 360, 80)], 10)
    for i, (x, y) in enumerate(spots):
        if i < 7:
            d.ellipse((x - 22, y - 22, x + 22, y + 22), fill="red")
        else:
            d.rectangle((x - 22, y - 22, x + 22, y + 22), fill="blue")
    return im, "How many red circles are in this image? Reply with only the number.", "7"


def sign():
    im = Image.new("RGB", (640, 220), (240, 240, 230)); d = ImageDraw.Draw(im)
    d.text((30, 40), "GATE CODE CHANGED", fill="black", font=font(34))
    d.text((30, 110), "New code: 4 8 1 9 #   (effective Dec 12)", fill="darkred", font=font(28))
    return im, "What is the new gate code on this sign? Reply with only the digits, no spaces.", "4819"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = OpenAI(base_url=a.base_url, api_key="none", timeout=300)
    res = []
    for make in (receipt, chart, table, shapes, sign):
        im, q, want = make()
        buf = io.BytesIO(); im.save(buf, "PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        r = c.chat.completions.create(
            model=a.model, temperature=0, max_tokens=64,
            messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                   {"type": "text", "text": q}]}],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        got = (r.choices[0].message.content or "").strip()
        ok = want.lower().replace(" ", "") in got.lower().replace(" ", "").replace("$", "")
        res.append({"case": make.__name__, "want": want, "got": got, "pass": ok})
        print(f"{make.__name__:8} want={want!r:10} got={got!r} {'PASS' if ok else 'FAIL'}")
    print(f"vision {sum(r['pass'] for r in res)}/{len(res)}")
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
