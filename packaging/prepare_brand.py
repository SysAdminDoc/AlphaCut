#!/usr/bin/env python3
"""Create install-size assets from an unchanged transparent concept master."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CONCEPTS = ROOT / 'assets/concepts/2026-09-08-marketing'
SIZES = (16, 24, 32, 48, 64, 128, 256)
SOURCES = ('direction-01-cut-planes.png', 'direction-02-cutout-aperture.png')


def icon_at(source, size):
    alpha = source.getchannel('A')
    assert alpha.getextrema()[0] == 0, 'The master needs real transparent pixels'
    mark = source.crop(alpha.getbbox())
    mark.thumbnail((round(size * .88), round(size * .88)), Image.Resampling.LANCZOS)
    tile = Image.new('RGBA', (size, size))
    tile.alpha_composite(mark, ((size - mark.width) // 2, (size - mark.height) // 2))
    return tile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--publish', action='store_true', help='Build the reviewed direction 01 assets')
    args = parser.parse_args()
    sources = [Image.open(CONCEPTS / name) for name in SOURCES]
    for source in sources:
        source.load()
        assert source.mode == 'RGBA'
    review = Image.new('RGB', (1400, 1280), '#0d1117')
    draw = ImageDraw.Draw(review)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 18)
    title = ImageFont.truetype('C:/Windows/Fonts/seguisb.ttf', 25)
    x_positions = (240, 295, 360, 440, 540, 680, 970)
    for row, (name, source) in enumerate(zip(SOURCES, sources)):
        for surface, (background, text_color) in enumerate((('#0d1117', '#e6edf3'), ('#ffffff', '#1f2328'))):
            y = row * 640 + surface * 320
            draw.rectangle((0, y, 1399, y + 319), fill=background)
            draw.text((26, y + 28), f'Direction {row + 1:02}', font=title, fill=text_color)
            draw.text((26, y + 68), 'Dark' if surface == 0 else 'Light', font=font, fill=text_color)
            for x, size in zip(x_positions, SIZES):
                tile = icon_at(source, size)
                review.paste(tile, (x, y + 90 if size < 128 else y + 25), tile)
                draw.text((x, y + 291), str(size) + ' px', font=font, fill=text_color)
    review.save(CONCEPTS / 'icon-size-review-r2.png')
    details = []
    for name, source in zip(SOURCES, sources):
        histogram = source.getchannel('A').histogram()
        details.append({'file': name, 'sha256': hashlib.sha256((CONCEPTS / name).read_bytes()).hexdigest(),
                        'size': list(source.size), 'mode': source.mode, 'transparentPixels': histogram[0],
                        'visibleBounds': list(source.getchannel('A').getbbox()),
                        'cornersAlpha': [source.getpixel(point)[3] for point in
                                         ((0, 0), (source.width-1, 0), (0, source.height-1), (source.width-1, source.height-1))]})
    (CONCEPTS / 'icon-file-verification.json').write_text(json.dumps(details, indent=2) + '\n', encoding='utf-8')
    if args.publish:
        out = ROOT / 'assets/brand'
        out.mkdir(parents=True, exist_ok=True)
        selected = icon_at(sources[0], 512)
        selected.save(out / 'alphacut.png')
        selected.save(out / 'alphacut.ico', sizes=[(size, size) for size in SIZES])
    print(json.dumps({'review': str(CONCEPTS / 'icon-size-review-r2.png'), 'productionAssetsBuilt': args.publish}))


if __name__ == '__main__':
    main()
