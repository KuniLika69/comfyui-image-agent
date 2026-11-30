"""Procedural fixtures for exercising the MCP tools on a CPU."""

import hashlib
import random

from PIL import Image, ImageDraw, ImageEnhance, ImageOps


def landscape(prompt: str, seed: int) -> Image.Image:
    """Draw a repeatable geometric scene with no model or network dependency."""
    digest = hashlib.sha256(prompt.encode()).digest()
    rng = random.Random(seed ^ int.from_bytes(digest[:8], "big"))
    width, height = 768, 512
    sky_top = (28 + digest[8] % 32, 43 + digest[9] % 31, 82 + digest[10] % 50)
    sky_bottom = (225, 121 + digest[11] % 35, 122 + digest[12] % 44)
    image = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(image)
    for row in range(height):
        ratio = row / (height - 1)
        color = tuple(round(a + (b - a) * ratio) for a, b in zip(sky_top, sky_bottom))
        draw.line((0, row, width, row), fill=color)

    sun_x, sun_y = rng.randrange(450, 620), rng.randrange(125, 190)
    for radius, color in ((67, (222, 150, 140)), (55, (249, 185, 148)), (45, (255, 218, 166))):
        draw.ellipse((sun_x - radius, sun_y - radius, sun_x + radius, sun_y + radius), fill=color)
    for _ in range(34):
        x, y = rng.randrange(width), rng.randrange(18, 220)
        if (x - sun_x) ** 2 + (y - sun_y) ** 2 > 74 ** 2:
            draw.point((x, y), fill=(255, 222, 178))

    for baseline, depth, fill in ((306, 100, (112, 104, 156)), (350, 115, (72, 76, 125)),
                                 (401, 72, (42, 54, 92))):
        ridge = [(x, baseline - rng.randrange(depth)) for x in range(0, width + 1, 32)]
        draw.polygon([*ridge, (width, height), (0, height)], fill=fill)
    draw.polygon([(0, 432), (155, 400), (296, 427), (452, 399), (594, 419), (768, 394),
                  (768, 512), (0, 512)], fill=(26, 42, 66))
    draw.line([(0, 479), (187, 455), (314, 463), (557, 422), (768, 423)], fill=(71, 88, 115), width=3)
    for x, y in ((242, 443), (263, 452), (540, 425), (552, 436), (568, 427), (604, 435)):
        draw.rectangle((x, y, x + 3, y + 2), fill=(244, 190, 141))
    return image


def transform(source: Image.Image, operation: str, strength: float) -> Image.Image:
    """Make the fixture visibly different while keeping its composition."""
    if operation == "image_to_image":
        vivid = ImageEnhance.Color(source).enhance(1.65)
        stylized = ImageOps.posterize(vivid, 3)
        return Image.blend(source, stylized, strength)
    grayscale = ImageOps.grayscale(source)
    graded = ImageOps.colorize(grayscale, (13, 24, 50), (241, 202, 161), (76, 121, 185))
    return Image.blend(source, graded, 0.85)
