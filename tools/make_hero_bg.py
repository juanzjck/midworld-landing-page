"""Draws img/hero-limbo.png, the pixel-art backdrop of the hero section.

One art pixel is shown as 4 CSS pixels. The image tiles horizontally, and its top
row is the page's --fog colour so it blends into the plain sky above it.
No dependencies. Run from the repo root: python3 tools/make_hero_bg.py
"""
import math, random, struct, zlib

W, H = 480, 210
PALETTE = ["A6A7BA", "B1B3C5", "BDC0D0", "CBCFDD", "DEE3EE",  # 0-4 sky, light toward the horizon; 4 moon
           "A9AEC3", "9CA3BA", "8F98B1", "7C8AA3",            # 5-8 ridges, far to near (8 = --mist)
           "66748F"]                                          # 9 trees and graves
BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]
random.seed(4)
px = [[0] * W for _ in range(H)]


def put(x, y, c):
    if 0 <= y < H:
        px[y][x % W] = c


def rect(x, y, w, h, c):
    for j in range(y, y + h):
        for i in range(x, x + w):
            put(i, j, c)


def dither(x, y, amount):
    return amount * 16 > BAYER[y % 4][x % 4] + 0.5


def ridge(base, waves, c, fog):
    """Fill a hill whose foot dissolves into the lighter colour `fog`."""
    tops = []
    for x in range(W):
        t = 2 * math.pi * x / W
        top = round(base + sum(a * math.sin(k * t + p) for a, k, p in waves))
        tops.append(top)
        for y in range(top, H):
            put(x, y, fog if dither(x, y, (y - top - 14) / 60) else c)
    return tops


def tower(x, top, w, foot, c, spire=0):
    rect(x, top, w, foot - top, c)
    if spire:
        for i in range(spire):
            half = round((w / 2 + 1) * (i + 1) / spire)
            rect(x + w // 2 - half, top - spire + i, half * 2 + w % 2, 1, c)
    else:
        for i in range(0, w, 4):
            rect(x + i, top - 2, 2, 2, c)


def tree(x, y, length, angle, c, depth=0):
    for i in range(int(length)):
        cx, cy = round(x + math.cos(angle) * i), round(y + math.sin(angle) * i)
        rect(cx, cy, max(1, 4 - depth - (i > length * .6)), 1, c)
    if depth < 4:
        ex, ey = x + math.cos(angle) * length, y + math.sin(angle) * length
        for side in (-1, 1):
            tree(ex, ey, length * random.uniform(.55, .75), angle + side * random.uniform(.3, .75), c, depth + 1)


# sky
for y in range(H):
    level = min(y / 130, 1) * 3
    for x in range(W):
        put(x, y, min(3, int(level) + dither(x, y, level % 1)))

# moon with a dithered halo
MX, MY, R = 322, 62, 30
for y in range(MY - 48, MY + 49):
    for x in range(MX - 48, MX + 49):
        d = math.hypot(x - MX, y - MY)
        if d <= R:
            put(x, y, 4)
        elif d < 46 and dither(x, y, (46 - d) / 30):
            put(x, y, min(3, px[y][x] + 1))
for cx, cy, r in ((312, 54, 5), (334, 72, 7), (329, 46, 3)):
    for y in range(cy - r, cy + r + 1):
        for x in range(cx - r, cx + r + 1):
            if math.hypot(x - cx, y - cy) <= r:
                put(x, y, 3)

ridge(118, [(9, 2, .4), (6, 5, 1.9), (3, 11, .7), (1.5, 23, 0)], 5, 3)

# the castle of Limbo
for x, top, w, spire in ((214, 104, 9, 12), (226, 92, 11, 16), (240, 74, 13, 24), (256, 96, 10, 14), (270, 108, 9, 0)):
    tower(x, top, w, 150, 6, spire)
rect(210, 122, 74, 28, 6)
for i in range(210, 284, 4):
    rect(i, 120, 2, 2, 6)
for x, y in ((230, 100), (245, 84), (245, 96), (260, 104), (218, 112), (274, 114)):
    rect(x, y, 2, 4, 4)

ridge(142, [(7, 1, 2.2), (5, 4, .3), (2, 9, 1.1), (1, 19, 0)], 6, 5)
ridge(164, [(8, 2, 3.6), (3, 5, 0), (1.5, 13, 2)], 7, 6)
near = ridge(188, [(6, 1, .9), (4, 3, 2.1), (1, 17, 0)], 8, 8)

for x, length in ((26, 26), (64, 17), (412, 24), (456, 30)):
    tree(x, near[x] + 3, length, -math.pi / 2 + random.uniform(-.12, .12), 9)
for x in (44, 84, 262, 278, 398, 434):
    y = near[x]
    if x % 4:
        rect(x + 2, y - 9, 2, 12, 9), rect(x, y - 6, 6, 2, 9)
    else:
        rect(x, y - 6, 6, 9, 9), rect(x + 1, y - 7, 4, 1, 9)


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


with open("img/hero-limbo.png", "wb") as f:
    f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 3, 0, 0, 0))
            + chunk(b"PLTE", bytes.fromhex("".join(PALETTE)))
            + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + bytes(r) for r in px), 9)) + chunk(b"IEND", b""))
