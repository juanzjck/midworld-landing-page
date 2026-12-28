#!/usr/bin/env python3
"""Bake looping idle animations (img/idle/*.webp) from the still sprites in img/.

    pip install pillow numpy && python3 tools/make_idle.py [name ...]

Sprites are split into layers, and each layer is moved by whole pixels per frame,
so the art stays crisp.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

IMG = Path(__file__).resolve().parent.parent / "img"
N, MS = 16, 110  # frames per loop, milliseconds per frame
TAU = 2 * np.pi


def wave(t, lag=0.0):
    """0..1..0 over one loop; lag is a fraction of the loop."""
    return (1 - np.cos(TAU * (t / N - lag))) / 2


def rint(v):
    return np.floor(np.asarray(v, float) + 0.5).astype(int)


def warp(src, dx, dy):
    """Move pixels by integer fields (inverse mapped, transparent outside)."""
    h, w = src.shape[:2]
    y, x = np.mgrid[:h, :w]
    sy, sx = y - dy, x - dx
    ok = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    out = np.zeros_like(src)
    out[ok] = src[sy[ok], sx[ok]]
    return out


def over(dst, top):
    a = top[..., 3] > 0
    dst[a] = top[a]


def cut(src, mask):
    out = src.copy()
    out[~mask] = 0
    return out


def heal(out, src):
    """Close one-pixel cracks that open between layers, using the darker neighbour."""
    a = out[..., 3] > 0
    for ax in (0, 1):
        p, n = np.roll(out, 1, ax), np.roll(out, -1, ax)
        gap = ~a & (src[..., 3] > 0) & (p[..., 3] > 0) & (n[..., 3] > 0)
        dark = np.where((p[..., :3].sum(-1) < n[..., :3].sum(-1))[..., None], p, n)
        out[gap] = dark[gap]


def breath(h, w, seams, t):
    """Each seam (row, lag) closes by 1px as the body sinks; rows above it ride down."""
    y = np.mgrid[:h, :w][0]
    dy = np.zeros((h, w), int)
    for row, lag in seams:
        if wave(t, lag) > 0.5:
            dy += y <= row
    return dy


def at(seams, row, t):
    return sum(wave(t, lag) > 0.5 for r, lag in seams if row <= r)


def glint(src, mask, t, start, span, axis):
    """A light band that runs along a blade once per loop."""
    k = (t - start) / span
    if not 0 <= k <= 1:
        return src
    pos = axis[mask].min() + k * np.ptp(axis[mask])
    hit = mask & (np.abs(axis - pos) < 2.5) & (src[..., :3].sum(-1) > 330)
    out = src.copy()
    out[hit, :3] = (255, 255, 255)
    return out


def humanoid(src, t, seams, held=(), sway=(), blade=None):
    """held: (mask, row or None) moves rigidly with that body row (None = planted).
    sway: (mask, anchor_row, length, amplitude, lag) is cloth moving sideways."""
    h, w = src.shape[:2]
    y, x = np.mgrid[:h, :w]
    if blade:
        src = glint(src, blade[0], t, 3, 7, blade[1])
    dy = breath(h, w, seams, t)
    body = np.ones((h, w), bool)
    out = np.zeros_like(src)
    tops = []
    for mask, anchor, length, amp, lag in sway:
        body &= ~mask
        reach = np.clip((y - anchor) / length, 0, 1)
        dx = rint(amp * reach * np.sin(TAU * (t / N - lag) - reach * 1.5))
        over(out, warp(cut(src, mask), dx, dy))
    for mask, row in held:
        body &= ~mask
        d = 0 if row is None else at(seams, row, t)
        tops.append(warp(cut(src, mask), 0 * dy, 0 * dy + d))
    over(out, warp(cut(src, body), 0 * dy, dy))
    for layer in tops:
        over(out, layer)
    heal(out, src)
    return out


def templar(s, t, y, x):
    sword = (x > 24) & (y >= 79) & (y <= 88)
    return humanoid(s, t, [(98, 0), (62, .06), (28, .14)],
                    blade=(sword, x + y))


def roman(s, t, y, x):
    sword = ((y >= 60) & (y < 84) & (x >= 38)) | ((y >= 84) & (x >= 42))
    return humanoid(s, t, [(98, 0), (54, .06), (28, .14)], held=[(sword, 62)],
                    blade=(sword & (y > 84), y + x))


def macedonian(s, t, y, x):
    spear = (x >= 48)
    cloak = (y > 88) & (y < 128) & ((x < 7) | ((x > 34) & (x < 42)))
    return humanoid(s, t, [(110, 0), (68, .06), (37, .14)], held=[(spear, None)],
                    sway=[(cloak, 88, 30, 1.4, 0)], blade=(spear & (y < 27), y + x))


def daggers(s, t, y, x):
    left = (y >= 72) & (x <= 18) & ~((x > 14) & (y < 78))
    right = (y >= 72) & ((x >= 47) | ((x >= 44) & (y >= 78) & (y < 97)))
    return humanoid(s, t, [(112, 0), (50, .06), (24, .14)],
                    held=[(left, 70), (right, 70)], blade=((left | right) & (y > 78), y))


def barbarian(s, t, y, x):
    axe = ((y < 27) & (x >= 64)) | ((y >= 27) & (y < 46) & (x >= 68)) | ((y >= 46) & (x >= 79))
    return humanoid(s, t, [(108, 0), (64, .06), (42, .14)], held=[(axe, None)],
                    blade=(axe & (y < 44), x + y))


def skeleton_shield(s, t, y, x):
    cape = ((x < 20) & (y > 62) & (y < 90)) | ((x >= 29) & (x < 44) & (y > 78) & (y < 89))
    shield = (x >= 8) & (x <= 33) & (y > 19) & (y < 75) & (s[..., 2] > 180) & (s[..., 0] > 120)
    arm = (x >= 54) & (y < 40)
    return humanoid(s, t, [(68, 0), (38, .07), (15, .16)],
                    held=[(shield, 40), (arm, 30)], sway=[(cape, 62, 24, 2, 0)],
                    blade=(arm & (x > 64), x - y))


def skeleton_swords(s, t, y, x):
    arm = (x >= 38) & (y < 40)
    near = (x < 39) & (y > 14) & (y < 54) & (s[..., 2] > 200) & (s[..., 0] < 250) & (x + y > 40) & (x + y < 60)
    return humanoid(s, t, [(68, 0), (56, .07), (15, .16)], held=[(arm, 30)],
                    blade=((arm & (x > 46)) | near, x - y))


def cerberus(s, t, y, x):
    ears = ((x >= 18) & (x <= 31) & (y >= 31)) | ((x >= 117) & (x <= 126) & (y >= 31)) \
        | ((x >= 43) & (x <= 48) & (y >= 38)) | ((x >= 97) & (x <= 102) & (y >= 38))
    tail = ((y < 43) | ((x < 17) & (y < 47))) & ~ears
    tail &= ~((y >= 41) & ((x < 48) | (x > 97)) & (x >= 17))
    left, right = (x < 41) & ~tail & (y < 100), (x > 104) & ~tail & (y < 100)
    body = ~(tail | left | right)
    eyes = (s[..., 1] > 200) & (s[..., 0] < 190) & (y > 58) & (y < 76)
    s = s.copy()
    s[eyes, :3] = rint(s[eyes, :3] * (0.62 + 0.38 * wave(t, .5)))
    out = np.zeros_like(s)
    # tail: three lashes that swing further the farther they are from the root
    reach = np.clip(np.hypot(x - 73, (y - 41) * 1.3) / 60, 0, 1)
    phase = TAU * t / N - reach * 2.2
    seams = [(108, 0), (86, .08)]
    base = breath(*s.shape[:2], seams, t)
    over(out, warp(cut(s, tail), rint(2.6 * reach * np.sin(phase)),
                   rint(1.8 * reach * np.sin(phase + 1.2)) + at(seams, 41, t)))
    # side heads bob out of step with the body and each other
    for m, lag in ((left, .22), (right, .36)):
        over(out, warp(cut(s, m), 0 * base, 0 * base + int(rint(2 * wave(t, lag)))))
    over(out, warp(cut(s, body), 0 * base, base))
    heal(out, s)
    return out


def flyer(s, t, y, x):
    solid = s[..., 3] > 0
    wing = solid & (s[..., 2] > 140) & (s[..., 0] > 90) & ((x < 25) | (x > 46)) & (y > 19) \
        & ~((x > 12) & (x < 40) & (y < 29))  # eye glints share the wing colour
    out = np.zeros_like(s)
    squeeze = (1, .8, .58, .8)[t % 4]
    for side, hinge in ((x < 36, 25), (x > 36, 47)):
        m = wing & side
        full = cut(s, m)
        for r in np.flatnonzero(m.any(1)):  # paint wing behind the legs that cross it
            c = np.flatnonzero(m[r])
            for k in range(c[0], c[-1] + 1):
                if not m[r, k]:
                    full[r, k] = s[r, c[np.abs(c - k).argmin()]]
        sx = rint(hinge + (x - hinge) / squeeze)
        ok = (sx >= 0) & (sx < s.shape[1]) & side
        moved = np.zeros_like(s)
        moved[ok] = full[y[ok], sx[ok]]
        over(out, moved)
    body = cut(s, ~wing)
    legs = (y > 62) & ((x < 25) | (x > 49))
    dangle = rint(1.2 * np.clip((y - 62) / 30, 0, 1) * np.sin(TAU * t / N))
    over(out, warp(cut(body, legs), dangle * np.where(x < 36, 1, -1), 0 * y))
    over(out, cut(body, ~legs))
    lift = int(rint(4 * wave(t)))
    return warp(out, 0 * y, 0 * y - lift)


def smoke(s, t, y, x):
    band = y // 5 * 5
    embers = ((x > 127) & (x < 156) & (y < 26)) | ((x > 149) & (x < 173) & (y > 204) & (y < 228)) \
        | ((x < 24) & (y > 270) & (y < 287))
    glow = (s[..., 2] > 120) & (y < 58) & (x > 180) & (x < 232)
    s = s.copy()
    s[glow, :3] = rint(s[glow, :3] * (0.7 + 0.3 * wave(t, .5)))
    amp = 3 + 4 * band / 343
    dx = rint(amp * np.sin(TAU * t / N - band / 60))
    col = x // 5 * 5
    tail = np.clip((130 - col) / 130, 0, 1) * (y > 240)
    dy = rint(6 * tail * np.sin(TAU * t / N - col / 40))
    out = warp(cut(s, ~embers), dx, dy)
    over(out, warp(cut(s, embers), 0 * x, 0 * x + int(rint(4 * np.cos(TAU * t / N)))))
    heal(out, s)
    return out


# name: (function, (pad left, top, right, bottom))
SPRITES = {
    "templar": (templar, None), "ancestor-roman": (roman, None),
    "ancestor-macedonian": (macedonian, None), "ancestor-daggers": (daggers, None),
    "ancestor-barbarian": (barbarian, None), "enemy-skeleton-shield": (skeleton_shield, None),
    "enemy-skeleton-swords": (skeleton_swords, None), "cerberus": (cerberus, (0, 2, 0, 0)),
    "enemy-flyer": (flyer, (0, 4, 0, 0)), "enemy-smoke": (smoke, (8, 0, 8, 6)),
}


def frames(name):
    fn, pad = SPRITES[name]
    src = np.array(Image.open(IMG / f"{name}.png").convert("RGBA"))
    y, x = np.mgrid[:src.shape[0], :src.shape[1]]
    if pad:
        l, tp, r, b = pad
        src = np.pad(src, ((tp, b), (l, r), (0, 0)))
        y, x = np.mgrid[-tp:src.shape[0] - tp, -l:src.shape[1] - l]
    return [Image.fromarray(fn(src, t, y, x).astype("uint8")) for t in range(N)]


def bake(name):
    fs = frames(name)
    out = IMG / "idle" / f"{name}.webp"
    out.parent.mkdir(exist_ok=True)
    fs[0].save(out, save_all=True, append_images=fs[1:], duration=MS, loop=0,
               lossless=True, quality=80, method=4)
    return f"{name}: {fs[0].size[0]}x{fs[0].size[1]}, {out.stat().st_size // 1024} KB"


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        print(*pool.map(bake, sys.argv[1:] or SPRITES), sep="\n")
