# Copyright 2026 Sergei Akhmatdinov (sakhmatd)
# SPDX-License-Identifier: Apache-2.0
"""Add the translation credit to the title screen (DAT2/TITLE.BIZ).

TITLE.BIZ (decompressed) holds one 8bpp TIM at 0x6000: CLUT (512,480)
256x1, pixels 512x480 at VRAM (512,0), shown 1:1 on the 512x480 title
screen. The logo and the "(C)CAPCOM ..." line are part of this picture;
"PRESS START BUTTON" is a sprite drawn over it. The credit is drawn into
the picture inside the title-safe area, centred under the logo, in the
picture's own CLUT (nearest colour). The file is recompressed from the
original disc copy, so reruns give the same output.

Writes private/build/TITLE.BIZ (+ .lz). No exe change; independent of the
other build scripts.
"""
import sys, os, struct
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import lz, burst

VERSION = '1.2'                         # release version shown in the credit
CREDIT = f'v{VERSION} EN by sakhmatd'

SRC = 'private/unpacked/TITLE.BIZ.lz'
SLOT = 88 * 2048                        # disc allocation of TITLE.BIZ
TIM = 0x6000
CLUT = TIM + 20                         # 256 entries
PIX = 0x6220                            # 512 bytes per row, 480 rows
W, H = 512, 480
ARIAL = '/usr/share/fonts/TTF/arialbd.ttf'

# Screen layout around the credit (512x480, rows and columns inclusive).
# The lower logo line spans x 99-410 and its body ends at row 357. Two
# outline spikes hang below it: x 212-224 down to row 385 and x 333-342
# down to row 373. "PRESS START BUTTON" covers x 121-391, rows 396-411,
# and the copyright ink covers x 26-480, rows 432-445.
LOGO_X0, LOGO_X1 = 99, 410
SAFE = (48, 40, 463, 439)               # title-safe box: x0, y0, x1, y1

# Variants (the preview script in private/re/titlescreen/ draws them all).
# x: 'c' centres on the logo, a number is the left edge of the ink.
# top: first row of cap height.
# fg: grey level or (r, g, b). shadow: strength of the 1 px drop shadow.
# outline: strength of the 1 px dark rim on all sides. keep: pixels whose
# colour spread (max - min channel) reaches this value are not repainted;
# the crowd art is grey, the logo is not.
STYLES = {
    # Between the press-start line and the copyright. Caps on rows 417-424
    # leave 7 clear rows to the yellow ink above (ends at row 409) and 7
    # from the baseline to the copyright.
    'low':    dict(text=CREDIT, size=11, x='c', top=417, fg=200, outline=0.75),
    'lowsh':  dict(text=CREDIT, size=11, x='c', top=417, fg=184, shadow=0.8),
    'lowlong': dict(text=f'English translation v{VERSION} by sakhmatd', size=10,
                    x='c', top=418, fg=200, outline=0.75),
    # Between the logo and the press-start line. With the ink at x 200 the
    # left spike (x 221-224 from row 377) falls in the word gap after the
    # version. 'pocket' sits beside the spike, 29 px right of centre.
    'mid':    dict(text=CREDIT, size=11, x='c', top=377, fg=200, outline=0.75,
                   keep=40),
    'pocket': dict(text=CREDIT, size=11, x=229, top=376, fg=200, outline=0.75),
}
DEFAULT = 'low'


def load():
    d = bytearray(open(SRC, 'rb').read())
    assert struct.unpack_from('<II', d, TIM) == (0x10, 9)
    assert struct.unpack_from('<IHHHH', d, PIX - 12) == (12 + W * H, 512, 0, 256, 480)
    clut = np.frombuffer(bytes(d[CLUT:CLUT + 512]), '<u2')
    pal = np.stack([(clut & 31) << 3, (clut >> 5 & 31) << 3, (clut >> 10 & 31) << 3], -1)
    px = np.frombuffer(bytes(d[PIX:PIX + W * H]), np.uint8).reshape(H, W).copy()
    return d, pal.astype(float), px


def text_mask(text, size, font=ARIAL):
    """Anti-aliased coverage (0..1) cropped to the ink, and the cap top row
    offset inside the crop."""
    f = ImageFont.truetype(font, size)
    m = Image.new('L', (W, 3 * size)); dr = ImageDraw.Draw(m)
    dr.text((4, size), text, font=f, fill=255)
    a = np.array(m, float) / 255
    ys, xs = np.where(a > 0)
    cap = Image.new('L', (W, 3 * size)); ImageDraw.Draw(cap).text((4, size), 'H', font=f, fill=255)
    cy = np.where(np.array(cap) > 127)[0].min()
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1], int(cy - ys.min())


def paint(pal, px, text, size, x, top, fg, shadow=0.0, outline=0.0, keep=0,
          font=ARIAL):
    """Draw text into the 8bpp picture px (in place) with nearest CLUT
    colours. Returns the changed box (x, y, w, h)."""
    a, capoff = text_mask(text, size, font)
    h, w = a.shape
    x0 = (LOGO_X0 + LOGO_X1 + 1 - w) // 2 if x == 'c' else x
    y0 = top - capoff
    # Work on the ink box plus a 1 px border for the rim and the shadow.
    A = np.zeros((h + 2, w + 2)); A[1:-1, 1:-1] = a
    Sh = np.zeros_like(A); Sh[2:, 2:] = a                 # down-right
    Rim = np.zeros_like(A)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            Rim[dy:dy + h, dx:dx + w] = np.maximum(Rim[dy:dy + h, dx:dx + w], a)
    dark = np.maximum(shadow * Sh, outline * Rim)
    reg = px[y0 - 1:y0 + h + 1, x0 - 1:x0 + w + 1]
    col = pal[reg] * (1 - dark[..., None])
    col = col * (1 - A[..., None]) + np.asarray(fg, float) * A[..., None]
    touched = (A > 0) | (dark > 0)
    if keep:                        # leave the coloured logo pixels alone
        old = pal[reg]
        touched &= (old.max(-1) - old.min(-1)) < keep
    d2 = ((col[..., None, :] - pal[None, None]) ** 2).sum(-1)
    new = d2.argmin(-1).astype(np.uint8)
    reg[touched] = new[touched]
    ys, xs = np.where(touched)
    return (int(x0 - 1 + xs.min()), int(y0 - 1 + ys.min()),
            int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))


def build(style=DEFAULT):
    d, pal, px = load()
    box = paint(pal, px, **STYLES[style])
    x0, y0, x1, y1 = SAFE
    assert x0 <= box[0] and box[0] + box[2] - 1 <= x1, box
    assert y0 <= box[1] and box[1] + box[3] - 1 <= y1, box
    d[PIX:PIX + W * H] = px.tobytes()
    c = lz.compress(bytes(d), chain=4096, burst=0x1600)
    out, _ = lz.decompress(c)
    assert out == bytes(d)
    peak = max(burst.bursts(c).values())
    problems = 0
    if len(c) > SLOT: print(f'TITLE.BIZ: {len(c)} bytes > slot {SLOT}'); problems += 1
    if peak > 0x1600: print(f'TITLE.BIZ: burst {peak:#x} > 0x1600'); problems += 1
    open('private/build/TITLE.BIZ.lz', 'wb').write(d)
    open('private/build/TITLE.BIZ', 'wb').write(c)
    print(f'TITLE: "{STYLES[style]["text"]}" at {box}, compressed {len(c)} bytes '
          f'(slot {SLOT}), burst {peak:#x}, {problems} problems')
    return problems


if __name__ == '__main__':
    sys.exit(1 if build(sys.argv[1] if len(sys.argv) > 1 else DEFAULT) else 0)
