# Copyright 2026 Sergei Akhmatdinov (sakhmatd)
# SPDX-License-Identifier: Apache-2.0
"""In-round pause menu (1P/2P PAUSE, Continue, Back) in English.

Shared by the Festival minigames (MGAME01/02/03/05), the exam fights
(SIKENGO1/2), the Hayato fight (SKHAY) and the arcade fight mode in the exe.
- Glyph strip: DAT2/OVER.TIZ, one 4bpp TIM 256x240 (pixels at 0x3c0, 128
  bytes per row). Cells are 24x12 at u 192-239, v 0-203 (17 rows x 2).
- String record: u8 width_cells, u8 count, count x (a, b, c), with
  u = (24a - 64) & 0xff, v = 12b, w = 24c. Screen x0 = (512 - 24*width)/2.
  Each file holds the records in one block followed by a 4-entry pointer
  table (1P title, 2P title, item 1, item 2).
- Title CLUT 28 (cyan), items CLUT 6 (yellow). Index 1 is the dark
  outline, 5-15 the face ramp (15 brightest).

Also the Solo Play hint line of the idle player's side (the arcade "join
in" message at the top of the character select, the episode card, the
loading screen and the fight). The exe draws it from the same sheet.
- Rect table: exe file 0x7408c, 12 records (u, v, w, h), one per message.
  The rect is centred in a 128 px box, so w <= 128. It is drawn at double
  height on the 480-line screens.
- Art: one line per 16 rows at x 0-127, v = 84-196. Each line uses rows
  v+2 to v+10: 8 rows of face (indices 3, 4, 5) and a shadow (index 7)
  one px right and down. CLUT 0.
- The sheet has an unused Latin line "PRESS START BUTTON" at v = 180.
  Records 1 and 5 are pointed at it. The other lines are set in its
  lettering: glyphs it holds are copied from it, the rest are HINT_NEW.
- The game draws the count digits itself, in 8 px cells from the digit
  row at v = 69. With x0 the left edge of the centred rect: message 10
  has hundreds, tens and ones at x0 - 8, x0 and x0 + 8. Message 11 (a
  count of 1) has the digit at x0 + 8 and its rect is drawn at x0 + 16.
  Message 3 has one digit at x0 + 16. HINTS reserves that space (lead)
  and pads the right side (tail) so that digit and text together sit at
  the box centre.

Reads tl/PAUSE.txt and private/unpacked/OVER.TIZ.lz. Patches the
private/build copies of SIKENGO1/2 (build_examgfx.py), SKHAY (nick.py) and
SLPS_012.40 (hook.py, build_title.py, build_sysmsg.py, build_fight.py), so
run it after those. MGAME01/02/03/05 come from private/build if present, else
from the disc. Writes private/build/OVER.TIZ (+ .lz). --png writes previews.
Facts: private/re/festprac/findings-A1.org.
"""
import sys, os, struct
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
import lz

TTF = '/usr/share/fonts/TTF/'
PIX, STRIDE = 0x3c0, 128
STRIP_U, STRIP_ROWS = 192, 17            # u 192-239, v 0-203
CW, CH = 24, 12
CLUT_TITLE, CLUT_ITEM = 28, 6
SECTORS = 9

# name: (base, block offset, block size, ptr table offset, file header)
FILES = {
    'MGAME01.BIN': (0x8009c000, 0x51c, 52, 0x550, 0),
    'MGAME02.BIN': (0x8009c000, 0xc8, 52, 0xfc, 0),
    'MGAME03.BIN': (0x8009c000, 0xc8, 52, 0xfc, 0),
    'MGAME05.BIN': (0x8009c000, 0x550, 52, 0x584, 0),
    'SKHAY.BIN': (0x8009c000, 0x2c, 52, 0x60, 0),
    'SIKENGO1.BIN': (0x8014c000, 0x2b8, 52, 0x2ec, 0),
    'SIKENGO2.BIN': (0x80174000, 0x2b8, 52, 0x2ec, 0),
    'SLPS_012.40': (0x80010000, 0x74974, 72, 0x749bc, 0x800),
}
# JP strings in the order of the pointer table; the exe's item 2 differs.
JP_OV = ['1Pポーズ', '2Pポーズ', 'つづける', '戻る']
JP_EXE = ['1Pポーズ', '2Pポーズ', 'つづける', 'モードメニューに戻る']

# Glyph style. cap: capital height in px, top: row of the cap top,
# xs: horizontal stretch (the menu runs in 512-wide mode), track: extra
# px between letters, grad: face index per cell row 0-11.
STYLE = dict(font='ariblk.ttf', cap=11, top=0, xs=1.5, track=1.0,
             shear=0.12, outline=8, shadow=(1, 1),
             grad=[15, 15, 15, 15, 15, 15, 14, 14, 14, 13, 13, 13])


def load_tl(path='tl/PAUSE.txt'):
    out, jp = {}, None
    for line in open(path, encoding='utf-8'):
        line = line.rstrip('\n')
        if line.startswith('JP: '): jp = line[4:]
        elif line.startswith('EN: ') and jp is not None: out[jp] = line[4:]; jp = None
    return out


def coverage(text, st, ss=8, trim=True):
    """Float coverage, 12 rows high, width trimmed to the ink if trim."""
    f0 = ImageFont.truetype(TTF + st['font'], 100)
    capb = f0.getbbox('H')
    size = st['cap'] * ss * 100 / (capb[3] - capb[1])
    f = ImageFont.truetype(TTF + st['font'], round(size))
    cb = f.getbbox('H')
    H = CH * ss
    W = int(sum(f.getlength(ch) for ch in text) + len(text) * st['track'] * ss / st['xs'] + 4 * ss)
    im = Image.new('L', (W, H))
    dr = ImageDraw.Draw(im)
    x = 2 * ss
    y = st['top'] * ss - cb[1]
    for ch in text:
        dr.text((x, y), ch, font=f, fill=255)
        x += f.getlength(ch) + st['track'] * ss / st['xs']
    im = im.resize((round(W * st['xs']), H), Image.LANCZOS)
    if st['shear']:
        k = st['shear']; w = im.width + int(k * H) + 1
        im = im.transform((w, H), Image.AFFINE, (1, k, -k * H, 0, 1, 0), Image.BICUBIC)
    w1 = (im.width + ss - 1) // ss
    big = Image.new('L', (w1 * ss, H)); big.paste(im, (0, 0))
    a = np.asarray(big.resize((w1, CH), Image.BOX), np.float32) / 255
    if not trim: return a
    cols = np.where(a.max(0) > 0.06)[0]
    return a[:, cols[0]:cols[-1] + 1] if len(cols) else a[:, :0]


def to_index(a, st, pad=3):
    """Coverage -> 4bpp indices with outline and shadow. Pads 3 px each side."""
    h, w = a.shape
    a = np.pad(a, ((0, 0), (pad, pad)))
    face = a >= 0.5
    ink = a >= 0.12
    out = np.zeros(a.shape, np.uint8)
    fp = np.ones((3, 3), bool) if st['outline'] == 8 else ndimage.generate_binary_structure(2, 1)
    ol = ndimage.binary_dilation(face, fp) if st['outline'] else np.zeros_like(face)
    dx, dy = st['shadow']
    sh = np.zeros_like(face)
    if dx or dy:
        src = ndimage.binary_dilation(face, fp) if st['outline'] else face
        sh[dy:, dx:] = src[:h - dy if dy else h, :a.shape[1] - dx]
    out[ol | sh] = 1
    g = np.array(st['grad'], np.float32)[:, None]
    # face: gradient index; edge pixels fall toward the dark end of the ramp
    idx = np.where(a >= 0.85, g, 5 + (g - 5) * np.clip((a - 0.12) / 0.73, 0, 1))
    out[ink] = np.clip(np.rint(idx[ink]), 5, 15).astype(np.uint8)
    return out


def place(g, cells=None, dx=0, text=''):
    """Centre index image g (cropped to its ink) in 24-px cells, moved by dx."""
    n = cells or -(-(g.shape[1] + 4) // CW)
    x = (n * CW - g.shape[1]) // 2 + dx
    if x < 0 or x + g.shape[1] > n * CW: raise ValueError(f'{text!r} does not fit {n} cells')
    out = np.zeros((CH, n * CW), np.uint8)
    out[:, x:x + g.shape[1]] = g
    return out


def crop(*gs):
    """Crop images of equal width to the union of their ink columns."""
    c = np.where(np.any([g.any(0) for g in gs], 0))[0]
    return [g[:, c[0]:c[-1] + 1] for g in gs]


def line_image(text, st, cells=None, dx=0):
    return place(crop(to_index(coverage(text, st), st))[0], cells, dx, text)


def title_images(tl, st):
    """'1P PAUSE' and '2P PAUSE' share every cell but the first, which must
    hold all of the digit. Returns (line 1P, line 2P, width in cells)."""
    t1, t2 = tl['1Pポーズ'], tl['2Pポーズ']
    assert t1[1:] == t2[1:], 'titles must differ only in the digit'
    g1, g2 = crop(*(to_index(coverage(t, st, trim=False), st) for t in (t1, t2)))
    n = -(-(g1.shape[1] + 4) // CW)
    for dx in sorted(range(-8, 9), key=abs):
        try: a, b = place(g1, n, dx, t1), place(g2, n, dx, t2)
        except ValueError: continue
        if (a[:, CW:] == b[:, CW:]).all(): return a, b, n
    raise ValueError('title digit does not fit in the first cell')


class Strip:
    """Packs pieces of 1 or 2 cells into the 17x2 cell strip."""
    def __init__(self):
        self.px = np.zeros((STRIP_ROWS * CH, 2 * CW), np.uint8)
        self.free = [[True, True] for _ in range(STRIP_ROWS)]
        self.cache = {}

    def put(self, img):
        c = img.shape[1] // CW
        key = img.tobytes()
        if key in self.cache: return self.cache[key]
        for b in range(STRIP_ROWS):
            for a in range(3 - c):
                if all(self.free[b][a:a + c]):
                    self.px[b * CH:(b + 1) * CH, a * CW:(a + c) * CW] = img
                    for k in range(a, a + c): self.free[b][k] = False
                    self.cache[key] = (a, b, c); return a, b, c
        raise ValueError('pause strip full')

    def pieces(self, img):
        """Split a line image into 2-cell pieces (+ one 1-cell piece)."""
        n = img.shape[1] // CW; out = []; x = 0
        while x < n:
            c = 2 if n - x >= 2 else 1
            sub = img[:, x * CW:(x + c) * CW]
            if c == 2 and not sub.any(): c = 1; sub = img[:, x * CW:(x + 1) * CW]
            out.append(self.put(sub)); x += c
        return out


def record(width, pieces):
    b = bytes([width, len(pieces)])
    for a, bb, c in pieces: b += bytes([a, bb, c])
    return b


def build_all(tl, st=STYLE):
    """Returns the strip pixels, the line images and the two record sets."""
    s = Strip()
    l1, l2, wt = title_images(tl, st)
    t1 = [s.put(l1[:, :CW])] + s.pieces(l1[:, CW:])
    t2 = [s.put(l2[:, :CW])] + s.pieces(l2[:, CW:])
    lines = {'title1': l1, 'title2': l2}
    recs = {}
    for k in ('つづける', '戻る', 'モードメニューに戻る'):
        img = line_image(tl[k], st)
        lines[k] = img
        recs[k] = record(img.shape[1] // CW, s.pieces(img))
    ov = [record(wt, t1), record(wt, t2), recs['つづける'], recs['戻る']]
    exe = [record(wt, t1), record(wt, t2), recs['つづける'], recs['モードメニューに戻る']]
    return s, lines, ov, exe


# ---- Solo Play hint line ----
HINT_TAB = 0x7408c                       # exe file offset of the rect table
HINT_DISC = bytes.fromhex('1854480b0074700b00a4580b0054600b1854480b0074700b'
                          '0064580b0094600b00c4500b4084280b0084400b1d840d0b')
HINT_H = 11
HINT_SRC_V = 180                         # "PRESS START BUTTON"
# Glyphs taken from that line: letter -> (x, cell width with the shadow).
HINT_SRC = {'P': (0, 7), 'R': (7, 7), 'E': (14, 6), 'S': (20, 7), 'T': (62, 6),
            'A': (48, 7), 'B': (70, 7), 'U': (77, 7), 'O': (96, 8), 'N': (104, 7)}
# Glyphs the line lacks, as sheet indices ('.' = 0), 9 rows each.
HINT_NEW = {
    'C': '.43347. 4377347 337.337 337.77. 337.... 337.337 4354347 7433477 .77777.',
    'G': '.43347. 4377347 337.337 337.77. 3373337 3377337 4354347 7433477 .77777.',
    'H': '337.337 337.337 337.337 3333337 3377337 337.337 337.337 337.337 777.777',
    'I': '337 337 337 337 337 337 337 337 777',
    'J': '....337 ....337 ....337 ....337 ....337 337.337 3344337 .43347. .7777..',
    'L': '337... 337... 337... 337... 337... 337... 333337 333337 777777',
    'M': '337....337 3337..3337 3333733337 3343734337 3374347337 3377377337 '
         '337.77.337 337....337 777....777',
    'W': '337....337 337....337 337.37.337 3374347337 3343734337 3333733337 '
         '3337773337 3377..7337 777....777',
    '!': '337 337 337 337 337 337 777 337 777',
}
HINT_SPACE = 4                           # blank px between words
# records, JP key, sheet row v, lead, tail. '#' in a key marks the count
# digits drawn by the game; the EN text then starts with '# '.
HINTS = [
    ((3,), 'あと#コインを入れて!', 84, 28, 16),
    ((6,), 'かかって来なさい!', 100, 0, 0),
    ((11,), '#勝', 100, 4, 24),
    ((0, 4), 'コインを入れて!', 116, 0, 0),
    ((10,), '#連勝中!', 132, 20, 8),
    ((9,), '挑戦者', 132, 0, 0),
    ((8,), 'ちょっと待って!', 196, 0, 0),
]


def hint_glyphs(px):
    """Letter -> 9-row index image (face and shadow)."""
    g = {}
    for ch, (x, w) in HINT_SRC.items():
        a = px[HINT_SRC_V + 2:HINT_SRC_V + 11, x:x + w].copy()
        # drop shadow pixels that belong to the neighbouring letter
        f = np.pad(np.isin(a, (3, 4, 5)), ((1, 0), (1, 0)))
        own = f[1:, :-1] | f[:-1, 1:] | f[:-1, :-1]
        a[(a == 7) & ~own] = 0
        g[ch] = a
    for ch, rows in HINT_NEW.items():
        g[ch] = np.array([[0 if c == '.' else int(c) for c in r] for r in rows.split()], np.uint8)
        assert g[ch].shape[0] == 9, ch
    return g


def hint_line(text, glyphs):
    """Index image of one line, 9 rows, letters set shadow to face."""
    words = []
    for word in text.split(' '):
        miss = [c for c in word if c not in glyphs]
        if miss: raise ValueError(f'hint {text!r}: no glyph for {"".join(miss)!r}')
        words.append(np.hstack([glyphs[c] for c in word]))
    gap = np.zeros((9, HINT_SPACE), np.uint8)
    out = [words[0]]
    for w in words[1:]: out += [gap, w]
    return np.hstack(out)


def build_hints(px, tl):
    """Repaints the hint lines in px. Returns {record: (u, v, w, h)} and
    {JP key: (record, rect)} for the previews."""
    glyphs = hint_glyphs(px)
    recs = {1: (0, HINT_SRC_V, 112, HINT_H), 5: (0, HINT_SRC_V, 112, HINT_H)}
    lines = {}
    nxt = {}
    for nums, jp, v, lead, tail in HINTS:
        en = tl[jp]
        if '#' in jp:
            if not en.startswith('# '): raise ValueError(f'hint {jp}: EN must start with "# "')
            en = en[2:]
        img = hint_line(en, glyphs)
        if v not in nxt:
            if not np.isin(px[v:v + HINT_H, :128], (0, 3, 4, 5, 6, 7)).all():
                raise ValueError(f'hint row {v}: other art in the row')
            px[v:v + HINT_H, :128] = 0
            nxt[v] = 0
        u, w = nxt[v], lead + img.shape[1] + tail
        if u + w > 128: raise ValueError(f'hint row {v}: {en!r} ends at x {u + w} > 128')
        px[v + 2:v + 11, u + lead:u + lead + img.shape[1]] = img
        nxt[v] = u + w + 2
        for n in nums: recs[n] = (u, v, w, HINT_H)
        lines[jp] = (nums[0], recs[nums[0]])
    return recs, lines


def patch_hint_table(d, disc, recs):
    if disc[HINT_TAB:HINT_TAB + 48] != HINT_DISC: raise ValueError('hint rect table not at 0x7408c')
    for n, r in recs.items(): d[HINT_TAB + 4 * n:HINT_TAB + 4 * n + 4] = bytes(r)


def tim_load():
    return bytearray(open('private/unpacked/OVER.TIZ.lz', 'rb').read())


def tim_px(d):
    raw = np.frombuffer(bytes(d[PIX:PIX + STRIDE * 240]), np.uint8).reshape(240, STRIDE)
    px = np.empty((240, 256), np.uint8); px[:, 0::2] = raw & 15; px[:, 1::2] = raw >> 4
    return px


def tim_store(d, px):
    d[PIX:PIX + STRIDE * 240] = (px[:, 0::2] | (px[:, 1::2] << 4)).astype(np.uint8).tobytes()


def patch_block(d, name, recs):
    base, off, size, ptab, hdr = FILES[name]
    blob = b''; ptrs = []
    for r in recs:
        ptrs.append(base + off - hdr + len(blob)); blob += r
    if len(blob) > size: raise ValueError(f'{name}: records {len(blob)} > {size} bytes')
    d[off:off + size] = blob + bytes(size - len(blob))
    for i, p in enumerate(ptrs): struct.pack_into('<I', d, ptab + 4 * i, p)
    return len(blob)


def check_block(d, disc, name):
    """The block and pointer table must hold the disc bytes or our output."""
    base, off, size, ptab, hdr = FILES[name]
    a, b = d[off:ptab + 16], disc[off:ptab + 16]
    if a == b: return 'disc'
    p = struct.unpack_from('<I', d, ptab)[0]
    if p == base + off - hdr: return 'ours'
    raise ValueError(f'{name}: pause block changed by another tool')


def main():
    png = '--png' in sys.argv
    check = '--check' in sys.argv
    tl = load_tl()
    s, lines, ov, exe = build_all(tl)
    used = sum(not f for row in s.free for f in row)
    d = tim_load(); px = tim_px(d)
    px[0:STRIP_ROWS * CH, STRIP_U:STRIP_U + 2 * CW] = s.px
    hrecs, hlines = build_hints(px, tl)
    tim_store(d, px)
    comp = lz.compress(bytes(d))
    if len(comp) > SECTORS * 2048: raise ValueError(f'OVER.TIZ {len(comp)} bytes > {SECTORS} sectors')
    for k, img in lines.items():
        w = img.shape[1]; x0 = (512 - w) // 2
        box = (112, 400) if k == 'モードメニューに戻る' else (148, 364)
        ink = np.where(img.any(0))[0]
        if x0 + ink[0] < box[0] + 4 or x0 + ink[-1] > box[1] - 4:
            raise ValueError(f'{k}: ink x {x0 + ink[0]}-{x0 + ink[-1]} outside box {box}')
    out = {}
    for name in FILES:
        src = 'private/disc/' + ('' if name.startswith('SLPS') else 'DAT1/') + name
        disc = open(src, 'rb').read()
        bp = 'private/build/' + name
        if not name.startswith('MGAME0') and not os.path.exists(bp):
            raise SystemExit(f'{bp} missing: run the earlier build steps first')
        d2 = bytearray(open(bp if os.path.exists(bp) else src, 'rb').read())
        check_block(d2, disc, name)
        n = patch_block(d2, name, exe if name.startswith('SLPS') else ov)
        if name.startswith('SLPS'): patch_hint_table(d2, disc, hrecs)
        out[name] = d2
    if not check:
        open('private/build/OVER.TIZ.lz', 'wb').write(d)
        open('private/build/OVER.TIZ', 'wb').write(comp)
        for name, d2 in out.items(): open('private/build/' + name, 'wb').write(d2)
    if png: previews(s, lines); hint_previews(px, hlines)
    print(f'pause: {used} of {2 * STRIP_ROWS} cells, OVER.TIZ {len(comp)} bytes '
          f'({-(-len(comp) // 2048)} sectors), records ov {sum(map(len, ov))} '
          f'exe {sum(map(len, exe))} bytes, hint records {len(hrecs)}'
          + (' (check only)' if check else ''))


def clut(d, c):
    v = np.array(struct.unpack_from('<16H', d, 0x14 + 32 * c))
    rgb = np.stack([(v & 31) << 3, (v >> 5 & 31) << 3, (v >> 10 & 31) << 3], -1)
    return rgb.astype(np.float32), v


def draw(bg, img, x, y, d, c, bright=0x80):
    """Draw an index image like the GPU: index 0 / colour 0 transparent."""
    rgb, v = clut(d, c)
    sub = bg[y:y + img.shape[0], x:x + img.shape[1]]
    m = (img > 0) & (v[img] != 0)
    sub[m] = np.minimum(rgb[img][m] * bright / 0x80, 255)


def screen(lines, d, exe=False, sel=1, player=1):
    """Pause screen mock-up on the real Home Run Derby frame (e2/s005)."""
    bg = np.asarray(Image.open('private/re/festprac/e2/s005.png').convert('RGB'), np.float32).copy()
    x0, x1 = (112, 400) if exe else (148, 364)
    bg[90:151, x0:x1 + 1] = (240, 240, 240)
    bg[92:149, x0 + 1:x1] = (0, 0, 64)
    bg[112 + 16 * (sel - 1):128 + 16 * (sel - 1), x0 + 13:x1 - 12] = (0, 0, 192)
    t = lines['title1' if player == 1 else 'title2']
    draw(bg, t, (512 - t.shape[1]) // 2, 98, d, CLUT_TITLE)
    for i, k in enumerate(('つづける', 'モードメニューに戻る' if exe else '戻る')):
        im = lines[k]
        draw(bg, im, (512 - im.shape[1]) // 2, 114 + 16 * i, d, CLUT_ITEM, 0x80 if sel == i + 1 else 0x40)
    return bg


def previews(s, lines, out='private/re/festprac/pause'):
    os.makedirs(out, exist_ok=True)
    d = tim_load()
    a = screen(lines, d)[84:156, 100:412]
    b = screen(lines, d, exe=True, sel=2, player=2)[84:156, 100:412]
    Image.fromarray(np.vstack([a, b]).astype(np.uint8)).save(out + '/preview.png')
    rgb, _ = clut(d, CLUT_ITEM)
    Image.fromarray(rgb[s.px].astype(np.uint8)).resize((96 * 2, 204 * 2), Image.NEAREST).save(out + '/strip.png')


def hint_box(px, d, bg, rec, n=None, count=0):
    """Draws one hint message on bg (22 x 128 RGB) like the exe: the rect
    centred in 128 px at double height, then the count digits."""
    u, v, w, h = rec
    x0 = (128 - w) // 2
    def put(x, u, v, w, h):
        a, b = max(x, 0), min(x + w, 128)
        draw(bg, np.repeat(px[v:v + h, u + a - x:u + b - x], 2, 0), a, 0, d, 0)
    put(x0 + (16 if n == 11 else 0), u, v, w, h)
    cells = {3: [(16, count % 10)], 11: [(8, 1)],
             10: [(-8, count // 100), (0, count // 10 % 10), (8, count % 10)]}.get(n, [])
    for i, (dx, dig) in enumerate(cells):
        if n == 10 and dig == 0 and count < 10 ** (2 - i): continue   # leading zero
        put(x0 + dx, 8 * ((dig + 9) % 10), 69, 8, 11)


def hint_previews(px, hlines, out='private/re/festprac/pause'):
    """Sheet before and after, and each message as drawn (hint.png)."""
    os.makedirs(out, exist_ok=True)
    d = tim_load(); px0 = tim_px(d)
    def sheet(p):
        a = np.full((128, 128, 3), 48, np.float32)
        draw(a, p[80:208, :128], 0, 0, d, 0)
        return a
    bgp = out + '/hint_bg.png'           # 128 x 22 crop behind the line, if present
    bg0 = (np.asarray(Image.open(bgp).convert('RGB'), np.float32) if os.path.exists(bgp)
           else np.full((22, 128, 3), 48, np.float32))
    msgs = [(1, (0, HINT_SRC_V, 112, HINT_H), 0)]
    for jp, (n, rec) in hlines.items():
        msgs.append((n, rec, 2 if n == 3 else 3))
        if n == 10: msgs.append((n, rec, 12))
    cols = np.zeros((128, 264, 3), np.float32)
    for i, (n, rec, count) in enumerate(sorted(msgs)):
        b = bg0.copy(); hint_box(px, d, b, rec, n, count)
        y, x = 2 + 25 * (i % 5), 2 + 132 * (i // 5)
        cols[y:y + 22, x:x + 128] = b
    im = np.hstack([sheet(px0), sheet(px), cols]).astype(np.uint8)
    Image.fromarray(im).save(out + '/hint.png')


if __name__ == '__main__':
    main()
