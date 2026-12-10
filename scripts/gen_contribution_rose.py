"""Render a GitHub contribution calendar as a dense dithered ASCII flower."""
import base64, json, math, sys

import numpy as np

W, H = 840, 730
COLS, ROWS = 96, 58
CW, CH = 8.75, 12.0
CX, CY = 420.0, 250.0
R = 215.0
CX_STEM = 420.0

ramp = "@%#&*+=~-:. "
palette = [
    (0.16, '#131a38'),
    (0.30, '#22306e'),
    (0.46, '#3b5bdb'),
    (0.60, '#5c7cfa'),
    (0.72, '#8ea6ff'),
    (0.85, '#c3d0ff'),
    (9.99, '#eef2ff'),
]
purple = '#9775fa'
level_v = [0.0, 0.42, 0.62, 0.82, 1.0]


def field_from_calendar(cal):
    weeks = cal['weeks']
    F = np.zeros((len(weeks), 7))
    for i, wk in enumerate(weeks):
        for j, day in enumerate(wk['contributionDays'][:7]):
            c = day['contributionCount']
            if c == 0:
                lv = 0
            elif c <= 2:
                lv = 1
            elif c <= 5:
                lv = 2
            elif c <= 9:
                lv = 3
            else:
                lv = 4
            F[i, j] = level_v[lv]
    return F


def sample_field(F, week_f, day_f):
    n = F.shape[0]
    wa = week_f % n
    i0 = int(math.floor(wa)) % n
    i1 = (i0 + 1) % n
    fw = wa - math.floor(wa)
    da = min(max(day_f, 0.0), 6.0)
    d0 = int(da)
    d1 = min(d0 + 1, 6)
    fd = da - d0
    return (F[i0, d0] * (1 - fw) * (1 - fd) + F[i1, d0] * fw * (1 - fd)
            + F[i0, d1] * (1 - fw) * fd + F[i1, d1] * fw * fd)


def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def render(cal, total, out_path):
    rng = np.random.default_rng(7)
    fine = rng.random((ROWS, COLS)) * 0.12 - 0.06
    c1 = np.kron(rng.random((ROWS // 6 + 1, COLS // 9 + 1)), np.ones((6, 9)))[:ROWS, :COLS] * 0.14 - 0.07
    noise = fine + c1
    purple_noise = np.kron(rng.random((ROWS // 5 + 1, COLS // 7 + 1)), np.ones((5, 7)))[:ROWS, :COLS]
    F = field_from_calendar(cal)

    px = (np.arange(COLS) + 0.5) * CW
    py = 14 + (np.arange(ROWS) + 0.5) * CH
    X, Y = np.meshgrid(px, py)

    L = np.zeros((ROWS, COLS))
    tint = np.zeros((ROWS, COLS))
    dx, dy = X - CX, Y - CY
    rr = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)

    in_bloom = rr <= R
    week_f = (th / (2 * math.pi)) * F.shape[0] + 0.5
    day_f = (rr / R) * 7 - 0.5
    vf = np.zeros((ROWS, COLS))
    for j in range(ROWS):
        for i in range(COLS):
            if in_bloom[j, i]:
                vf[j, i] = max(
                    sample_field(F, week_f[j, i] + dw, day_f[j, i] + dd)
                    for dw in (-0.7, 0.0, 0.7)
                    for dd in (-0.4, 0.0, 0.4)
                )
    petals = 0.10 * (np.abs(np.cos(6 * th)) ** 2.0)
    L[in_bloom] = np.clip(np.maximum(vf[in_bloom], 0.12 + 0.10 * (noise[in_bloom] + 0.5)) + petals[in_bloom] + noise[in_bloom] * 0.5, 0, 1)
    tint[in_bloom] = purple_noise[in_bloom]

    rim = (rr > R - 7) & (rr <= R)
    L[rim] = 0.26 + noise[rim] * 0.5

    stem = (np.abs(X - CX_STEM) < 4.5) & (Y > CY + R) & (Y < 660)
    L[stem] = np.clip(0.28 + noise[stem] * 0.6 - 0.08 * np.exp(-((X[stem] - CX_STEM) / 1.8) ** 2), 0, 1)
    for sx, sy in [(-70, CY + R + 55), (70, CY + R + 85)]:
        ex, ey = X - (CX_STEM + sx), Y - sy
        leaf = (ex / 52) ** 2 + (ey / 13) ** 2 <= 1.0
        L[leaf] = np.clip(0.30 - 0.14 * (np.abs(ey[leaf]) / 13) + 0.10 * np.exp(-(ey[leaf] / 3.5) ** 2) + noise[leaf] * 0.6, 0, 1)

    chars = np.empty((ROWS, COLS), dtype='<U1')
    idx = np.clip(((1.0 - L) * (len(ramp) - 1)).astype(int), 0, len(ramp) - 1)
    for r_ in range(len(ramp)):
        chars[idx == r_] = ramp[r_]
    chars[L <= 0.02] = ' '

    C = np.empty((ROWS, COLS), dtype='<U7')
    bounds = [p[0] for p in palette]
    color_idx = np.searchsorted(bounds, L, side='left')
    for i, (_, hexc) in enumerate(palette):
        C[color_idx == i] = hexc
    C[(purple_noise > 0.86) & (L > 0.30) & (L < 0.72)] = purple

    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="Contribution rose">',
         '<defs>',
         '<linearGradient id="shimGrad" x1="0" y1="0" x2="1" y2="0" gradientTransform="rotate(15 0.5 0.5)">',
         '<stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="0.45" stop-color="#fff" stop-opacity="0"/>',
         '<stop offset="0.5" stop-color="#fff" stop-opacity="0.8"/><stop offset="0.55" stop-color="#fff" stop-opacity="0"/>',
         '<stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>',
         '<mask id="shim" maskUnits="userSpaceOnUse" x="-840" y="0" width="2520" height="730">',
         '<rect x="-840" y="0" width="840" height="730" fill="url(#shimGrad)">',
         '<animateTransform attributeName="transform" type="translate" from="0 0" to="1680 0" dur="6s" repeatCount="indefinite"/></rect></mask>',
         '</defs>',
         '<rect width="840" height="730" fill="#000000"/>']

    def emit(color_arr, mask_attr=None):
        m = f' mask="{mask_attr}"' if mask_attr else ''
        out = [f'<g{m}>']
        for j in range(ROWS):
            rc, rch = color_arr[j], chars[j]
            if not (rch != ' ').any():
                continue
            yline = 14 + (j + 1) * CH - 2.5
            parts = []
            i = 0
            while i < COLS:
                if rch[i] == ' ':
                    i += 1
                    continue
                col = rc[i]
                j2 = i
                while j2 < COLS and rch[j2] != ' ' and rc[j2] == col:
                    j2 += 1
                seg = ''.join(rch[i:j2])
                if col == '#131a38':
                    parts.append(esc(seg))
                else:
                    parts.append(f'<tspan fill="{col}">{esc(seg)}</tspan>')
                i = j2
            out.append(f'<text x="2" y="{yline:.1f}" xml:space="preserve" font-family="\'Courier New\', monospace" font-size="13" fill="#131a38">{"".join(parts)}</text>')
        out.append('</g>')
        return out

    p += emit(C)
    white = np.full((ROWS, COLS), '#ffffff', dtype='<U7')
    p += emit(white, 'shim')

    p.append(f'<text x="420" y="706" text-anchor="middle" font-family="\'Courier New\', monospace" font-size="14" fill="#8b949e">$ {total} contributions this year<tspan fill="#e6edf3">_<animate attributeName="opacity" values="1;0;1" dur="1.2s" repeatCount="indefinite"/></tspan></text>')
    p.append('</svg>')
    body = '\n'.join(p)
    import xml.dom.minidom
    xml.dom.minidom.parseString(body)
    with open(out_path, 'w') as f:
        f.write(body)
    print(f'wrote {out_path} ({len(body)} bytes)')


if __name__ == '__main__':
    data = json.load(open(sys.argv[1]))
    cal = data['data']['user']['contributionsCollection']['contributionCalendar']
    render(cal, cal['totalContributions'], sys.argv[2])
