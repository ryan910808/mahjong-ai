"""讀取其他三家「亮出來」的吃碰槓牌（1920x1080 實戰畫面）。只讀圖片，不做任何點擊。
座位（相對於自己）：1 = 下家（右邊）、2 = 對家（上方）、3 = 上家（左邊）
回傳每家依序的牌名（不分組；用 bot.group_melds 分組）。

做法：沿著副露排列的方向，找出連續的米白色區段（一段 = 一組副露，組與組之間有縫隙），
再依區段長度切成 3 或 4 張牌。不用固定座標，所以畫面位置差一點也沒關係。
"""
import numpy as np
from PIL import Image

import ponds as P
import recognizer as R
import vision as V

PITCH = {3: 41.7, 1: 41.7, 2: 50.0}
MAX_TILES = 16


def _runs(vals, thr, mingap):
    """vals = 沿軸每個位置的米白色比例。回傳連續區段 [(起, 迄)]，缺口 >= mingap 才分段。"""
    out, st, last, gap = [], None, None, 0
    for i, v in enumerate(list(vals) + [0.0] * (mingap + 1)):
        if v > thr:
            if st is None:
                st = i
            last, gap = i, 0
        elif st is not None:
            gap += 1
            if gap >= mingap:
                out.append((st, last))
                st = None
    return out


def _profile(a, seat):
    if seat == 2:
        return 400, [V._cream(a[118:165, x:x + 1]).mean() for x in range(400, 1345)], 6
    if seat == 3:
        return 112, [V._cream(a[y:y + 1, 205:245]).mean() for y in range(112, 760)], 5
    return 200, [V._cream(a[y:y + 1, 1645:1685]).mean() for y in range(200, 885)], 5


def tile_positions(a, seat, irregular=None):
    """每張副露牌的起點座標（沿軸方向），依『離起點最近的先』排序。"""
    base, prof, mingap = _profile(a, seat)
    pitch, out = PITCH[seat], []
    runs = _runs(prof, 0.15, mingap)

    def fits(L):
        n = int(round(L / pitch))
        return n if (3 <= n <= 4 and abs(L / n - pitch) <= 0.14 * pitch) else 0

    k = 0
    while k < len(runs):
        s0, e0 = runs[k]
        n = fits(e0 - s0 + 1)
        used = 1
        if not n:                                       # 一組副露中間被牌的陰影 / 凸出的牌切成兩三段（例如上家的九條）：相鄰幾段合起來剛好是 3 或 4 張，就當作同一組
            for extra in (1, 2):
                if k + extra < len(runs) and all(runs[k + j + 1][0] - runs[k + j][1] <= 22 for j in range(extra)):
                    n2 = fits(runs[k + extra][1] - s0 + 1)
                    if n2:
                        n, used, e0 = n2, extra + 1, runs[k + extra][1]
                        break
        seg = runs[k:k + used]
        k += used
        if not n:
            continue                                    # 不像整組副露
        if used == 1:
            L = e0 - s0 + 1
            w = L / n
            for j in range(n):
                out.append(int(round(base + s0 + w * j)))
        else:                                           # 被陰影切成幾段：每段依長度分到幾張牌，各段自己從段頭開始排（段與段之間的縫不算進牌裡）
            first_idx = len(out)
            tot = sum(e_ - s_ + 1 for s_, e_ in seg)
            w = tot / n
            left = n
            for idx_, (s_, e_) in enumerate(seg):
                m_ = left if idx_ == len(seg) - 1 else max(1, min(left - (len(seg) - 1 - idx_), int(round((e_ - s_ + 1) / w))))
                for j in range(m_):
                    out.append(int(round(base + s_ + (e_ - s_ + 1) / m_ * j)))
                left -= m_
            if irregular is not None:                   # 這組牌排列不規則（多半是加槓：第四張疊在被叫的那張上面）→ 記下來，讀不出來的牌補成同一種
                irregular.append((first_idx, len(out)))
    out.sort(reverse=(seat != 3))                      # 左邊由上往下；右邊由下往上、上方由右往左
    return out


def _box(seat, pos):
    if seat == 3:
        return (199, pos, 253, pos + 40)
    if seat == 1:
        return (1635, pos, 1691, pos + 40)
    return (pos + 1, 108, pos + 48, 158)


def _tight_box(a, seat, pos):
    """被叫來的那張常常會凸出來 / 歪一點：在這張牌的位置沿垂直方向重新找牌的真正範圍，回傳校正後的方框（找不到回傳 None）"""
    if seat == 2:
        reg = V._cream(a[90:180, pos + 6:pos + 42]).mean(axis=1)
        rows = np.where(reg > 0.5)[0]
        if len(rows) < 30:
            return None
        y0 = 90 + int(rows.min())
        return (pos + 1, y0, pos + 48, min(y0 + 50, 180))
    if seat == 3:
        reg = V._cream(a[pos + 6:pos + 34, 190:270]).mean(axis=0)
        cols = np.where(reg > 0.5)[0]
        if len(cols) < 30:
            return None
        x0 = 190 + int(cols.min())
        return (x0, pos, min(x0 + 54, 270), pos + 40)
    reg = V._cream(a[pos + 6:pos + 34, 1620:1710]).mean(axis=0)
    cols = np.where(reg > 0.5)[0]
    if len(cols) < 30:
        return None
    x0 = 1620 + int(cols.min())
    return (x0, pos, min(x0 + 56, 1710), pos + 40)


def _crop(rgb, seat, pos, box=None):
    c = P._normalize(rgb.crop(box or _box(seat, pos)))
    if seat == 2:
        return c.rotate(180).resize((86, 96), Image.BILINEAR)
    if seat == 3:
        return P._padded(c.rotate(90, expand=True), 0.06, 0.0, 0.0)
    return P._padded(c.rotate(270, expand=True), 0.06, 0.0, 0.0)


def _crop_upright(rgb, seat, pos, box=None):
    """牌是直立（沒有轉 90 度）顯示的副露：不旋轉，直接縮成 86x96。下家 / 上家平常是『原本直立的牌往左 / 往右轉 90 度』，
    遇到正面朝上直立的就走這條路。"""
    c = P._normalize(rgb.crop(box or _box(seat, pos)))
    return c.resize((86, 96), Image.BILINEAR)


def _read_tile(rgb, a, seat, pos, temps):
    """依序試：正常旋轉裁切 → 校正位置後再裁切；第一個有把握的就用，全部失敗回傳 None"""
    tid, name, _ = R.classify(_crop(rgb, seat, pos), temps)
    if tid is not None and tid >= 0:
        return tid, name
    tb = _tight_box(a, seat, pos)
    if tb is not None:
        tid, name, _ = R.classify(_crop(rgb, seat, pos, tb), temps)
        if tid is not None and tid >= 0:
            return tid, name
    return None, "?"


def read_opp_melds(img, temps):
    """回傳 {seat: [牌名...]}，讀不出的牌名為 '?'；沒有副露的座位是空 list。"""
    rgb = img.convert("RGB")
    a = np.array(rgb).astype(int)
    out = {}
    for seat in (1, 2, 3):
        names = []
        irr = []
        for pos in tile_positions(a, seat, irr)[:MAX_TILES]:
            tid, name = _read_tile(rgb, a, seat, pos, temps)
            names.append(name if tid is not None and tid >= 0 else "?")
        for a_, b_ in sorted(irr, reverse=True):                                   # 不規則（加槓）那組：已經讀到的牌只有一種、其餘讀不出來 → 全部補成那一種
            grp = names[a_:b_]
            known = {n for n in grp if n != "?"}
            if len(known) == 1 and len(grp) == 3:                  # 加槓：第四張疊在三張牌中間那張上面，所以畫面上只看得到 3 個位置 → 補成 4 張同一種
                names[a_:b_] = [next(iter(known))] * 4
        out[seat] = sanitize(fill_unknown(names))
    return out


def fill_unknown(names):
    """一組 3 張裡有 '?'：另外兩張一樣 → 一定是碰，補上；另外兩張是同花色差 1 或差 2 的順子牌 → 補成順子；
    4 張的槓只要有三張一樣也補上。"""
    ids = {n: i for i, n in enumerate(R.NAMES)}
    out, i = list(names), 0
    while i < len(out):
        step = 3
        if i + 4 <= len(out) and len([n for n in out[i:i + 4] if n != "?"]) >= 3 and len(set(n for n in out[i:i + 4] if n != "?")) == 1:
            step = 4
        g = out[i:i + step]
        known = [n for n in g if n != "?"]
        if len(g) == step and 0 < len(known) < len(g):
            if len(set(known)) == 1 and len(known) >= 2:
                out[i:i + step] = [known[0]] * step
            elif step == 3 and len(known) == 2:
                t = sorted(ids.get(n, -1) for n in known)
                if t[0] >= 0 and t[1] < 27 and t[0] // 9 == t[1] // 9:
                    if t[1] - t[0] == 1:                       # 例如 4 5 + ? → 3 或 6，不確定，保留 ?
                        pass
                    elif t[1] - t[0] == 2:                     # 例如 4 6 + ? → 一定是 5
                        mid = R.NAMES[t[0] + 1]
                        out[i:i + step] = [known[0], mid, known[1]] if ids[known[0]] < ids[known[1]] else [known[1], mid, known[0]]
        i += step
    return out


def _valid_group(g, ids):
    """一組 3 張必須是碰（三張一樣）或吃（同花色連續三張）；4 張必須一樣（槓）。"""
    if len(g) == 4:
        return len(set(g)) == 1
    if len(g) != 3:
        return False
    if len(set(g)) == 1:
        return True
    t = sorted(ids.get(n, -1) for n in g)
    return t[0] >= 0 and t[2] < 27 and t[0] // 9 == t[2] // 9 and t[1] == t[0] + 1 and t[2] == t[0] + 2


def sanitize(names):
    """過濾不合理的讀取：副露超過 5 組、或有明顯不成牌型的組就視為讀不到，回傳 []。
    含 '?' 的組只要已讀到的牌不矛盾就保留（全是 '?' 的組仍算一組副露，只是不知道是什麼牌）。"""
    if not names:
        return []
    ids = {n: i for i, n in enumerate(R.NAMES)}
    groups, i = [], 0
    while i < len(names):
        step = 4 if i + 4 <= len(names) and len(set(names[i:i + 4])) == 1 and names[i] != "?" else 3
        groups.append(names[i:i + step])
        i += step
    if len(groups) > 5:
        return []
    for g in groups:
        known = [n for n in g if n != "?"]
        if len(known) == len(g):
            if not _valid_group(g, ids):
                return []
        elif len(known) >= 2 and len(set(known)) > 1:
            t = sorted(ids.get(n, -1) for n in known)
            if t[0] < 0 or t[-1] >= 27 or t[0] // 9 != t[-1] // 9 or t[-1] - t[0] > 2:
                return []
    return names


class MeldTracker:
    """副露只會越來越多（同一把內）。每個座位保留『讀到最多張』的那次結果。新的一把要 reset()。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.names = {1: [], 2: [], 3: []}

    def update(self, read):
        for s in (1, 2, 3):
            old, new = self.names[s], list(read[s])
            if len(new) >= len(old):                          # 副露只會增加：新讀到的位置沿用，舊的位置如果這次讀不出來（'?'）就保留之前讀到的
                for k in range(len(old)):
                    if new[k] == "?" and old[k] != "?":
                        new[k] = old[k]
                self.names[s] = fill_unknown(new)
            elif "?" in old:                                   # 這次讀到的比較少（被蓋住）：只用來補之前讀不出來的位置
                merged = list(old)
                for k in range(len(new)):
                    if merged[k] == "?" and new[k] != "?":
                        merged[k] = new[k]
                self.names[s] = fill_unknown(merged)


if __name__ == "__main__":
    import sys
    temps = R.load_templates("templates")
    for f in sys.argv[1:]:
        r = read_opp_melds(Image.open(f), temps)
        print(f, {s: " ".join(v) or "-" for s, v in r.items()})
