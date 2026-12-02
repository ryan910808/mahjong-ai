"""牌河辨識與「剛被打出的牌」判斷（1920x1080 實戰畫面）。只讀取圖片，不做任何點擊。
座位（相對於自己）：0 = 自己（下方）、1 = 下家（右邊）、2 = 對家（上方）、3 = 上家（左邊）
"""
import numpy as np
from PIL import Image

import recognizer as R
import vision as V

CREAM_TARGET = np.array([247.0, 243.0, 231.0], np.float32)
MAX_PER_POND = 30


def _normalize(img):
    a = np.array(img).astype(np.float32)
    p = np.percentile(a.reshape(-1, 3), 80, axis=0)
    return Image.fromarray(np.clip(a * (CREAM_TARGET / p), 0, 255).astype(np.uint8))


def _padded(crop, px, py, sy):
    w, h = crop.size
    W, H = int(round(w / (1 - 2 * px))), int(round(h / (1 - 2 * py)))
    can = Image.new("RGB", (W, H), tuple(int(v) for v in CREAM_TARGET))
    can.paste(crop, ((W - w) // 2, int((H - h) / 2 + sy * H)))
    return can.resize((86, 96), Image.BILINEAR)


PER_ROW = 10               # 每排最多 10 張，滿了換下一排（下一排比較靠近桌子中央）
ROW_STEP = 63              # 排與排的間距（像素）


def pond_box(seat, i):
    """第 i 張牌（0 = 最先出現的位置）的畫面方框；每排 10 張，第 11 張起換排"""
    r, j = divmod(i, PER_ROW)
    if seat == 0:
        x = 677 + 57 * j
        y = 714 - ROW_STEP * r
        return (x + 1, y, x + 54, y + 57)
    if seat == 2:
        x = 1187 - 57 * j
        y = 259 + ROW_STEP * r
        return (x + 1, y, x + 54, y + 57)
    if seat == 3:
        y = 291 + 47 * j
        x = 367 + 70 * r
        return (x, y, x + 63, y + 46)
    y = 716 - 47 * j                                  # seat == 1
    x = 1465 - 70 * r
    return (x, y, x + 63, y + 46)


def classify_pond_tile(rgb, seat, i, temps):
    box = pond_box(seat, i)
    crop = _normalize(rgb.crop(box))
    if seat == 0:
        c = crop.resize((86, 96), Image.BILINEAR)
    elif seat == 2:
        c = crop.rotate(180).resize((86, 96), Image.BILINEAR)
    elif seat == 3:
        c = _padded(crop.rotate(90, expand=True), 0.06, 0.0, 0.04)
    else:
        c = _padded(crop.rotate(270, expand=True), 0.06, 0.0, 0.04)
    return R.classify(c, temps)


def classify_pond_full(rgb, seat, i, temps):
    """同 classify_pond_tile，但多回傳候選牌 [(牌編號, 差距)]（由像到不像）。回傳 (牌編號或 None, 差距, 領先差距, 候選)"""
    box = pond_box(seat, i)
    crop = _normalize(rgb.crop(box))
    if seat == 0:
        c = crop.resize((86, 96), Image.BILINEAR)
    elif seat == 2:
        c = crop.rotate(180).resize((86, 96), Image.BILINEAR)
    elif seat == 3:
        c = _padded(crop.rotate(90, expand=True), 0.06, 0.0, 0.04)
    else:
        c = _padded(crop.rotate(270, expand=True), 0.06, 0.0, 0.04)
    tid, _name, d1, margin, _lab, cands = R.classify_full(c, temps)
    if tid is not None and tid < 0:
        tid = None
    return tid, d1, margin, cands


def occupied(a, box):
    x0, y0, x1, y1 = box
    return V._cream(a[y0:y1, x0:x1]).mean() > 0.40


def read_ponds(img, temps):
    """回傳 (counts, names)：counts[seat][牌編號] = 張數；names[seat] = 依序讀到的牌名（讀不出是 '?'）"""
    rgb = img.convert("RGB")
    a = np.array(rgb).astype(int)
    counts = [[0] * 34 for _ in range(4)]
    names = [[] for _ in range(4)]
    for seat in range(4):
        for i in range(MAX_PER_POND):
            if not occupied(a, pond_box(seat, i)):
                break
            tid, name, _ = classify_pond_tile(rgb, seat, i, temps)
            names[seat].append(name)
            if tid is not None and tid >= 0:
                counts[seat][tid] += 1
    return counts, names


# ---------------------------------------------------------------- 剛被打出的牌（橘色箭頭指著的那張）
def find_arrow(img):
    """找桌面中央區域的橘色圓錐箭頭（指向剛被打出的牌），回傳中心 (x, y)；找不到回傳 None。"""
    a = np.array(img.convert("RGB")).astype(int)
    x0, y0, x1, y1 = 420, 250, 1500, 810
    reg = a[y0:y1, x0:x1]
    m = (reg[..., 0] > 205) & (reg[..., 1] > 130) & (reg[..., 1] < 205) & (reg[..., 2] > 20) & (reg[..., 2] < 110)
    m[660 - y0:870 - y0, 1000 - x0:1400 - x0] = False      # 吃碰槓按鈕（金色）的範圍不算
    ys, xs = np.where(m)
    if len(xs) < 250:
        return None
    return int(xs.mean()) + x0, int(ys.mean()) + y0


def last_discard(img, temps):
    """判斷剛被打出的是誰打的、哪一張。回傳 (相對座位, 牌編號, 牌名) 或 None。"""
    arrow = find_arrow(img)
    if arrow is None:
        return None
    ax, ay = arrow
    rgb = img.convert("RGB")
    a_ = np.array(rgb).astype(int)
    best = None                                            # 箭頭最靠近『有牌的位置』的那一張
    for sd in range(4):
        for k in range(MAX_PER_POND):
            bx = pond_box(sd, k)
            if not occupied(a_, bx):
                break
            cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
            dist = (cx - ax) ** 2 + (cy - ay) ** 2
            if best is None or dist < best[0]:
                best = (dist, sd, k)
    if best is None:
        return None
    _, seat, i = best
    tid, name, _ = classify_pond_tile(rgb, seat, i, temps)
    if tid is None or tid < 0:
        return seat, None, "?"
    return seat, tid, name


class PondTracker:
    """牌河追蹤（每把一個，新的一把開始時 reset()）。
    1) 每個牌河位置累積最近 5 次讀取，用投票決定那張是什麼牌（單次讀錯、牌還在飛都會被洗掉）。
    2) 一種牌（自己暗牌 + 牌河）合計不可能超過 4 張：超過就把把握最低的那張改成第二候選。
    3) 自己的牌河不用讀：我打出去的牌我自己知道（own_discard）。
    4) 每種牌取歷史最大值（claim 後牌河會縮、彈窗會蓋住，都不會漏算）。剛放上去、只讀過一次的最新一張先暫時算進來，
       等讀到第二次才寫進歷史，避免飛行中的誤讀被永遠記住。"""
    WINDOW = 5

    def __init__(self):
        self.reset()

    def reset(self):
        self.slots = [[] for _ in range(4)]          # slots[seat][i] = 最近幾次讀取 [(牌編號或 None, 候選), ...]
        self.own = []                                  # 我自己打出去的牌（依序）
        self.base = [[0] * 34 for _ in range(4)]
        self.counts = [[0] * 34 for _ in range(4)]
        self.fixes = 0
        self.own_ok = 0
        self.own_bad = 0

    def own_discard(self, tid):
        self.own.append(int(tid))
        self._publish()

    def update(self, counts):                          # 舊介面：直接餵各家各牌張數（取歷史最大值）
        for s in range(4):
            for t in range(34):
                if counts[s][t] > self.base[s][t]:
                    self.base[s][t] = counts[s][t]
        self._publish()

    @staticmethod
    def _votes(reads):
        v = {}
        for tid, cands in reads[-PondTracker.WINDOW:]:
            if tid is not None:
                v[tid] = v.get(tid, 0.0) + 1.0
            elif cands:
                v[cands[0][0]] = v.get(cands[0][0], 0.0) + 0.35
        return v

    def _label(self, reads):
        v = self._votes(reads)
        if not v:
            return None, 0.0
        best = max(v, key=lambda t: (v[t], reads[-1][0] == t))
        if v[best] < 1.0:
            return None, v[best]
        rest = sorted((x for t, x in v.items() if t != best), reverse=True)
        return best, v[best] - (rest[0] if rest else 0.0)

    def observe(self, img, temps, hand_counts=None):
        """讀一張畫面的牌河、更新投票與計數。hand_counts = 我目前暗牌每種牌的張數（可省略）。"""
        rgb = img.convert("RGB")
        a = np.array(rgb).astype(int)
        cur = [[0] * 34 for _ in range(4)]
        settled = [[0] * 34 for _ in range(4)]
        info = {}
        for seat in range(1, 4):
            n = 0
            for i in range(MAX_PER_POND):
                if not occupied(a, pond_box(seat, i)):
                    break
                n += 1
                sl = self.slots[seat]
                while len(sl) <= i:
                    sl.append([])
                reads = sl[i]
                stable = len(reads) >= 3 and reads[-1][0] is not None and all(r[0] == reads[-1][0] for r in reads[-3:])
                if not stable:
                    tid, _d, _m, cands = classify_pond_full(rgb, seat, i, temps)
                    reads.append((tid, cands[:4]))
                    del reads[:-self.WINDOW]
            info[seat] = n
        # 目前每個位置的標籤（含候選），再做「一種牌最多 4 張」的校正
        labs = {}
        for seat in range(1, 4):
            for i in range(info[seat]):
                lab, conf = self._label(self.slots[seat][i])
                labs[(seat, i)] = [lab, conf]
        tot = [0] * 34
        if hand_counts is not None:
            for t in range(34):
                tot[t] = hand_counts[t]
        for t in self.own:
            tot[t] += 1
        for (seat, i), (lab, _c) in labs.items():
            if lab is not None:
                tot[lab] += 1
        for t in range(34):
            while tot[t] > 4:
                pool = [(c, k) for k, (l, c) in labs.items() if l == t]
                if not pool:
                    break
                pool.sort(key=lambda x: x[0])
                k = pool[0][1]
                v = self._votes(self.slots[k[0]][k[1]])
                alts = [x for x in sorted(v, key=lambda z: -v[z]) if x != t and tot[x] < 4]
                if not alts:
                    alts = [c[0] for c in (self.slots[k[0]][k[1]][-1][1] if self.slots[k[0]][k[1]] else []) if c[0] != t and tot[c[0]] < 4]
                tot[t] -= 1
                if alts:
                    labs[k][0] = alts[0]
                    tot[alts[0]] += 1
                    self.fixes += 1
                else:
                    labs[k][0] = None
        for (seat, i), (lab, _c) in labs.items():
            if lab is None:
                continue
            cur[seat][lab] += 1
            provisional = (i == info[seat] - 1 and len(self.slots[seat][i]) < 2)
            if not provisional:
                settled[seat][lab] += 1
        # 自己的牌河：用自己打過的牌
        for t in self.own:
            cur[0][t] += 1
            settled[0][t] += 1
        # 核對自己牌河的讀取（拿來量準確率；只有牌河沒縮時才準）
        a0 = 0
        for i in range(MAX_PER_POND):
            if not occupied(a, pond_box(0, i)):
                break
            a0 += 1
        if a0 >= len(self.own) and self.own:
            sl = self.slots[0]
            for i in range(len(self.own)):
                while len(sl) <= i:
                    sl.append([])
                if len(sl[i]) == 0:
                    tid, _d, _m, cands = classify_pond_full(rgb, 0, i, temps)
                    sl[i].append((tid, cands[:4]))
                    if tid is not None:
                        if tid == self.own[i]:
                            self.own_ok += 1
                        else:
                            self.own_bad += 1
        for s in range(4):
            for t in range(34):
                if settled[s][t] > self.base[s][t]:
                    self.base[s][t] = settled[s][t]
        self._publish(cur)

    def _publish(self, cur=None):
        for s in range(4):
            for t in range(34):
                self.counts[s][t] = max(self.base[s][t], cur[s][t] if cur else 0)
        if self.own:
            oc = [0] * 34
            for t in self.own:
                oc[t] += 1
            for t in range(34):
                self.counts[0][t] = max(self.counts[0][t], oc[t])

    def summary(self):
        """這把牌河讀取的統計（供 log）"""
        tot = unk = low = 0
        for seat in range(1, 4):
            for reads in self.slots[seat]:
                if not reads:
                    continue
                tot += 1
                lab, conf = self._label(reads)
                if lab is None:
                    unk += 1
                elif len(reads) == 1 or conf < 1.0:
                    low += 1
        s = f"牌河讀取（別家）：共 {tot} 張，讀不出來 {unk} 張，把握偏低 {low} 張，4 張上限糾正 {self.fixes} 次"
        if self.own_ok + self.own_bad:
            s += f"；自己牌河核對：{self.own_ok}/{self.own_ok + self.own_bad} 張讀對"
        return s
