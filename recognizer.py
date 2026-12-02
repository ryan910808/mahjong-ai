"""牌面辨識（第 2 段）：從 1920x1080 的截圖讀出「自己的手牌列」。
輸出：副露（吃碰槓）、暗牌、剛摸的牌。只讀圖片，不做任何點擊。

用法（測試）：python recognizer.py 截圖.png
"""
import os
import sys

import numpy as np
from PIL import Image

from collect_tiles import HAND_Y, TILE_H, TILE_W, cream_mask

NAMES = ([f"{i}萬" for i in range(1, 10)] + [f"{i}筒" for i in range(1, 10)] +
         [f"{i}條" for i in range(1, 10)] + ["東", "南", "西", "北", "中", "發", "白"])
MAX_DIST = 30.0            # 最像的範本差距超過這個值 → 認不出來
MIN_MARGIN = 3.5           # 第一名與第二名的差距小於這個值 → 太像、不敢確定，也當作認不出來
CLEAR_MARGIN = 12.0        # 第一名遠遠贏過第二名時，容許差距放寬到 MAX_DIST_CLEAR（例如花紋較複雜的 白、北）
MAX_DIST_CLEAR = 45.0
MID_MARGIN = 9.0           # 中等把握：領先第二名至少這麼多，差距容許到 MAX_DIST_MID（筒子的密集圓圈在小張牌河裡常常差距偏大）
MAX_DIST_MID = 36.0
GAP_BREAK = 102            # 相鄰兩張牌的起點距離超過這個值 → 不同群組（副露 / 暗牌 / 剛摸的牌）


_CREAM = np.array([247.0, 243.0, 231.0], np.float32)


def normalize_cream(img):
    """用牌面最外圈（幾乎都是米白底色）當基準，把底色調成一致的亮度，
    避免灰色（暗掉）的牌或不同位置的牌因為亮度不同而認錯。"""
    a = np.array(img.convert("RGB")).astype(np.float32)
    h, w, _ = a.shape
    k = 5
    border = np.concatenate([a[:k].reshape(-1, 3), a[-k:].reshape(-1, 3), a[:, :k].reshape(-1, 3), a[:, -k:].reshape(-1, 3)])
    base = np.median(border, axis=0)
    return Image.fromarray(np.clip(a * (_CREAM / np.maximum(base, 1.0)), 0, 255).astype(np.uint8))


def _small(img):
    """縮到一半大小、轉成 float，加快比對"""
    return np.array(img.convert("RGB").resize((TILE_W // 2, TILE_H // 2), Image.BILINEAR)).astype(np.float32)


def _pool(a):
    h, w, c = a.shape
    return a[:h // 2 * 2, :w // 2 * 2].reshape(h // 2, 2, w // 2, 2, c).mean(axis=(1, 3))


def load_templates(folder="templates"):
    """tile_00.png ~ tile_33.png 是標準範本；tile_NN_xxx.png（NN 是牌編號）是額外的實戰範本，同一種牌可以有多張。"""
    temps = []
    names = []
    for fn in sorted(os.listdir(folder)):
        if fn.startswith("tile_") and fn.endswith(".png") and fn[5:7].isdigit() and int(fn[5:7]) < 34:
            names.append((int(fn[5:7]), NAMES[int(fn[5:7])], fn))
        elif fn.startswith("flower_") and fn.endswith(".png"):
            names.append((-1, "花", fn))
    for tid, name, fn in names:
        a = _small(Image.open(os.path.join(folder, fn)))
        temps.append((tid, name, a, _pool(a)))
    return temps


def _dist(a, b, r):
    h, w, _ = a.shape
    core = a[r:h - r, r:w - r]
    best = 1e9
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            best = min(best, float(np.abs(core - b[r + dy:h - r + dy, r + dx:w - r + dx]).mean()))
    return best


_MAN_CACHE = {}


def _ink_mask(a):
    """牌面上方的數字字（一 ~ 九、黑字）→ 布林遮罩。用『比這張牌自己的底色暗很多』當門檻，所以不受亮度影響"""
    g = a.mean(axis=2)
    top = g[1:int(g.shape[0] * 0.47)]
    return top < np.percentile(top, 90) * 0.55


def _iou(m1, m2, r=2):
    h, w = m1.shape
    core = m1[r:h - r, r:w - r]
    best = 0.0
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            c2 = m2[r + dy:h - r + dy, r + dx:w - r + dx]
            best = max(best, float((core & c2).sum()) / max(1, int((core | c2).sum())))
    return best


def refine_man(a, temps):
    """萬子的 一、六、四、八 等整體長得很像（下半都是紅色的『萬』），只比數字字最準。
    回傳 (牌編號, 名稱, 數字字相似度, 與第二名的差距) 或 None（不確定）。"""
    m = _ink_mask(a)
    best = {}
    for tid, name, ta, _ in temps:
        if 0 <= tid < 9:
            key = id(ta)
            if key not in _MAN_CACHE:
                _MAN_CACHE[key] = _ink_mask(ta)
            sc = _iou(m, _MAN_CACHE[key])
            if sc > best.get(tid, -1):
                best[tid] = sc
    if len(best) < 2:
        return None
    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    (t1, s1), (t2, s2) = ranked[0], ranked[1]
    if s1 >= 0.6 and s1 - s2 >= 0.12:
        return t1, NAMES[t1], s1, s1 - s2
    return None


def classify_full(crop, temps):
    """回傳 (牌編號或 None, 名稱或 '?', 差距, 與『不同牌』第二名的差距, 最像的牌名, 候選) ；
    候選 = [(牌編號, 差距)]，依差距由小到大、每種牌只列一次（花牌不列）。"""
    a = _small(crop)
    ap = _pool(a)
    coarse = sorted(range(len(temps)), key=lambda k: _dist(ap, temps[k][3], 1))[:10]
    scored = sorted((_dist(a, temps[k][2], 3), k) for k in coarse)
    cands, seen = [], set()
    for d, k in scored:
        tid_ = temps[k][0]
        if tid_ >= 0 and tid_ not in seen:
            seen.add(tid_)
            cands.append((tid_, d))
    d1, k1 = scored[0]
    d2 = next((d for d, k in scored[1:] if (temps[k][0], temps[k][1]) != (temps[k1][0], temps[k1][1])), 1e9)
    margin = d2 - d1
    if 0 <= temps[k1][0] < 9 or any(0 <= temps[k][0] < 9 for _, k in scored[:2]):   # 整體最像的是萬子 → 再用數字字確認
        r = refine_man(a, temps)
        if r is not None:
            cands = [(r[0], d1)] + [c for c in cands if c[0] != r[0]]
            return r[0], r[1], d1, max(margin, MIN_MARGIN), r[1], cands
    ok = (d1 <= MAX_DIST and margin >= MIN_MARGIN) or (margin >= CLEAR_MARGIN and d1 <= MAX_DIST_CLEAR) or (margin >= MID_MARGIN and d1 <= MAX_DIST_MID)
    if not ok:
        return None, "?", d1, margin, temps[k1][1], cands
    return temps[k1][0], temps[k1][1], d1, margin, temps[k1][1], cands


def classify_detail(crop, temps):
    """回傳 (牌編號或 None, 名稱或 '?', 差距, 與『不同牌』第二名的差距, 最像的牌名)。
    同一種牌有多張範本時，只和『不同種類』的牌比較第二名。"""
    return classify_full(crop, temps)[:5]


def classify(crop, temps):
    """回傳 (牌編號或 None, 名稱或 '?', 差距)。"""
    return classify_detail(crop, temps)[:3]


def hand_slots(img):
    """找出手牌列每一張牌（含被游標蓋住的）。回傳 [(x, 裁切圖)]"""
    rgb = img.convert("RGB")
    arr = np.array(rgb).astype(int)
    xs = np.where(cream_mask(arr[HAND_Y]))[0]
    out, pos = [], 0
    while True:
        nxt = xs[xs >= pos]
        if len(nxt) == 0:
            break
        x0 = int(nxt[0])
        pos = x0 + 93
        if x0 + 90 >= arr.shape[1]:
            continue
        ys = np.where(cream_mask(arr[880:1062, x0 + 3]))[0]
        if len(ys) < 60:
            continue
        top = 880 + int(ys.min())
        if top < 900:                       # 被舉起（選取）的牌：比平常大約 6~8%、裁切起點也要往下一點，否則數字會被切掉而讀錯
            sc, dy = 1.06, 8
            w, h = int(round(TILE_W * sc)), int(round(TILE_H * sc))
            out.append((x0, rgb.crop((x0 + 2, top + 2 + dy, x0 + 2 + w, top + 2 + dy + h)).resize((TILE_W, TILE_H), Image.BILINEAR)))
            continue
        out.append((x0, rgb.crop((x0 + 2, top + 2, x0 + 2 + TILE_W, top + 2 + TILE_H))))
    return out


def read_hand(img, temps):
    slots = hand_slots(img)
    reads = [(x, *classify(c, temps)) for x, c in slots]        # (x, id, name, dist)
    groups, cur = [], []
    for k, r in enumerate(reads):
        if cur and r[0] - cur[-1][0] > GAP_BREAK:
            groups.append(cur)
            cur = []
        cur.append(r)
    if cur:
        groups.append(cur)
    drawn = None
    if len(groups) >= 2 and len(groups[-1]) == 1:
        drawn = groups.pop()[0]
    concealed = groups.pop() if groups else []
    melds = groups
    return {"melds": melds, "concealed": concealed, "drawn": drawn}


def show(res):
    fmt = lambda grp: " ".join(n for _, _, n, _ in grp)
    print("副露  ：", " | ".join(fmt(m) for m in res["melds"]) or "（無）")
    print("暗牌  ：", fmt(res["concealed"]))
    print("剛摸的：", res["drawn"][2] if res["drawn"] else "（無）")
    worst = max([r[3] for g in res["melds"] + [res["concealed"]] for r in g] + ([res["drawn"][3]] if res["drawn"] else [0]))
    print(f"最大差距：{worst:.1f}（超過 {MAX_DIST} 或與第二名太接近會顯示 ?）")


if __name__ == "__main__":
    temps = load_templates()
    show(read_hand(Image.open(sys.argv[1]), temps))
