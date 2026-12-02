"""「吃」有多種吃法時，遊戲會跳出選擇畫面（每種吃法一個框，右邊有綠色 X 取消鍵）。
這裡負責：偵測畫面、算出每個框的位置、讀框裡的牌、依牌理挑最好的吃法。只讀圖片，不做點擊。
框從左到右依『最小的那張牌』由小到大排列（例如 五六七、六七八、七八九）。
"""
import numpy as np
from PIL import Image

import mjlogic as L
import recognizer as R
import vision as V

BOX_W, BOX_GAP = 365, 28          # 每個框的寬度與框間距（1920x1080）
TILE_W_POP = 110                   # 框內每張牌的寬度
TILE_TOP, TILE_H_POP = 658, 118
CENTER_Y = 710
NAME2ID = {n: i for i, n in enumerate(R.NAMES)}


def is_popup(img, ui):
    """畫面右側有綠色 X 取消鍵 → 正在選吃法"""
    return V.find_button(img, ui["x"], (1300, 620, 1750, 800))[0] <= V.BUTTON_MAX_DIFF


def box_starts(n):
    total = n * BOX_W + (n - 1) * BOX_GAP
    s = 960 - total // 2
    return [s + i * (BOX_W + BOX_GAP) for i in range(n)]


def tile_xs(n):
    """回傳 [[每個框 3 張牌的左緣 x]]"""
    return [[s + 16 + TILE_W_POP * k + (k > 0) * 1 for k in range(3)] for s in box_starts(n)]


def detect_n(img):
    """判斷有幾個框（2 或 3）：框內 3 張牌的中心都要是明亮的牌面"""
    a = np.array(img.convert("RGB")).astype(int)
    for n in (3, 2):
        ok = True
        for row in tile_xs(n):
            for x in row:
                p = a[CENTER_Y - 25:CENTER_Y + 25, x + 20:x + 90]
                if (p.min(axis=2) > 130).mean() < 0.30:      # 牌面（米白或壓暗的灰）至少佔三成；筒子、條子花紋多，不能用平均亮度
                    ok = False
        if ok:
            return n
    return None


def feasible_los(counts, t):
    """被打出的牌 t 可以怎麼吃：回傳順子最小那張牌的編號 lo（由小到大）"""
    if not (0 <= t < 27):
        return []
    pos, out = t % 9, []
    for d in (-2, -1, 0):
        lo = t + d
        if 0 <= pos + d and pos + d + 2 <= 8:
            others = [lo + k for k in range(3) if lo + k != t]
            if all(counts[o] > 0 for o in others):
                out.append(lo)
    return out


def read_box_tiles(img, temps, n):
    """讀每個框裡的 3 張牌，回傳 [[牌編號或 None] * 3] * n（被壓暗的那張也會試著讀）"""
    rgb = img.convert("RGB")
    out = []
    for row in tile_xs(n):
        ids = []
        for x in row:
            c = V._crop(rgb, x, TILE_TOP, TILE_W_POP, TILE_H_POP)
            tid, _, _ = R.classify(c, temps)
            ids.append(tid)
        out.append(ids)
    return out


CHOICE_TOL = 2          # 兩種吃法吃完後「要打的那張」的有效牌只差這麼多張以內，就當作一樣好，改比那張哪個比較安全


def choose(counts, m, t, rem, los=None, plan_fn=None):
    """比較每種吃法：吃完之後向聽數最小、其次有效牌最多的那一種；
    plan_fn(吃完後的暗牌 counts, 吃的起點 lo) → (吃完之後 bot 實際會打的牌, 那張的危險度)，用 bot 打牌時的同一套判斷去模擬。
    兩種吃法吃完要打的牌有效牌差不多時（差 CHOICE_TOL 張以內），挑要打的那張比較安全的。
    例如手上 1 2 4 萬、上家打 3 萬：吃 1-2-3 要打 4 萬、吃 2-3-4 要打 1 萬，就比 4 和 1 哪個比較安全。回傳 (lo, 說明)"""
    opts = []
    for lo in los if los is not None else feasible_los(counts, t):
        c = counts[:]
        for k in range(3):
            if lo + k != t:
                c[lo + k] -= 1
        s, table = L.best_discards(c, m + 1, rem)
        u = max(u for _, u in table.values())
        plan = dg = None
        if plan_fn is not None:
            try:
                plan, dg = plan_fn(c, lo)
            except Exception:
                plan = dg = None
            if plan in table:
                u = table[plan][1]                                  # 用「實際會打的那張」的有效牌來比
        opts.append((s, u, lo, plan, dg))
    if not opts:
        return None, "沒有可吃的組合"
    smin = min(o[0] for o in opts)
    umax = max(o[1] for o in opts if o[0] == smin)
    close = [o for o in opts if o[0] == smin and o[1] >= umax - CHOICE_TOL]
    extra = ""
    if plan_fn is not None and len(close) > 1 and all(o[4] is not None for o in close):
        dmin = min(o[4] for o in close)
        safest = [o for o in close if o[4] <= dmin + 1e-9]
        best = max(safest, key=lambda o: o[1])
        if len(safest) < len(close):
            extra = f"；吃完要打 {R.NAMES[best[3]]}（危險度 {best[4]:.1f}），比另一種吃法要打的牌更安全"
    else:
        best = max(close, key=lambda o: o[1])
    s, u, lo = best[0], best[1], best[2]
    return lo, f"吃 {'-'.join(R.NAMES[lo + k] for k in range(3))}：向聽 {s}，有效牌 {u} 張" + extra


def infer_offered(counts, reads):
    """沒看到是哪張被打出的牌時（例如剛好在選擇畫面啟動），用框裡讀得出來的牌反推。
    被打出的那張在每個框裡都是『壓暗的』（通常讀不出來），其餘的牌讀得出來；
    依此替每個可能的 t 計分（讀錯 +1、該讀到卻讀不到 +0.5），分數最低且唯一才回傳 (t, los)。"""
    n = len(reads)
    scored = []
    for t in range(27):
        los = feasible_los(counts, t)
        if len(los) != n:
            continue
        pen = 0.0
        for ids, lo in zip(reads, los):
            for k, r in enumerate(ids):
                exp = lo + k
                if exp == t:
                    pen += 0 if r in (None, t) else 1
                elif r is None:
                    pen += 0.5
                elif r != exp:
                    pen += 1
        scored.append((pen, t, los))
    scored.sort(key=lambda x: x[0])
    if scored and scored[0][0] <= 1.0 and (len(scored) == 1 or scored[1][0] > scored[0][0]):
        return scored[0][1], scored[0][2]
    return None, []
