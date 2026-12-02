"""實戰畫面辨識（1920x1080）：自己的手牌、吃碰槓過按鈕、結算畫面的「繼續」鍵。
只讀取圖片，不做任何點擊。

測試：python vision.py 截圖.png
需要同資料夾有 templates\（牌面範本）與 ui\（按鈕範本）。
"""
import os
import sys

import numpy as np
from PIL import Image

import recognizer as R

UI_DIR = "ui"
BUTTON_REGION = (700, 640, 1600, 900)         # 吃碰槓棄按鈕可能出現的範圍（三顆按鈕時會往左展開）
CONTINUE_REGION = (1100, 900, 1650, 1075)    # 結算畫面「繼續」鍵可能出現的範圍
BUTTON_MAX_DIFF = 22.0                       # 平均像素差小於它才算找到按鈕（實測見 README）
CONCEALED_W, CONCEALED_H, CONCEALED_PITCH = 97, 117, 102
HAND_ROWS = (870, 880, 890, 900, 910, 926, 928, 930, 932, 935, 1020, 1040)
MELD_W, MELD_H = 91, 104


# ---------------------------------------------------------------- 範本比對（按鈕）
def _gray(img, scale):
    g = img.convert("L")
    return np.array(g.resize((g.size[0] // scale, g.size[1] // scale), Image.BILINEAR)).astype(np.float32)


def load_ui(folder=UI_DIR):
    ui = {}
    for fn in os.listdir(folder):
        if fn.startswith("btn_") and fn.endswith(".png"):
            ui[fn[4:-4]] = Image.open(os.path.join(folder, fn)).convert("RGB")
    return ui


def find_button(img, tmpl, region, scale=4):
    """在 region 內找 tmpl，回傳 (平均差, 中心x, 中心y)。先用縮小圖粗找，再用原圖細找。"""
    x0, y0, x1, y1 = region
    big = np.array(img.convert("L")).astype(np.float32)
    tg = np.array(tmpl.convert("L")).astype(np.float32)
    th, tw = tg.shape
    # 粗找
    small = _gray(img, scale)
    ts = _gray(tmpl, scale)
    sh, sw = ts.shape
    best = (1e9, 0, 0)
    for y in range(y0 // scale, max(y0 // scale + 1, (y1 - th) // scale)):
        for x in range(x0 // scale, max(x0 // scale + 1, (x1 - tw) // scale)):
            win = small[y:y + sh, x:x + sw]
            if win.shape != ts.shape:
                continue
            d = float(np.abs(win - ts).mean())
            if d < best[0]:
                best = (d, x * scale, y * scale)
    _, bx, by = best
    # 細找（±6 像素）
    fine = (1e9, bx, by)
    for dy in range(-6, 7, 2):
        for dx in range(-6, 7, 2):
            yy, xx = by + dy, bx + dx
            if yy < 0 or xx < 0:
                continue
            win = big[yy:yy + th, xx:xx + tw]
            if win.shape != tg.shape:
                continue
            d = float(np.abs(win - tg).mean())
            if d < fine[0]:
                fine = (d, xx, yy)
    d, xx, yy = fine
    return d, xx + tw // 2, yy + th // 2


def read_buttons(img, ui):
    """回傳畫面上出現的動作按鈕：{'pon': (x,y), 'chi': ..., 'kong': ..., 'pass': ...}"""
    found = {}
    for name in ("pon", "chi", "kong", "pass"):
        d, cx, cy = find_button(img, ui[name], BUTTON_REGION)
        if d <= BUTTON_MAX_DIFF:
            found[name] = (cx, cy, round(d, 1))
    return found


def find_continue(img, ui):
    d, cx, cy = find_button(img, ui["continue"], CONTINUE_REGION)
    return (cx, cy, round(d, 1)) if d <= BUTTON_MAX_DIFF else None


# ---------------------------------------------------------------- 手牌
def _cream(a):
    """牌面（米白色）的像素。門檻放寬：牌面實際亮度只比舊門檻高一點點，畫面稍微變暗或壓縮就會漏掉。"""
    return (a.min(axis=-1) > 190) & (abs(a[..., 0] - a[..., 1]) < 35) & (abs(a[..., 1] - a[..., 2]) < 45)


def _runs(mask, min_w=85):
    xs = np.where(mask)[0]
    if len(xs) == 0:
        return []
    runs, s, p = [], xs[0], xs[0]
    for x in xs[1:]:
        if x != p + 1:
            runs.append((int(s), int(p)))
            s = x
        p = x
    runs.append((int(s), int(p)))
    return [(s, e - s + 1) for s, e in runs if e - s + 1 >= min_w]


def _crop(rgb, x0, top, w, h):
    sx, sy = w / 91.0, h / 104.0
    box = (x0 + 2 * sx, top + 2 * sy, x0 + (2 + 86) * sx, top + (2 + 96) * sy)
    return rgb.crop(tuple(int(round(v)) for v in box)).resize((86, 96), Image.BILINEAR)


def _raised_vote(rgb, x, top, w, h, temps, det0):
    """舉起的牌：在幾個略微不同的裁切位置各認一次，取多數決；沒有任何兩個一致就退回原本的結果"""
    votes = {}
    best = {}
    for dy in (4, 8, 12):
        for dx in (0, 3):
            d = R.classify_detail(_crop(rgb, x + dx, top + dy, w, h), temps)
            if d[1] != "?":
                votes[d[1]] = votes.get(d[1], 0) + 1
                if d[1] not in best or d[2] < best[d[1]][2]:
                    best[d[1]] = d
    if votes:
        name = max(votes, key=lambda k: (votes[k], -best[k][2]))
        if votes[name] >= 3:
            return best[name]
    return det0


def _is_dark(crop):
    """牌面底色明顯比正常牌（約 220~230）暗 → 被遊戲壓暗，這回合不能打出（食替）"""
    a = np.array(crop.convert("RGB")).astype(np.float32)
    k = 5
    border = np.concatenate([a[:k].reshape(-1, 3), a[-k:].reshape(-1, 3), a[:, :k].reshape(-1, 3), a[:, -k:].reshape(-1, 3)])
    return float(np.median(border)) < 195


def read_hand(img, temps):
    """讀自己的手牌列。回傳 dict：
       melds：副露（每個是牌名清單）、concealed：暗牌 [(牌名, 中心x, 中心y)]，uncertain：讀不出的張數"""
    rgb = img.convert("RGB")
    a = np.array(rgb).astype(int)
    m = np.zeros(a.shape[1], bool)
    for y in HAND_ROWS:                       # 多取幾行：副露牌的字比較靠上，舉起來的牌也要抓得到
        m |= _cream(a[y])
    runs = _runs(m)
    meld_runs = [(x, w) for x, w in runs if w < 96]       # 副露牌寬約 92，暗牌寬約 99
    conc_runs = [(x, w) for x, w in runs if w >= 96]

    slots = []   # (kind, x, guessed)
    prev = None
    for x, _ in meld_runs:
        if prev is not None and 180 <= x - prev <= 215:   # 中間少了一張（被點起來或被游標蓋住）
            slots.append(("m", prev + (96 if x - prev < 198 else 107), True))
        slots.append(("m", x, False))
        prev = x
    if conc_runs:
        c0 = conc_runs[0][0]
        have = {round((x - c0) / CONCEALED_PITCH): x for x, _ in conc_runs}
        for k in range(min(have), max(have) + 1):
            slots.append(("c", have.get(k, c0 + CONCEALED_PITCH * k), k not in have))

    out_m, out_c, uncertain, unknown, greyed = [], [], 0, [], []
    for kind, x, guessed in slots:
        w, h = (MELD_W, MELD_H) if kind == "m" else (CONCEALED_W, CONCEALED_H)
        base_top = 924 if kind == "m" else 933
        xi = min(x + 4, a.shape[1] - 1)
        ys = np.where(_cream(a[840:1062, xi]))[0]
        top = 840 + int(ys.min()) if len(ys) > 40 else base_top     # 被點起來的牌比較高，直接量出這張牌的上緣
        if abs(top - base_top) <= 10:                                  # 沒被點起來的牌：用固定位置，避免亮度門檻造成幾像素誤差而認錯
            top = base_top
        crop = _crop(rgb, x, top, w, h)
        dark = kind == "c" and _is_dark(crop)                          # 被遊戲壓暗（不能打）的牌：先把亮度調回來再認
        det = R.classify_detail(R.normalize_cream(crop) if dark else crop, temps)
        if kind == "c" and top != base_top:                            # 被點起來（舉起）的牌：牌面比平常大、位置偏，固定裁切會把數字切歪（六萬 → 一萬）
            det = _raised_vote(rgb, x, top, w, h, temps, det)
        if det[1] == "?" and top != base_top:                         # 量錯時退回標準位置再試一次
            crop = _crop(rgb, x, base_top, w, h)
            det = R.classify_detail(R.normalize_cream(crop) if dark else crop, temps)
        name = det[1]
        if dark and name == "?" and det[4] in R.NAMES:             # 被壓暗的牌本來就不能打，讀不準也不要卡住：直接用「最像的那張牌」當它的牌名
            name = det[4]
        if dark:
            greyed.append((name, x + w // 2))
        if name == "?":
            unknown.append((len(out_c) if kind == "c" else len(out_m), det[4], det[2], det[3]))
        if kind == "m":
            out_m.append((name, x + w // 2, 975))
        else:
            out_c.append((name, x + w // 2, 990 if top >= 925 else 930))
            if name == "?":
                uncertain += 1
    # 副露分組：連續 3（或槓 4）張一組
    melds, cur = [], []
    for name, x, _ in out_m:
        cur.append(name)
        if len(cur) == 3:
            melds.append(cur)
            cur = []
    if cur:
        melds.append(cur)
    return {"melds": melds, "concealed": out_c, "uncertain": uncertain, "unknown": unknown, "greyed": greyed}


def my_turn(hand):
    """暗牌張數除以 3 餘 2 → 輪到我打牌（17、14、11、8、5、2）。有讀不出的牌時回傳 None（不確定）。"""
    if hand["uncertain"]:
        return None
    return len(hand["concealed"]) % 3 == 2


OUTCOME_ROWS = [(245, 365), (418, 538), (590, 708), (760, 882)]    # 結算畫面四位玩家的橫列（第 1 列是自己）


def read_outcome(img):
    """從結算畫面左邊的標籤顏色判斷結果：暖色（胡牌/自摸）= 胡，紫色（放槍）= 放槍。
    回傳 {'me': 'win' | 'dealin' | 'none', 'others_win': 其他人胡的人數, 'draw': 是否流局}"""
    a = np.array(img.convert("RGB")).astype(int)
    tags = []
    for y0, y1 in OUTCOME_ROWS:
        reg = a[y0:y1, 0:70]
        r, g, b = reg[..., 0], reg[..., 1], reg[..., 2]
        warm = ((r > 200) & (g < 150) & (b < 120)).mean()
        purple = ((b > 140) & (r > 80) & (g < 90) & (b > g + 60)).mean()
        tags.append("win" if warm > 0.05 else "dealin" if purple > 0.05 else "none")
    others_win = sum(1 for t in tags[1:] if t == "win")
    return {"me": tags[0], "others_win": others_win, "draw": all(t == "none" for t in tags)}


def classify_screen(img, temps, ui):
    cont = find_continue(img, ui)
    if cont:
        return "settlement", {"continue": cont}
    xpos = find_button(img, ui["x"], (1300, 620, 1750, 800)) if "x" in ui else None
    if xpos and xpos[0] <= BUTTON_MAX_DIFF:                       # 吃法選擇畫面（右邊有綠色 X）
        return "chi_choice", {"x": (xpos[1], xpos[2]), "hand": read_hand(img, temps)}
    btns = read_buttons(img, ui)
    if btns:
        return "prompt", {"buttons": btns}
    hand = read_hand(img, temps)
    t = my_turn(hand)
    if t is True:
        return "my_turn", {"hand": hand}
    return "other", {"hand": hand}


if __name__ == "__main__":
    temps = R.load_templates("templates")
    ui = load_ui()
    img = Image.open(sys.argv[1])
    kind, info = classify_screen(img, temps, ui)
    print("畫面類型：", kind)
    if kind == "settlement":
        print("繼續鍵：", info["continue"])
    elif kind == "prompt":
        print("按鈕：", info["buttons"])
    else:
        h = info["hand"]
        print("副露：", h["melds"])
        print("暗牌：", " ".join(n for n, _, _ in h["concealed"]), f"（讀不出 {h['uncertain']} 張）")
