"""結算畫面讀取（1920x1080）：結算畫面把四家最後的牌全部攤開。
回傳 4 列（由上到下），每列 = 該玩家最後的牌；贏家多一張（最右邊隔開的那張＝胡的牌）。
用途：知道每個對手最後有沒有聽牌、聽什麼，當作『對手聽牌／危險度預測』的標準答案。
辨識方式：把結算畫面的牌和 settle_templates.npz（由實際結算截圖整理的 900 多張牌）逐一比對（正規化相關係數）。
"""
import os
import sys

import numpy as np
from PIL import Image

import recognizer as R
from collect_tiles import cream_mask

ROW_Y = (330, 502, 673, 845)           # 四列牌的垂直中心
MIN_CONF = 0.8                         # 最像的範本相似度低於這個值 → 當作讀不出
_T = None


def _templates():
    global _T
    if _T is None:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settle_templates.npz")
        d = np.load(p)
        _T = (d["X"].astype(np.float32), d["ids"])
    return _T


def _feat(c):
    v = np.array(c.convert("L").resize((29, 33))).astype(np.float32).ravel()
    return (v - v.mean()) / (v.std() + 1e-6)


def row_starts(arr, cy):
    """牌的左邊界：看牌頂端一小條『純米白』的區域，牌與牌之間的縫是暗的"""
    strip = np.array([cream_mask(arr[y]) for y in range(cy - 30, cy - 22)]).mean(axis=0)
    sep = strip < 0.5
    out, st = [], None
    for x in range(380, 1500):
        if not sep[x] and st is None:
            st = x
        if sep[x] and st is not None:
            if x - st >= 40:
                out.append(st)
            st = None
    return out


def is_settlement(img):
    """結算畫面的判斷：四列都切得出 16 或 17 張牌"""
    arr = np.array(img.convert("RGB")).astype(int)
    return all(16 <= len(row_starts(arr, cy)) <= 18 for cy in ROW_Y)


def read_settlement(img):
    """回傳 rows：list of 4 list of dict(id, name, conf)；以及 winner（17 張的那列，沒有人胡就是 None）"""
    X, ids = _templates()
    rgb = img.convert("RGB")
    arr = np.array(rgb).astype(int)
    rows = []
    for cy in ROW_Y:
        row = []
        for x0 in row_starts(arr, cy):
            col = np.where(cream_mask(arr[cy - 50:cy + 50, x0 + 8]))[0]
            if len(col) == 0:
                continue
            top = cy - 50 + int(col.min())
            f = _feat(rgb.crop((x0, top, x0 + 58, top + 66)))
            s = X @ f / X.shape[1]
            k = int(s.argmax())
            tid = int(ids[k]) if s[k] >= MIN_CONF else None
            row.append({"x": x0, "id": tid, "name": R.NAMES[tid] if tid is not None else "?", "conf": round(float(s[k]), 2)})
        rows.append(row)
    return rows, winner_row(img)


def winner_row(img):
    """被標上橘色『胡牌 / 自摸』徽章的那一列（0~3）；流局沒有人胡 → None"""
    a = np.array(img.convert("RGB")).astype(int)
    for i, cy in enumerate(ROW_Y):
        reg = a[cy - 45:cy + 45, 0:62]
        m = (reg[..., 0] > 200) & (reg[..., 1] > 90) & (reg[..., 1] < 190) & (reg[..., 2] < 90)
        if m.mean() > 0.10:
            return i
    return None


def waits_of(row, is_winner):
    """這一列最後的牌聽哪些牌（贏家要先拿掉最後胡的那張；槓的第 4 張也要拿掉）。不是 16 張的牌型、讀不出牌 → 空 list"""
    import mjlogic as L
    tiles = [t["id"] for t in row]
    if is_winner:
        tiles = tiles[:-1]
    if any(t is None for t in tiles):
        return []
    c = [0] * 34
    for t in tiles:
        c[t] += 1
    for t in range(34):
        if c[t] == 4:
            c[t] = 3
    if sum(c) != 16:
        return []
    out = []
    for t in range(34):
        if c[t] < 4:
            c[t] += 1
            if L.shanten(c, 0) == -1:
                out.append(R.NAMES[t])
            c[t] -= 1
    return out


def deal_in_row(img):
    """被標上紫色『放槍』徽章的那一列（0~3）；沒有回傳 None"""
    a = np.array(img.convert("RGB")).astype(int)
    for i, cy in enumerate(ROW_Y):
        reg = a[cy - 45:cy + 45, 0:62]
        m = (reg[..., 2] > 150) & (reg[..., 0] > 90) & (reg[..., 0] < 190) & (reg[..., 1] < 90)
        if m.mean() > 0.12:
            return i
    return None


def check(rows):
    cnt = {}
    for r in rows:
        for t in r:
            if t["id"] is not None:
                cnt[t["id"]] = cnt.get(t["id"], 0) + 1
    return {R.NAMES[k]: v for k, v in cnt.items() if v > 4}


if __name__ == "__main__":
    for f in sys.argv[1:]:
        im = Image.open(f)
        if not is_settlement(im):
            print(f.split("/")[-1], "不是結算畫面")
            continue
        rows, win = read_settlement(im)
        print(f.split("/")[-1], [len(r) for r in rows], "贏家列:", win, "放槍列:", deal_in_row(im), "超過4張:", check(rows) or "無",
              "讀不出:", sum(t["id"] is None for r in rows for t in r))
        for i, r in enumerate(rows):
            print("  ", i, " ".join(t["name"] for t in r), "｜聽:", waits_of(r, i == win) or "-")
