"""讀取畫面左下角「剩牌:NN」的數字（牌牆還剩幾張）。只讀圖片。
數字範本放在 digits\\d0.png ~ d9.png（由實戰截圖自動產生，見 make_digits）。"""
import os
import numpy as np
from PIL import Image

REGION = (402, 794, 452, 840)
SIZE = (14, 22)


def _glyphs(img):
    a = np.array(img.convert("RGB").crop(REGION)).astype(int)
    m = (a[..., 1] > 125) & (a[..., 1] - a[..., 0] > 40)
    cols = m.sum(axis=0) > 0
    out, start = [], None
    for x, c in enumerate(list(cols) + [False]):
        if c and start is None:
            start = x
        elif not c and start is not None:
            if x - start >= 3:
                ys = np.where(m[:, start:x].any(axis=1))[0]
                g = Image.fromarray((m[ys.min():ys.max() + 1, start:x] * 255).astype(np.uint8))
                out.append(g.resize(SIZE, Image.BILINEAR))
            start = None
    return out


def load_digits(folder="digits"):
    d = {}
    for i in range(10):
        p = os.path.join(folder, f"d{i}.png")
        if os.path.exists(p):
            d[i] = np.array(Image.open(p)).astype(np.float32)
    return d


def read_remaining(img, digits):
    """回傳剩餘張數（int）或 None"""
    gs = _glyphs(img)
    if not gs or len(gs) > 3 or len(digits) < 10:
        return None
    n = 0
    for g in gs:
        a = np.array(g).astype(np.float32)
        d, best = min((float(np.abs(a - t).mean()), k) for k, t in digits.items())
        if d > 70:
            return None
        n = n * 10 + best
    return n


def make_digits(samples, folder="digits"):
    """samples = [(圖片路徑, 數字)]"""
    os.makedirs(folder, exist_ok=True)
    got = {}
    for path, val in samples:
        gs = _glyphs(Image.open(path))
        s = str(val)
        if len(gs) != len(s):
            print("切割數量不符", path, len(gs), s)
            continue
        for ch, g in zip(s, gs):
            got.setdefault(int(ch), g)
    for k, g in got.items():
        g.save(os.path.join(folder, f"d{k}.png"))
    return sorted(got)


class WallTracker:
    """剩牌數的防呆：剩牌只會單調遞減，所以讀到的數字要合理才採用。
    - 新的一把開始（reset 之後）：第一個讀數要在 50~100 才相信（開局約 70~80 張），否則要連續兩次讀到一樣才採用
    - 之後：每次最多比上一個可信值少 12 張（四家各摸一輪），不可變多；
      不合理的讀數先當候選，連續 3 次讀到同樣的候選才重新同步
    - 讀不到或不可信時回傳上一個可信值（沒有可信值就回傳 None，防守邏輯就不會被誤觸發）"""

    MAX_DROP = 12

    def __init__(self):
        self.reset()

    def reset(self):
        self.value = None
        self.cand = None
        self.cand_n = 0

    def update(self, r):
        if r is None:
            return self.value
        if self.value is None:
            if 50 <= r <= 100:
                self.value = r
                self.cand, self.cand_n = None, 0
            else:
                self._candidate(r, need=2)
            return self.value
        if self.value - self.MAX_DROP <= r <= self.value:
            self.value = r
            self.cand, self.cand_n = None, 0
        else:
            self._candidate(r, need=3)
        return self.value

    def _candidate(self, r, need):
        if r == self.cand:
            self.cand_n += 1
        else:
            self.cand, self.cand_n = r, 1
        if self.cand_n >= need:
            self.value = r
            self.cand, self.cand_n = None, 0
