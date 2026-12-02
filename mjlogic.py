"""牌理：向聽數（離胡牌還差幾步）。16 張台灣麻將：5 組面子 + 1 對眼。
shanten = 0 代表聽牌，-1 代表已胡。用來避免『打了反而離胡更遠』的牌，以及避免沒有幫助的吃碰。"""
import sys
from functools import lru_cache

sys.setrecursionlimit(10000)


def _shanten(counts, n_melds=0):
    """counts: 暗牌各種牌的張數（長度 34）；n_melds: 已經吃碰槓的組數。"""
    c = list(counts)
    best = [99]

    def rec(i, m, t, p):
        while i < 34 and c[i] == 0:
            i += 1
        if i >= 34:
            sets = m + n_melds
            tt = min(t, 5 - sets)
            s = 2 * (5 - sets) - tt - p
            if s < best[0]:
                best[0] = s
            return
        # 上界剪枝：目前最樂觀的估計不可能比已知最佳更好就不用繼續
        sets = m + n_melds
        if 2 * (5 - min(5, sets + 0)) - min(5 - sets, t + 6) - 1 >= best[0] + 12:
            return
        if c[i] >= 3:
            c[i] -= 3
            rec(i, m + 1, t, p)
            c[i] += 3
        if i < 27 and i % 9 <= 6 and c[i + 1] and c[i + 2]:
            c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
            rec(i, m + 1, t, p)
            c[i] += 1; c[i + 1] += 1; c[i + 2] += 1
        if c[i] >= 2:
            c[i] -= 2
            if p == 0:
                rec(i, m, t, 1)
            rec(i, m, t + 1, p)
            c[i] += 2
        if i < 27:
            if i % 9 <= 7 and c[i + 1]:
                c[i] -= 1; c[i + 1] -= 1
                rec(i, m, t + 1, p)
                c[i] += 1; c[i + 1] += 1
            if i % 9 <= 6 and c[i + 2]:
                c[i] -= 1; c[i + 2] -= 1
                rec(i, m, t + 1, p)
                c[i] += 1; c[i + 2] += 1
        c[i] -= 1                      # 這張當作沒用的牌
        rec(i, m, t, p)
        c[i] += 1

    rec(0, 0, 0, 0)
    return best[0]


@lru_cache(maxsize=200000)
def _group_options(key, honor):
    """單一花色（9 張一組；字牌 7 張）所有『面子數 / 搭子數 / 有沒有對眼』的組合（去掉明顯比較差的）"""
    c = list(key)
    out = set()
    n = len(c)

    def rec(i, m, t, p):
        while i < n and c[i] == 0:
            i += 1
        if i >= n:
            out.add((m, t, p))
            return
        if c[i] >= 3:
            c[i] -= 3
            rec(i, m + 1, t, p)
            c[i] += 3
        if not honor and i <= n - 3 and c[i + 1] and c[i + 2]:
            c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
            rec(i, m + 1, t, p)
            c[i] += 1; c[i + 1] += 1; c[i + 2] += 1
        if c[i] >= 2:
            c[i] -= 2
            rec(i, m, t, 1) if p == 0 else None
            rec(i, m, t + 1, p)
            c[i] += 2
        if not honor:
            if i <= n - 2 and c[i + 1]:
                c[i] -= 1; c[i + 1] -= 1
                rec(i, m, t + 1, p)
                c[i] += 1; c[i + 1] += 1
            if i <= n - 3 and c[i + 2]:
                c[i] -= 1; c[i + 2] -= 1
                rec(i, m, t + 1, p)
                c[i] += 1; c[i + 2] += 1
        c[i] -= 1
        rec(i, m, t, p)
        c[i] += 1

    rec(0, 0, 0, 0)
    return _prune(out)


def _prune(states):
    """去掉被別的組合完全壓過（面子、搭子、對眼都不比它多）的組合"""
    st = sorted(states, reverse=True)
    keep = []
    for a in st:
        if not any(b != a and b[0] >= a[0] and b[1] >= a[1] and b[2] >= a[2] for b in keep):
            keep.append(a)
    return keep


def shanten(counts, n_melds=0):
    """分花色算（每個花色的結果會記起來），再合併；結果與 _shanten（遞迴版）相同，但快很多。"""
    states = [(n_melds, 0, 0)]
    for lo, hi, honor in ((0, 9, False), (9, 18, False), (18, 27, False), (27, 34, True)):
        key = tuple(counts[lo:hi])
        if not any(key):
            continue
        opts = _group_options(key, honor)
        new = set()
        for (m, t, p) in states:
            for (m2, t2, p2) in opts:
                pp = p + p2
                tt = t + t2 + (1 if pp == 2 else 0)
                new.add((min(5, m + m2), tt, min(1, pp)))
        states = _prune(new)
    return min(2 * (5 - m) - min(t, 5 - m) - p for m, t, p in states)


def lookahead(counts, n_melds, remaining):
    """往後看兩步的『進張品質』：打完一張牌後（counts = 打完的暗牌），
    把每一種能讓向聽數變小的牌 x 摸進來，再算摸進後最好的打法還剩多少有效牌，依 x 還剩幾張加權加總。
    數字越大，代表這個牌型『下一步』的選擇越多（例如兩面搭子比邊張好）。"""
    base = shanten(counts, n_melds)
    total = 0
    c = list(counts)
    for x in _near_types(c):
        if remaining[x] <= 0:
            continue
        c[x] += 1
        if shanten(c, n_melds) < base:
            r2 = list(remaining)
            r2[x] -= 1
            _, tb = best_discards(c, n_melds, r2)
            total += remaining[x] * max(u for _, u in tb.values())
        c[x] -= 1
    return total


def discard_options(counts, n_melds):
    """對每一種可打的牌，回傳打掉之後的向聽數 {牌編號: shanten}"""
    out = {}
    for t in range(34):
        if counts[t] > 0:
            counts[t] -= 1
            out[t] = shanten(counts, n_melds)
            counts[t] += 1
    return out


def _near_types(counts):
    """可能讓手牌進步的牌種：手上已有的牌，以及同花色上下 2 格內的牌"""
    out = set()
    for t in range(34):
        if counts[t] > 0:
            out.add(t)
            if t < 27:
                pos = t % 9
                for d in (-2, -1, 1, 2):
                    if 0 <= pos + d <= 8:
                        out.add(t + d)
    return sorted(out)


def ukeire(counts, n_melds, remaining):
    """打完一張後（手牌 16-3m 張），計算『摸到會讓向聽數變小的牌』一共還剩幾張（有效牌數）。
    remaining[t] = 這種牌還沒看到的張數（4 - 自己手上、牌河、副露裡看到的）。"""
    base = shanten(counts, n_melds)
    total = 0
    for t in _near_types(counts):
        if remaining[t] <= 0:
            continue
        counts[t] += 1
        if shanten(counts, n_melds) < base:
            total += remaining[t]
        counts[t] -= 1
    return base, total


def best_discards(counts, n_melds, remaining):
    """17-3m 張的手牌：回傳 {牌編號: (向聽數, 有效牌數)}，只含向聽數最小的那些打法。"""
    opts = discard_options(counts, n_melds)
    smin = min(opts.values())
    out = {}
    for t, s in opts.items():
        if s != smin:
            continue
        counts[t] -= 1
        out[t] = ukeire(counts, n_melds, remaining)
        counts[t] += 1
    return smin, out
