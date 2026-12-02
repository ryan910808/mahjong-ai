"""會自我學習的玩家（特徵式策略 + 策略梯度）

設計想法：規則玩家的強項是『算出來的數字』（向聽、有效牌、危險度），網路直接看牌張學不會（上一輪驗證過）。
所以這裡不用網路猜牌，而是把這些算好的數字當成每個候選動作的「特徵」，用一組權重把特徵加權成分數，
再 softmax 成機率。權重的初始值 ≈ 規則玩家的取捨（所以一開始打得跟規則玩家差不多），
之後用 REINFORCE（策略梯度）在模擬器裡自我對弈、用實際得分來更新權重 —— 打越多局，權重越被調到對贏分有利的方向。

  打牌：每張可打的牌一組特徵（向聽差、有效牌、危險度、下車模式、牌的價值、孤張字牌、連結度 ...）
  叫牌：每個選項（過 / 碰 / 吃 / 槓）一組特徵（向聽進步、有效牌、三元牌、快流局、門清損失 ...）
  學習的只有這兩組權重（約 30 個數字），所以幾千局就能看出方向；也很容易拿去實戰使用與檢查
"""
import json
import random

import numpy as np

import mjlogic as L
from rule_agent import (CHI_PATTERNS, DRAW_AT, FOLD_WITHIN, RuleAgent, danger, draws_left, keep_value,
                        own_turn_kong, should_fold, threat_level)

DISCARD_FEATURES = [
    "進攻：向聽差(負)", "進攻：有效牌/10", "進攻：危險度×威脅", "下車：危險度", "下車：向聽差(負)",
    "牌價值keep/3", "孤張字牌", "老頭牌(1,9)", "手上已有對子以上", "連結度/4", "場上還剩/4",
    "清一色潛力/8", "快流局×危險度", "向聽≤1×危險度", "安全牌(現物)", "孤立數牌",
]
DISCARD_W0 = [9.8, 1.645, -0.791, -2.804, 1.049, -3.374, 2.798, -0.004, 2.709, -0.54, -2.081, 0.049, -0.115, -0.519, 0.152, 1.805]   # 用 fit_init.py 擬合規則玩家的打牌選擇

CALL_FEATURES = [
    "碰：基本", "吃：基本", "明槓：基本", "碰：向聽進步", "吃：向聽進步", "碰：三元牌", "叫了仍沒聽牌×快流局",
    "吃：有效牌/10", "碰：有效牌/10", "門清時叫牌", "已聽牌時叫牌", "自己回合槓：不拆牌型", "自己回合槓：會拆牌型",
    "已有三張字牌再碰",
]
CALL_W0 = [-3.0, -3.0, 4.0, 6.0, 6.0, 6.0, -8.0, 0.0, 0.0, 0.0, 0.0, 4.0, -4.0, -10.0]


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


# ------------------------------------------------------------------ 特徵
def discard_features(counts, m, rem, ponds, groups, tiles, wall, free):
    """回傳 (候選牌 list, 特徵矩陣 [n, F])"""
    opts = L.discard_options(counts, m)
    free_set = set(free)
    pool = [t for t in opts if t in free_set]
    smin = min(opts[t] for t in pool)
    threat, per = threat_level(groups, wall)
    dl = draws_left(wall)
    # 有效牌：只算向聽差 ≤ 1 的（其餘候選基本不會被選到，省時間）
    ukeire = {}
    for t in pool:
        if opts[t] <= smin + 1:
            c2 = counts[:]
            c2[t] -= 1
            ukeire[t] = L.ukeire(c2, m, rem)[1]
    best_outs = max((u for t, u in ukeire.items() if opts[t] == smin), default=0)
    fold = 1.0 if should_fold(smin, best_outs, wall) else 0.0
    cand = pool if fold else [t for t in pool if opts[t] <= smin + 1]
    k = 0.5 if smin <= 1 else 1.0
    late = 1.0 if (dl is not None and dl <= 12) else 0.0
    Phi = np.zeros((len(cand), len(DISCARD_FEATURES)), np.float64)
    for i, t in enumerate(cand):
        dsh = opts[t] - smin
        dg = danger(t, rem, ponds, tiles, per)
        c2 = counts[:]
        c2[t] -= 1
        p = t % 9
        conn = 0
        if t < 27:
            base = t - p
            for dx in (-2, -1, 1, 2):
                if 0 <= p + dx < 9:
                    conn += min(2, counts[base + p + dx]) * (1.0 if abs(dx) == 1 else 0.5)
        suits = [sum(c2[9 * s:9 * s + 9]) for s in range(3)]
        h = sum(c2[27:])
        nn = sum(suits) + h
        other = nn - max(suits) - h
        flush = (8.0 if h == 0 else 4.0) * max(0.0, 1 - other / 4.0) ** 2
        Phi[i] = [
            -dsh * (1 - fold),
            ukeire.get(t, 0) / 10.0 * (1 - fold),
            k * threat * dg * (1 - fold),
            fold * dg,
            -dsh * fold,
            keep_value(t, counts, rem) / 3.0,
            1.0 if (t >= 27 and counts[t] == 1) else 0.0,
            1.0 if (t < 27 and p in (0, 8)) else 0.0,
            1.0 if counts[t] >= 2 else 0.0,
            conn / 4.0,
            rem[t] / 4.0,
            flush / 8.0,
            late * dg,
            (1.0 if smin <= 1 else 0.0) * dg,
            1.0 if dg == 0.0 else 0.0,
            1.0 if (t < 27 and counts[t] == 1 and conn == 0) else 0.0,
        ]
    return cand, Phi


def call_features(counts, m, rem, wall, t, mask, self_kong, fold_within=FOLD_WITHIN):
    """回傳 (動作 list, 特徵矩陣)；動作 0 一定存在（過）"""
    acts = [0]
    rows = [np.zeros(len(CALL_FEATURES))]
    if self_kong:
        ok = own_turn_kong(counts, m, t)
        v = np.zeros(len(CALL_FEATURES))
        v[11 if ok else 12] = 1.0
        return [0, 5], np.array([rows[0], v])
    s_before = L.shanten(counts, m)
    dl = draws_left(wall)
    late = dl is not None and dl <= fold_within

    def opt(a, c_after, base_idx, gain_idx, ukeire_idx):
        sa = min(L.discard_options(c_after, m + 1).values())
        _, tb = L.best_discards(c_after, m + 1, rem)
        outs = max((u for _, u in tb.values()), default=0)
        v = np.zeros(len(CALL_FEATURES))
        v[base_idx] = 1.0
        v[gain_idx] = float(s_before - sa)
        if t >= 31 and a == 1:
            v[5] = 1.0
        if late and sa > 0:
            v[6] = 1.0
        v[ukeire_idx] = outs / 10.0
        if m == 0:
            v[9] = 1.0
        if s_before == 0:
            v[10] = 1.0
        if a == 1 and counts[t] >= 3 and t >= 27:
            v[13] = 1.0
        return v

    if mask[5]:
        v = np.zeros(len(CALL_FEATURES))
        v[2] = 1.0
        acts.append(5)
        rows.append(v)
    if mask[1]:
        c = counts[:]
        c[t] -= 2
        acts.append(1)
        rows.append(opt(1, c, 0, 3, 8))
    for i in range(3):
        if mask[2 + i]:
            x, y = t + CHI_PATTERNS[i][0], t + CHI_PATTERNS[i][1]
            c = counts[:]
            c[x] -= 1
            c[y] -= 1
            acts.append(2 + i)
            rows.append(opt(2 + i, c, 1, 4, 7))
    return acts, np.array(rows)


# ------------------------------------------------------------------ 玩家
class FeatureAgent(RuleAgent):
    def __init__(self, wd=None, wc=None, rng=None, greedy=False, record=False, temp=1.0):
        super().__init__(rng=rng or random.Random())
        self.wd = np.array(DISCARD_W0 if wd is None else wd, np.float64)
        self.wc = np.array(CALL_W0 if wc is None else wc, np.float64)
        self.greedy, self.rec, self.temp = greedy, record, temp
        self.log = []

    def _pick(self, Phi, w):
        p = softmax(Phi @ w / self.temp)
        if self.greedy:
            return int(np.argmax(p)), p
        r = self.rng.random()
        c = np.cumsum(p)
        return min(int(np.searchsorted(c, r)), len(p) - 1), p

    def discard(self, obs, mask):
        counts, m, rem, ponds, groups, tiles, wall = self._parse(obs)
        free = [t for t in range(34) if mask[t]]
        cand, Phi = discard_features(counts, m, rem, ponds, groups, tiles, wall, free)
        i, p = self._pick(Phi, self.wd)
        if self.rec:
            self.log.append(("d", Phi, p, i))
        return cand[i]

    def call(self, obs, mask):
        counts, m, rem, ponds, groups, tiles, wall = self._parse(obs)
        o = np.asarray(obs)
        t = int(np.argmax(o[308:342]))
        acts, Phi = call_features(counts, m, rem, wall, t, mask, o[342] > 0.5)
        i, p = self._pick(Phi, self.wc)
        if self.rec:
            self.log.append(("c", Phi, p, i))
        return acts[i]


def grad_of(log, adv, gd, gc):
    """策略梯度：Σ adv × (被選動作的特徵 − 依機率平均的特徵)"""
    for kind, Phi, p, i in log:
        g = adv * (Phi[i] - p @ Phi)
        if kind == "d":
            gd += g
        else:
            gc += g


def save_weights(path, wd, wc, extra=None):
    json.dump({"discard_features": DISCARD_FEATURES, "wd": list(map(float, wd)),
               "call_features": CALL_FEATURES, "wc": list(map(float, wc)), **(extra or {})},
              open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def load_weights(path):
    d = json.load(open(path, encoding="utf-8"))
    return np.array(d["wd"]), np.array(d["wc"])
