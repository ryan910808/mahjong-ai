"""對手危險度模型（bot 和 learn_danger.py 共用同一份特徵算法，才不會訓練和實戰對不上）。

feat(...)  : 打出牌 t 時，對手 1 家的特徵向量
load(path) : 讀 danger_model.json，失敗回傳 None（bot 就用手寫危險度）
Model.rel(f): 這家對這張牌的「相對危險度」，1.0 ≈ 一張沒有任何線索的中張牌，上限 2.5
"""
import json
import os

import numpy as np

NAMES = ([f"{i}萬" for i in range(1, 10)] + [f"{i}筒" for i in range(1, 10)] + [f"{i}條" for i in range(1, 10)] +
         ["東", "南", "西", "北", "中", "發", "白"])
NID = {n: i for i, n in enumerate(NAMES)}

FEATURES = ["常數", "副露1組", "副露2組", "副露3組以上", "剩牌/100", "牌河張數/16", "字牌(風)", "三元牌", "老頭牌(1,9)", "2或8",
            "現物(對手打過)", "筋牌(±3 有打過)", "近鄰(±1,±2 有打過)", "對手副露同花色", "還剩張數/4", "副露組數×剩牌少"]


def feat(t, pond_set, pond_len, melds, wall, rem_t):
    """t：牌編號 0~33；pond_set：這家牌河出現過的牌編號集合；pond_len：牌河張數；melds：這家副露的牌編號 list；
    wall：牌牆剩餘張數（不知道填 None）；rem_t：場上還看不到的這種牌張數（0~4）"""
    groups = len(melds) // 3
    wall = 70 if wall is None else wall
    f = np.zeros(len(FEATURES))
    f[0] = 1.0
    f[1] = groups == 1
    f[2] = groups == 2
    f[3] = groups >= 3
    f[4] = wall / 100.0
    f[5] = pond_len / 16.0
    if t >= 27:
        f[6] = t < 31
        f[7] = t >= 31
    else:
        p = t % 9
        base = t - p
        f[8] = p in (0, 8)
        f[9] = p in (1, 7)
        f[11] = any(0 <= p + d < 9 and (base + p + d) in pond_set for d in (-3, 3))
        f[12] = any(0 <= p + d < 9 and (base + p + d) in pond_set for d in (-2, -1, 1, 2))
        suits = {x // 9 for x in melds if x < 27}
        f[13] = len(suits) == 1 and (t // 9) in suits
    f[10] = t in pond_set
    f[14] = max(0, rem_t) / 4.0
    f[15] = groups * (1.0 if wall <= 60 else 0.0)
    return f


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class Model:
    def __init__(self, w, p_ref, info):
        self.w = np.array(w, float)
        self.p_ref = max(1e-4, float(p_ref))
        self.info = info

    def prob(self, f):
        return float(sigmoid(f @ self.w))

    def rel(self, f):
        return min(2.5, self.prob(f) / self.p_ref)


def load(path):
    try:
        d = json.load(open(path, encoding="utf-8"))
        if d.get("features") != FEATURES or "p_ref" not in d:
            return None
        return Model(d["weights"], d["p_ref"], {"hands": d.get("hands"), "trained": d.get("trained"), "cv": d.get("cv")})
    except Exception:
        return None
