"""規則式玩家 v2：模仿學習的老師、評估對手、也是自我對弈時的陪練。
call_prob 控制「有吃碰機會時，數牌有多常接受」：
    0.0  保守：只碰/槓字牌，不吃        0.5  普通        1.0  積極：能吃碰就吃碰
只依賴 obs 向量，不依賴引擎內部。
"""
import random

import numpy as np


class HeuristicAgent:
    def __init__(self, record=False, call_prob=0.0, rng=None):
        self.record = record
        self.call_prob = call_prob
        self.rng = rng or random.Random()
        self.traj = []          # (obs, mask, kind, action)

    def discard(self, obs, mask):
        h = np.rint(np.asarray(obs[:34]) * 4).astype(int)
        best, best_s = None, 1e9
        for t in range(34):
            if not mask[t]:
                continue
            c = h[t]
            s = 6.0 if c >= 3 else 3.0 if c == 2 else 0.0
            if t < 27:
                pos = t % 9
                for d in (-2, -1, 1, 2):
                    if 0 <= pos + d <= 8 and h[t + d] > 0:
                        s += 1.5 if abs(d) == 1 else 0.8
                if pos in (0, 8):
                    s -= 0.2
            elif t >= 31 and c >= 2:
                s += 1.0
            if s < best_s:
                best, best_s = t, s
        if self.record:
            self.traj.append((np.array(obs, copy=True), np.array(mask, copy=True), "discard", best))
        return best

    def call(self, obs, mask):
        t = int(np.argmax(np.asarray(obs[308:342])))
        if obs[342] > 0.5:                                   # 自己回合的暗槓/加槓：一律槓
            a = 5 if mask[5] else 0
        else:
            take = lambda: t >= 27 or self.rng.random() < self.call_prob
            a = 0
            if mask[5] and take():
                a = 5
            elif mask[1] and take():
                a = 1
            elif any(mask[2:5]) and self.rng.random() < self.call_prob:
                a = 2 + [i for i in range(3) if mask[2 + i]][0]
        if self.record:
            self.traj.append((np.array(obs, copy=True), np.array(mask, copy=True), "call", a))
        return a
