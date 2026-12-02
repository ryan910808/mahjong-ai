"""統計 AI 面對「可以吃/碰」時，到底接受了多少。
用法：python call_stats.py best.pt 1000
"""
import random
import sys
from collections import Counter

import numpy as np

from engine import Game
from heuristic import HeuristicAgent


class Counting:
    def __init__(self, inner, stats):
        self.inner, self.stats = inner, stats

    def discard(self, obs, mask):
        return self.inner.discard(obs, mask)

    def call(self, obs, mask):
        t = int(np.argmax(np.asarray(obs[308:342])))
        a = self.inner.call(obs, mask)
        if obs[342] > 0.5:
            kind = "自槓"                      # 自己回合的暗槓/加槓
        else:
            kind = "碰槓" if mask[1] else "吃"   # 碰槓：別人打出的牌，可碰（有時也可槓）
        grp = "字牌" if t >= 27 else "數牌"
        self.stats[(kind, grp, "offer")] += 1
        if a != 0:
            self.stats[(kind, grp, "take")] += 1
        return a


def run(make_ai, n):
    stats = Counter()
    for i in range(n):
        seat = random.Random(i).randrange(4)
        styles = [0.0, 0.5, 1.0]
        random.Random(i).shuffle(styles)
        ags = [HeuristicAgent(call_prob=styles.pop() if s != seat else 0.0, rng=random.Random(i * 7 + s))
               for s in range(4)]
        ags[seat] = Counting(make_ai(), stats)
        Game(ags, seed=70000 + i).play()
    return stats


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "best.pt"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    import torch
    from policy import Net, PolicyAgent
    net = Net()
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()
    stats = run(lambda: PolicyAgent(net, sample=False), n)
    print(f"模型：{path}，{n} 局（AI 對 3 個規則式玩家）")
    print("動作  牌種  每局被問次數  接受比例")
    for kind in ("碰槓", "吃", "自槓"):
        for grp in ("字牌", "數牌"):
            o = stats[(kind, grp, "offer")]
            k = stats[(kind, grp, "take")]
            if o:
                print(f" {kind}   {grp}   {o / n:8.2f}       {k / o:6.1%}")


if __name__ == "__main__":
    main()
