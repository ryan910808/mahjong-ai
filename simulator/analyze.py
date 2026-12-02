"""看看訓練出來的 AI 到底是怎麼打的（AI 對 3 個規則式玩家）。
用法：python analyze.py best.pt 1000
"""
import random
import sys

import torch

from engine import Game
from heuristic import HeuristicAgent
from policy import Net, PolicyAgent


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "best.pt"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    net = Net()
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()

    ai = dict(win=0, zimo=0, tai=0, melds=0, pon=0, chi=0, kong=0, flowers=0, win_with_calls=0, payoff=0.0)
    hu = dict(win=0, melds=0, seats=0)
    draws = 0
    for i in range(n):
        seat = random.Random(i).randrange(4)
        styles = [0.0, 0.5, 1.0]
        random.Random(i).shuffle(styles)
        ags = [HeuristicAgent(call_prob=styles.pop() if s != seat else 0.0, rng=random.Random(i * 7 + s))
               for s in range(4)]
        ags[seat] = PolicyAgent(net, sample=False)
        g = Game(ags, seed=50000 + i)
        r = g.play()
        ai["payoff"] += r["payoff"][seat]
        for s in range(4):
            kinds = [k for k, _ in g.melds[s]]
            if s == seat:
                ai["melds"] += len(kinds)
                ai["pon"] += kinds.count("pon")
                ai["chi"] += kinds.count("chi")
                ai["kong"] += kinds.count("mk") + kinds.count("ck")
                ai["flowers"] += r["flowers"][s]
            else:
                hu["melds"] += len(kinds)
                hu["seats"] += 1
        if r["winner"] is None:
            draws += 1
        elif r["winner"] == seat:
            ai["win"] += 1
            ai["zimo"] += r["zimo"]
            ai["tai"] += r["tai"]
            ai["win_with_calls"] += len(g.melds[seat]) > 0
        else:
            hu["win"] += 1

    w = max(ai["win"], 1)
    print(f"模型：{path}，共 {n} 局（AI 對 3 個規則式玩家）")
    print(f"AI 平均得分      ：{ai['payoff'] / n:+.2f}")
    print(f"AI 胡牌率        ：{ai['win'] / n:.3f}    （規則式玩家合計 {hu['win'] / n:.3f}，流局 {draws / n:.3f}）")
    print(f"AI 胡牌時自摸比例：{ai['zimo'] / w:.2f}")
    print(f"AI 胡牌時平均台數：{ai['tai'] / w:.2f}")
    print(f"AI 胡牌時有吃碰  ：{ai['win_with_calls'] / w:.2f}")
    print(f"AI 每局平均吃碰  ：碰 {ai['pon'] / n:.2f} 次、吃 {ai['chi'] / n:.2f} 次、槓 {ai['kong'] / n:.2f} 次")
    print(f"AI 每局平均花牌數：{ai['flowers'] / n:.2f}")
    print(f"規則式玩家每局每人平均吃碰組數：{hu['melds'] / max(hu['seats'], 1):.2f}")


if __name__ == "__main__":
    main()
