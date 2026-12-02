"""看 AI 實際打一局：AI 對 3 個規則式玩家，逐步印出手牌、打牌、吃碰與結果。
會自動從指定的種子號碼往後找，挑第一局「AI 胡牌」的牌局來播放。
用法：python replay.py            （從種子 1 開始找）
      python replay.py 50         （從種子 50 開始找，想看別局就換數字）
同時會把紀錄存成 replay.txt（可用記事本開啟）。
"""
import random
import sys

import numpy as np

from engine import Game, tile_name, FLOWER_NAMES
from heuristic import HeuristicAgent


def hand_str(c):
    return " ".join(tile_name(t) for t in range(34) for _ in range(int(c[t])))


def meld_str(m):
    kind, t = m
    if kind == "pon":
        return "碰[" + " ".join([tile_name(t)] * 3) + "]"
    if kind == "mk":
        return "明槓[" + " ".join([tile_name(t)] * 4) + "]"
    if kind == "ck":
        return "暗槓[" + " ".join([tile_name(t)] * 4) + "]"
    return "吃[" + " ".join(tile_name(t + i) for i in range(3)) + "]"


class Logged:
    def __init__(self, name, inner, lines, counter, is_ai):
        self.name, self.inner, self.lines, self.counter, self.is_ai = name, inner, lines, counter, is_ai

    def discard(self, obs, mask):
        h = np.rint(np.asarray(obs[:34]) * 4).astype(int)
        d = self.inner.discard(obs, mask)
        self.counter[0] += 1
        self.lines.append(f"{self.counter[0]:>3}. {self.name} 手牌：{hand_str(h)}  →  打出 {tile_name(d)}")
        return d

    def call(self, obs, mask):
        t = int(np.argmax(np.asarray(obs[308:342])))
        a = self.inner.call(obs, mask)
        if obs[342] > 0.5:
            if a != 0:
                self.lines.append(f"     ★ {self.name} 自己回合槓 {tile_name(t)}")
            return a
        if a != 0:
            what = "碰" if a == 1 else "槓" if a == 5 else "吃"
            self.lines.append(f"     ★ {self.name} {what} {tile_name(t)}")
        elif self.is_ai:
            self.lines.append(f"     （{self.name} 可吃碰 {tile_name(t)}，選擇過）")
        return a


def play_one(net, seed):
    lines, counter = [], [0]
    ai = random.Random(seed).randrange(4)
    agents = []
    styles = [0.0, 0.5, 1.0, 0.5]
    random.Random(seed).shuffle(styles)
    for s in range(4):
        if s == ai and net is not None:
            from policy import PolicyAgent
            inner = PolicyAgent(net, sample=False)
        else:
            inner = HeuristicAgent(call_prob=styles.pop(), rng=random.Random(seed * 7 + s))
        name = f"座位{s}" + ("【AI】" if s == ai else "(規則)")
        agents.append(Logged(name, inner, lines, counter, s == ai))
    g = Game(agents, seed=seed)
    r = g.play()
    lines.append("")
    lines.append(f"===== 結果（種子 {seed}，莊家：座位{g.dealer}）=====")
    for s in range(4):
        melds = " ".join(meld_str(m) for m in g.melds[s]) or "（無）"
        fl = " ".join(FLOWER_NAMES[f] for f in g.flowers[s]) or "（無）"
        lines.append(f"座位{s}{'【AI】' if s == ai else '(規則)'}  暗牌：{hand_str(g.hand[s])}  副露：{melds}  花牌：{fl}")
    if r["winner"] is None:
        lines.append("流局")
    else:
        how = "自摸" if r["zimo"] else f"放槍胡（放槍者：座位{[i for i in range(4) if r['payoff'][i] < 0][0]}）"
        lines.append(f"座位{r['winner']} 胡牌！{how}，{r['tai']} 台")
    lines.append(f"各家得分：{r['payoff']}")
    return r, lines, ai


def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    import torch
    from policy import Net
    net = Net()
    net.load_state_dict(torch.load("best.pt", map_location="cpu"))
    net.eval()
    for seed in range(start, start + 300):
        r, lines, ai = play_one(net, seed)
        if r["winner"] == ai:
            break
    else:
        print("300 個種子內沒找到 AI 胡牌的牌局，請換個起始數字")
        return
    text = "\n".join(lines)
    with open("replay.txt", "w", encoding="utf-8-sig") as f:
        f.write(text)
    print(text)
    print("\n（完整紀錄已存成 replay.txt）")


if __name__ == "__main__":
    main()
