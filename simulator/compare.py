"""模型有沒有用？——實戰 bot 的模型只在「向聽和有效牌等都並列」時挑牌。這裡在模擬器裡用同樣方式測：
  A = 規則式玩家，並列時隨機挑      B = 規則式玩家，並列時由模型挑
兩者都面對 3 個一般規則式玩家，固定牌局種子、輪流坐 4 個位置（配對），回傳平均得分差與誤差範圍。
用法：python compare.py best_v3.pt [場數，預設 800]
"""
import random
import sys

import numpy as np
import torch

import engine
from policy import Net
from rule_agent import RuleAgent


def run(net, n, seed=3000):
    def tb(obs, mask):
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            lg = net(x)[0][0].masked_fill(~torch.as_tensor(mask), -1e9)
            return int(lg.argmax())
    diffs, a_pay, b_pay = [], [], []
    for g in range(n):
        s, seat = seed + g // 4, g % 4
        pays = []
        for use_net in (False, True):
            ags = []
            for k in range(4):
                if k == seat:
                    ags.append(RuleAgent(rng=random.Random(s), net_tiebreak=tb if use_net else None))
                else:
                    ags.append(RuleAgent(rng=random.Random(s * 7 + k)))
            pays.append(engine.Game(ags, seed=s).play()["payoff"][seat])
        a_pay.append(pays[0]); b_pay.append(pays[1]); diffs.append(pays[1] - pays[0])
        if (g + 1) % 100 == 0:
            d = np.array(diffs)
            print(f"  {g + 1}/{n} 場：模型挑牌 − 隨機挑牌 = {d.mean():+.1f}（±{d.std() / len(d) ** 0.5:.1f}）", flush=True)
    d = np.array(diffs)
    print(f"A 並列隨機挑：平均得分 {np.mean(a_pay):+.1f}；B 並列由模型挑：{np.mean(b_pay):+.1f}")
    print(f"差 B−A = {d.mean():+.1f}（標準誤差 ±{d.std() / len(d) ** 0.5:.1f}）。差距小於 2 倍誤差就不能說模型比較好。")


if __name__ == "__main__":
    net = Net()
    net.load_state_dict(torch.load(sys.argv[1], map_location="cpu"))
    net.eval()
    run(net, int(sys.argv[2]) if len(sys.argv) > 2 else 800)
