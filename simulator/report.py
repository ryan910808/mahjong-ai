"""履歷用成績報告：一次比較 5 種玩家，輸出表格（螢幕 + report.md）。

  1. 陪練（基準）        HeuristicAgent，簡單牌效玩家
  2. 只有模型            神經網路 best_v3.pt 直接打牌、叫牌
  3. 只有規則            RuleAgent，並列時隨機挑
  4. 規則＋模型（實戰版） RuleAgent，並列時交給 best_v3.pt 挑（和實戰 bot 相同）
  5. 自我學習版          FeatureAgent + weights_v4.json（特徵加權 + 策略梯度）

每種玩家都坐在同一批牌局（固定種子、每個種子輪流坐 4 個位置），對手是同樣的 3 家，
所以差距來自玩家本身，不是運氣。差距要超過約 2 倍標準誤差才算有意義。

用法（放在 mahjong_ai_v4 資料夾裡執行）：
  python report.py                        # 預設每組 400 場、2 個 CPU、兩種對手都測
  python report.py --games 1200 --procs 4
  python report.py --opp heur             # 只測「對 3 個陪練」
  python report.py --opp rule             # 只測「對 3 個規則玩家」（較強的對手）
沒有安裝 torch 時，會自動跳過第 2、4 組。
"""
import argparse
import os
import random
import time
from multiprocessing import Pool

import numpy as np

import engine
from heuristic import HeuristicAgent
from learner import FeatureAgent, load_weights
from rule_agent import RuleAgent

STYLES = (0.0, 0.5, 1.0)
MODEL_PATH = "best_v3.pt"
WEIGHTS_PATH = "weights_v4.json"

GROUPS = [
    ("heur", "陪練（基準）"),
    ("net", "只有模型"),
    ("rule", "只有規則"),
    ("rule_net", "規則＋模型（實戰版）"),
    ("learner", "自我學習版"),
]

_net = None
_weights = None


def get_net():
    global _net
    if _net is None:
        import torch
        from policy import Net
        torch.set_num_threads(1)
        net = Net()
        net.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        net.eval()
        _net = net
    return _net


def net_tiebreak(obs, mask):
    import torch
    with torch.no_grad():
        x = torch.as_tensor(np.asarray(obs), dtype=torch.float32).unsqueeze(0)
        lg = get_net()(x)[0][0].masked_fill(~torch.as_tensor(np.asarray(mask)), -1e9)
        return int(lg.argmax())


class CountingRule(RuleAgent):
    """記錄打了幾張牌、其中幾張是交給模型決定的"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.n_discard = 0
        self.n_model = 0

    def discard(self, obs, mask):
        self.n_discard += 1
        return super().discard(obs, mask)


def make_player(kind, seed):
    if kind == "heur":
        return HeuristicAgent(call_prob=0.5, rng=random.Random(seed))
    if kind == "net":
        from policy import PolicyAgent
        return PolicyAgent(get_net(), sample=False)
    if kind == "rule":
        return CountingRule(rng=random.Random(seed))
    if kind == "rule_net":
        holder = {}

        def tb(obs, mask):
            holder["agent"].n_model += 1
            return net_tiebreak(obs, mask)

        a = CountingRule(rng=random.Random(seed), net_tiebreak=tb)
        holder["agent"] = a
        return a
    if kind == "learner":
        global _weights
        if _weights is None:
            _weights = load_weights(WEIGHTS_PATH)
        return FeatureAgent(_weights[0], _weights[1], rng=random.Random(seed), greedy=True)
    raise ValueError(kind)


def one_game(args):
    kind, opp, seed, seat = args
    rng = random.Random(seed)
    styles = list(STYLES)
    rng.shuffle(styles)
    ags = []
    for s in range(4):
        if s == seat:
            ags.append(make_player(kind, seed))
        elif opp == "rule":
            ags.append(RuleAgent(rng=random.Random(seed * 7 + s)))
        else:
            ags.append(HeuristicAgent(call_prob=styles.pop(), rng=random.Random(seed * 7 + s)))
    r = engine.Game(ags, seed=seed).play()
    me = ags[seat]
    pay = r["payoff"][seat]
    win = r["winner"] == seat
    deal_in = r["winner"] is not None and not r["zimo"] and r.get("loser") == seat
    n_dis = getattr(me, "n_discard", 0)
    n_mod = getattr(me, "n_model", 0)
    return pay, win, deal_in, n_dis, n_mod


def run_group(pool, kind, opp, n, seed0):
    jobs = [(kind, opp, seed0 + g // 4, g % 4) for g in range(n)]
    res = pool.map(one_game, jobs, chunksize=4)
    return np.array(res, dtype=float)


def torch_ok():
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return os.path.exists(MODEL_PATH)


def fmt_diff(d):
    mean, se = d.mean(), d.std() / len(d) ** 0.5
    mark = "＊" if abs(mean) > 2 * se else ""
    return f"{mean:+.0f} ± {se:.0f}{mark}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=400, help="每組場數（建議 4 的倍數）")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--opp", choices=["heur", "rule", "both"], default="both")
    ap.add_argument("--seed", type=int, default=80000, help="牌局種子起點（和訓練用的種子不重疊）")
    a = ap.parse_args()

    have_torch = torch_ok()
    groups = [(k, name) for k, name in GROUPS if have_torch or k not in ("net", "rule_net")]
    if not have_torch:
        print(f"找不到 torch 或 {MODEL_PATH}，跳過「只有模型」和「規則＋模型」兩組。\n")

    opps = ["heur", "rule"] if a.opp == "both" else [a.opp]
    opp_name = {"heur": "3 個陪練", "rule": "3 個規則玩家"}
    lines = ["# 麻將 AI 成績報告", "",
             f"每組 {a.games} 場，固定牌局種子（從 {a.seed} 起）、輪流坐 4 個位置。",
             "得分單位與實際牌桌相同（底 300、每台 100）。",
             "「與只有規則的差」標 ＊ 代表差距超過 2 倍標準誤差（統計上有意義）。", ""]

    with Pool(a.procs) as pool:
        for opp in opps:
            print(f"=== 對手：{opp_name[opp]} ===", flush=True)
            results = {}
            for k, name in groups:
                t = time.time()
                results[k] = run_group(pool, k, opp, a.games, a.seed)
                r = results[k]
                print(f"  {name:<14} 平均得分 {r[:, 0].mean():+7.0f}  胡牌率 {r[:, 1].mean():.3f}  "
                      f"放槍率 {r[:, 2].mean():.3f}  （{time.time() - t:.0f} 秒）", flush=True)

            lines += [f"## 對手：{opp_name[opp]}", "",
                      "| 玩家 | 平均得分 | 與「只有規則」的差 | 胡牌率 | 放槍率 |",
                      "|---|---:|---:|---:|---:|"]
            base = results["rule"][:, 0]
            for k, name in groups:
                r = results[k]
                diff = "—" if k == "rule" else fmt_diff(r[:, 0] - base)
                lines.append(f"| {name} | {r[:, 0].mean():+.0f} | {diff} | {r[:, 1].mean():.1%} | {r[:, 2].mean():.1%} |")
            if "rule_net" in results:
                r = results["rule_net"]
                share = r[:, 4].sum() / max(1, r[:, 3].sum())
                lines += ["", f"實戰版裡，交給模型決定的打牌比例：{share:.1%}（其餘由規則決定）"]
            lines.append("")

    text = "\n".join(lines)
    with open("report.md", "w", encoding="utf-8-sig") as f:
        f.write(text)
    print("\n" + text)
    print("\n（已存成 report.md）")


if __name__ == "__main__":
    main()
