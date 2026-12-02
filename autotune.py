"""自動調參數 + 模擬器自我對打。

做法（冠軍 / 挑戰者）：
  1. champion_candidate.json 裡的數字是目前最好的「冠軍」（第一次執行會用預設值建立）。
  2. 隨機改 1~2 個數字，做出「挑戰者」。
  3. 第一關：挑戰者 vs 3 個冠軍，打 N1 場（固定牌局種子，輪流坐 4 個位置），不明顯比冠軍差才進第二關。
  4. 第二關：換一批全新的牌局種子，打 N2 場，挑戰者要「明顯」比冠軍好（z >= Z2）才換成新冠軍。
  5. 重複，直到時間用完。每一步都記在 autotune_log.jsonl，最後印一份報告。

重要：
  * 這支程式只會寫 champion_candidate.json，不會動你正在用的 bot。要採用就把它複製成 champion.json（bot 啟動時讀取）。
  * 只調「實戰 bot 也有」的數字（見 SPACE），模擬調出來的結果才搬得到實戰。
  * 你要求的規則（孤張優先、向聽沒變也碰、挑安全牌…）固定開著（FIXED），這裡不去動它。
  * 模擬器的對手是規則玩家，不是你的朋友，結果只能當參考。

用法：
  python autotune.py --hours 8 --procs 4            （睡前開著跑；procs 設成你的 CPU 核心數 -1）
  python autotune.py --quick                         （3 分鐘試跑，檢查能不能動）
"""
import argparse
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

import engine
from rule_agent import RuleAgent

# ---- 目前實戰 bot 的固定規則（對應 bot.py；不調整）----
FIXED = dict(safe_keep=5, iso_first=1, tie_safe=3, pon_equal=True, no_suit=1)

# ---- 可以調的數字：(型態, 最小, 最大, 預設)。這些都是實戰 bot 也有的 ----
SPACE = {
    "def_mult":    ("float", 0.5, 2.5, 1.0),    # 防守力道（對手有威脅時，在意危險度的程度）
    "fold_within": ("int",   4, 14, 8),         # 牆剩幾張以內才考慮「下車」只防守
    "rem1_w":      ("float", 0.0, 1.0, 0.5),    # 場上只剩 1 張的牌，算幾張有效牌（1 = 全算、0 = 不算）
    "chi_outs":    ("int",   0, 16, 8),         # 吃完還沒聽牌時，最佳打法的有效牌至少要幾張才肯吃
}

CHAMP_PATH = "champion_candidate.json"
LOG_PATH = "autotune_log.jsonl"


def defaults():
    return {k: v[3] for k, v in SPACE.items()}


def make_agent(params, seed, seat_rng_salt):
    kw = dict(FIXED)
    kw.update(params)
    return RuleAgent(rng=random.Random(seed * 7 + seat_rng_salt), **kw)


def one_game(args):
    """一場：第 seat 個位置用 challenger，其餘用 champion。回傳 (得分, 有沒有胡, 有沒有放槍)"""
    seed, seat, champ, chall = args
    ags = [make_agent(chall if s == seat else champ, seed, s) for s in range(4)]
    r = engine.Game(ags, seed=seed).play()
    return (r["payoff"][seat], r["winner"] == seat, r["loser"] == seat and r["winner"] is not None)


def one_base(args):
    """對照組：4 個都是冠軍，看同一個位置的結果（配對比較用）"""
    seed, seat, champ = args
    ags = [make_agent(champ, seed, s) for s in range(4)]
    r = engine.Game(ags, seed=seed).play()
    return (r["payoff"][seat], r["winner"] == seat, r["loser"] == seat and r["winner"] is not None)


def run_pair(pool, champ, chall, seed0, n):
    """冠軍 vs 挑戰者，配對比較。回傳 dict(差值, 標準誤差, z, 各項比率)"""
    jobs_c = [(seed0 + g // 4, g % 4, champ, chall) for g in range(n)]
    jobs_b = [(seed0 + g // 4, g % 4, champ) for g in range(n)]
    v = pool.map(one_game, jobs_c, chunksize=4)
    b = pool.map(one_base, jobs_b, chunksize=4)
    d = np.array([x[0] - y[0] for x, y in zip(v, b)], float)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 1e9
    return dict(diff=mean, se=se, z=(mean / se if se > 0 else 0.0),
                win_c=float(np.mean([y[1] for y in b])), win_v=float(np.mean([x[1] for x in v])),
                dealin_c=float(np.mean([y[2] for y in b])), dealin_v=float(np.mean([x[2] for x in v])))


def mutate(champ, rng, tried):
    for _ in range(200):
        new = dict(champ)
        for k in rng.sample(list(SPACE), rng.choice([1, 1, 2])):
            typ, lo, hi, _ = SPACE[k]
            if typ == "int":
                step = rng.choice([-3, -2, -1, 1, 2, 3])
                new[k] = int(min(hi, max(lo, new[k] + step)))
            else:
                f = 1 + rng.choice([-1, 1]) * rng.uniform(0.15, 0.4)
                new[k] = round(float(min(hi, max(lo, new[k] * f if new[k] > 0 else rng.uniform(lo, hi) * 0.3))), 3)
        key = json.dumps(new, sort_keys=True)
        if new != champ and key not in tried:
            tried.add(key)
            return new
    return None


def log(rec):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--n1", type=int, default=400, help="第一關場數")
    ap.add_argument("--n2", type=int, default=1200, help="第二關場數")
    ap.add_argument("--z1", type=float, default=0.5, help="第一關：z 值至少要多少才進第二關")
    ap.add_argument("--z2", type=float, default=1.64, help="第二關：z 值至少要多少才換冠軍（1.64 ≈ 95% 單尾）")
    ap.add_argument("--quick", action="store_true", help="3 分鐘試跑")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    if args.quick:
        args.hours, args.n1, args.n2 = 0.05, 40, 80
    rng = random.Random(args.seed)
    champ = defaults()
    if os.path.exists(CHAMP_PATH):
        try:
            champ.update({k: v for k, v in json.load(open(CHAMP_PATH, encoding="utf-8")).get("params", {}).items() if k in SPACE})
        except Exception:
            pass
    start_champ = dict(champ)
    tried = set()
    t_end = time.time() + args.hours * 3600
    print(f"起始冠軍：{champ}")
    print(f"每個挑戰者：第一關 {args.n1} 場（z>={args.z1} 才進第二關）→ 第二關 {args.n2} 場（z>={args.z2} 才換冠軍）；時間 {args.hours} 小時，{args.procs} 個程序")
    stats = dict(tried=0, stage2=0, accepted=0)
    history = []
    with Pool(args.procs) as pool:
        while time.time() < t_end:
            chall = mutate(champ, rng, tried)
            if chall is None:
                print("找不到新的挑戰者了")
                break
            stats["tried"] += 1
            seed1 = rng.randrange(10_000, 10_000_000)
            r1 = run_pair(pool, champ, chall, seed1, args.n1)
            rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), champion=champ, challenger=chall, stage1=r1)
            msg = f"[{stats['tried']}] {_diff(champ, chall)}  第一關 {r1['diff']:+.1f}（z={r1['z']:+.2f}）"
            if r1["z"] >= args.z1:
                stats["stage2"] += 1
                seed2 = rng.randrange(10_000, 10_000_000)
                r2 = run_pair(pool, champ, chall, seed2, args.n2)
                rec["stage2"] = r2
                msg += f" → 第二關 {r2['diff']:+.1f}±{r2['se']:.1f}（z={r2['z']:+.2f}，胡 {r2['win_c']:.3f}→{r2['win_v']:.3f}，放槍 {r2['dealin_c']:.3f}→{r2['dealin_v']:.3f}）"
                if r2["z"] >= args.z2 and r2["diff"] > 0:
                    champ = chall
                    stats["accepted"] += 1
                    rec["accepted"] = True
                    history.append(dict(params=dict(champ), stage2=r2))
                    msg += "  ★ 換成新冠軍"
                    json.dump(dict(params=champ, updated=rec["time"], history=history), open(CHAMP_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            print(msg, flush=True)
            log(rec)
    report(start_champ, champ, stats, history)


def _diff(a, b):
    return "、".join(f"{k} {a[k]}→{b[k]}" for k in a if a[k] != b[k])


def report(start, final, stats, history):
    lines = ["", "================ 自動調參數報告 ================",
             f"試了 {stats['tried']} 個挑戰者，{stats['stage2']} 個進到第二關，{stats['accepted']} 個換成新冠軍",
             f"起始：{start}", f"最後：{final}"]
    for k in start:
        if start[k] != final[k]:
            lines.append(f"  改變：{k}  {start[k]} → {final[k]}")
    if not history:
        lines.append("沒有任何挑戰者「明顯」贏過冠軍，維持原設定（這很常見，代表目前的數字已經不差，或差距小到測不出來）。")
    lines.append("最後的冠軍已存在 champion_candidate.json。要採用：複製成 champion.json 放在 bot.py 旁邊，重新啟動 bot。")
    json.dump(dict(params=final, updated=time.strftime("%Y-%m-%d %H:%M:%S"), history=history), open(CHAMP_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    text = "\n".join(lines)
    print(text)
    open("autotune_report.txt", "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main()
