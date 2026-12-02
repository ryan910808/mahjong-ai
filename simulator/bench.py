"""基準測試：規則式玩家（和實戰同一套牌理）vs 規則式陪練。固定牌局種子，每個種子輪流坐 4 個位置（配對比較）。
用法：python bench.py [場數] [工作數]"""
import random, sys, time
from multiprocessing import Pool
import engine
from heuristic import HeuristicAgent
from rule_agent import RuleAgent

STYLES = (0.0, 0.5, 1.0)


def one(args):
    seed, seat, defense = args
    rng = random.Random(seed)
    styles = list(STYLES); rng.shuffle(styles)
    ags = []
    for s in range(4):
        if s == seat:
            ags.append(RuleAgent(rng=random.Random(seed), defense=defense))
        else:
            ags.append(HeuristicAgent(call_prob=styles.pop(), rng=random.Random(seed * 7 + s)))
    r = engine.Game(ags, seed=seed).play()
    return r["payoff"][seat], r["winner"] == seat, r["winner"] is not None and r["winner"] != seat and r["payoff"][seat] < 0 and not r["zimo"] and min(r["payoff"]) == r["payoff"][seat]


def run(n, procs, defense):
    jobs = [(1000 + g // 4, g % 4, defense) for g in range(n)]
    with Pool(procs) as p:
        res = p.map(one, jobs, chunksize=4)
    pay = sum(r[0] for r in res) / n
    wr = sum(r[1] for r in res) / n
    ds = sum(r[2] for r in res) / n
    return pay, wr, ds


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    for defense in (True, False):
        t = time.time()
        pay, wr, ds = run(n, procs, defense)
        print(f"規則式玩家（{'有防守' if defense else '無防守'}）vs 3 個陪練：{n} 場  平均得分 {pay:+.1f}  胡牌率 {wr:.3f}  放槍率 {ds:.3f}  （{time.time() - t:.0f} 秒）", flush=True)
