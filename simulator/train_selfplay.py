"""自我對弈學習（策略梯度）：不需要 torch，只要 numpy。

流程：每一輪玩 N 局（一半是『4 個學習者互打』、一半是『1 個學習者對 3 個規則玩家』），
      依每局得分（÷1000）做 REINFORCE 更新權重；每隔一段時間用固定牌局種子評估
      「學習者（不亂試，取最高分）對 3 個規則玩家」比『規則玩家對 3 個規則玩家』多贏多少。
用法：
  python train_selfplay.py --procs 2                       # 從規則玩家的取捨開始學
  python train_selfplay.py --procs 4 --iters 400 --resume weights_v4.json   # 接著學
可以隨時 Ctrl+C，目前最好的權重在 weights_v4.json，最新的在 weights_last.json。
"""
import argparse
import os
import random
import time
from multiprocessing import Pool

import numpy as np

import engine
from learner import (CALL_W0, DISCARD_W0, FeatureAgent, grad_of, load_weights, save_weights)
from rule_agent import RuleAgent


def play_chunk(args):
    wd, wc, seeds, p_self, temp = args
    gd, gc = np.zeros(len(wd)), np.zeros(len(wc))
    pays, wins = [], 0
    for seed in seeds:
        rng = random.Random(seed)
        if rng.random() < p_self:
            ags = [FeatureAgent(wd, wc, rng=random.Random(rng.random()), record=True, temp=temp) for _ in range(4)]
            learners = [0, 1, 2, 3]
        else:
            seat = rng.randrange(4)
            ags = [RuleAgent(rng=random.Random(rng.random())) for _ in range(4)]
            ags[seat] = FeatureAgent(wd, wc, rng=random.Random(rng.random()), record=True, temp=temp)
            learners = [seat]
        r = engine.Game(ags, seed=seed).play()
        for s in learners:
            grad_of(ags[s].log, r["payoff"][s] / 1000.0, gd, gc)
            pays.append(r["payoff"][s])
            wins += r["winner"] == s
    return gd, gc, pays, wins


def eval_game(args):
    wd, wc, seed, seat, base = args
    ags = [RuleAgent(rng=random.Random(seed * 7 + s)) for s in range(4)]
    if not base:
        ags[seat] = FeatureAgent(wd, wc, rng=random.Random(seed), greedy=True)
    r = engine.Game(ags, seed=seed).play()
    return r["payoff"][seat], r["winner"] == seat


def evaluate(pool, wd, wc, n, seed0, base_cache):
    """學習者(greedy)對 3 規則玩家 vs 規則玩家對 3 規則玩家（相同牌局種子、輪流坐 4 個位置），回傳 (差, 標準誤差, 胡牌率)"""
    jobs = lambda base: [(wd, wc, seed0 + g // 4, g % 4, base) for g in range(n)]
    if os.path.exists(base_cache) and len(np.load(base_cache)) >= n:
        b = np.load(base_cache)[:n]
    else:
        b = np.array(pool.map(eval_game, jobs(True), chunksize=4), float)
        np.save(base_cache, b)
    v = np.array(pool.map(eval_game, jobs(False), chunksize=4), float)
    d = v[:, 0] - b[:, 0]
    return d.mean(), d.std() / n ** 0.5, v[:, 1].mean()


class Adam:
    def __init__(self, n, lr):
        self.m, self.v, self.t, self.lr = np.zeros(n), np.zeros(n), 0, lr

    def step(self, w, g):
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        mh, vh = self.m / (1 - 0.9 ** self.t), self.v / (1 - 0.999 ** self.t)
        return w + self.lr * mh / (np.sqrt(vh) + 1e-8)          # 梯度上升（要讓得分變高）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--games-per-iter", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--temp", type=float, default=1.0, help="訓練時的隨機程度（越大越敢嘗試）")
    ap.add_argument("--p-self", type=float, default=0.5, help="『4 個學習者互打』的比例")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-games", type=int, default=400)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--out", default="weights_v4.json")
    ap.add_argument("--seed", type=int, default=777)
    a = ap.parse_args()

    wd, wc = (load_weights(a.resume) if a.resume else (np.array(DISCARD_W0), np.array(CALL_W0)))
    opt_d, opt_c = Adam(len(wd), a.lr), Adam(len(wc), a.lr)
    rng = random.Random(a.seed)
    best, t0 = -1e9, time.time()
    with Pool(a.procs) as pool:
        d, se, wr = evaluate(pool, wd, wc, a.eval_games, 2000, "eval_base.npy")
        print(f"[起點] 學習者 − 規則玩家 = {d:+.1f}（±{se:.1f}）胡牌率 {wr:.3f}", flush=True)
        best = d
        save_weights(a.out, wd, wc, {"eval_diff": d})
        for it in range(1, a.iters + 1):
            seeds = [rng.randrange(10 ** 9) for _ in range(a.games_per_iter)]
            chunks = [seeds[i::a.procs] for i in range(a.procs)]
            res = pool.map(play_chunk, [(wd, wc, c, a.p_self, a.temp) for c in chunks])
            gd = sum(r[0] for r in res) / a.games_per_iter
            gc = sum(r[1] for r in res) / a.games_per_iter
            pays = [p for r in res for p in r[2]]
            wd, wc = opt_d.step(wd, gd), opt_c.step(wc, gc)
            wd, wc = np.clip(wd, -30, 30), np.clip(wc, -30, 30)
            if it % 5 == 0:
                print(f"iter {it}  平均得分 {np.mean(pays):+.0f}  胡牌率 {sum(r[3] for r in res) / len(pays):.3f}"
                      f"  |梯度| {np.abs(gd).max():.3f}  已用 {(time.time() - t0) / 60:.0f} 分鐘", flush=True)
            if it % a.eval_every == 0:
                save_weights("weights_last.json", wd, wc)
                d, se, wr = evaluate(pool, wd, wc, a.eval_games, 2000, "eval_base.npy")
                tag = ""
                if d > best:
                    best = d
                    save_weights(a.out, wd, wc, {"eval_diff": d, "iter": it})
                    tag = "  -> 新的最佳"
                print(f"[評估] iter {it}  學習者 − 規則玩家 = {d:+.1f}（±{se:.1f}）胡牌率 {wr:.3f}{tag}", flush=True)


if __name__ == "__main__":
    main()
