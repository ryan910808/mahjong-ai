"""模擬工具（不需要 torch）：收集規則式玩家的示範資料、固定種子的配對評估。"""
import os
import random
from multiprocessing import Pool

import numpy as np

import engine
from heuristic import HeuristicAgent
from rule_agent import RuleAgent

STYLES = (0.0, 0.5, 1.0)


def make_heur(rng):
    return HeuristicAgent(call_prob=rng.choice(STYLES), rng=random.Random(rng.random()))


def _bc_game(seed):
    rng = random.Random(seed)
    ags = [RuleAgent(record=True, rng=random.Random(rng.random())) for _ in range(4)]
    engine.Game(ags, seed=seed).play()
    out = {"discard": [], "call": []}
    for a in ags:
        for obs, mask, kind, act in a.traj:
            out[kind].append((obs.astype(np.float16), mask.astype(bool), act))
    return out


def collect_bc(n_games, seed=5000, procs=2, cache=None):
    """四家都用規則式玩家打 n_games 局，收集每個決策（obs, mask, 動作）。結果可存成 cache（npz）重複使用。"""
    if cache and os.path.exists(cache):
        z = np.load(cache)
        print(f"讀取示範資料 {cache}", flush=True)
        return {k: list(zip(z[k + "_obs"], z[k + "_mask"], z[k + "_act"])) for k in ("discard", "call")}
    with Pool(procs) as p:
        parts = []
        for i, r in enumerate(p.imap_unordered(_bc_game, [seed + g for g in range(n_games)], chunksize=4)):
            parts.append(r)
            if (i + 1) % 100 == 0:
                print(f"  示範資料 {i + 1}/{n_games} 局", flush=True)
    data = {k: [x for r in parts for x in r[k]] for k in ("discard", "call")}
    if cache:
        np.savez_compressed(cache, **{f"{k}_{n}": np.array([row[j] for row in data[k]])
                                      for k in data for j, n in enumerate(("obs", "mask", "act"))})
    return data


def _eval_game(args):
    """一局評估：座位 seat 是受測玩家（agent_fn 建出來），其他三家依 opp 種類。回傳 (得分, 是否胡牌)"""
    agent_fn, opp, seed, seat = args
    rng = random.Random(seed)
    styles = list(STYLES)
    rng.shuffle(styles)
    ags = []
    for s in range(4):
        if s == seat:
            ags.append(agent_fn())
        elif opp == "rule":
            ags.append(RuleAgent(rng=random.Random(seed * 7 + s)))
        else:
            ags.append(HeuristicAgent(call_prob=styles.pop(), rng=random.Random(seed * 7 + s)))
    r = engine.Game(ags, seed=seed).play()
    return r["payoff"][seat], r["winner"] == seat


def paired_eval(agent_fn, n_games, opp="rule", seed=1000):
    """固定種子 + 輪流坐 4 個位置，回傳 (平均得分, 標準誤差, 胡牌率)。同樣的 seed 讓不同玩家面對完全一樣的牌局。"""
    res = [_eval_game((agent_fn, opp, seed + g // 4, g % 4)) for g in range(n_games)]
    pay = np.array([r[0] for r in res], float)
    return pay.mean(), pay.std() / max(1, len(pay)) ** 0.5, float(np.mean([r[1] for r in res]))
