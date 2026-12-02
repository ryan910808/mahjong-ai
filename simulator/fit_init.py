"""把特徵式策略的初始權重，用最大似然法擬合成『規則玩家的打牌選擇』（模仿學習），讓自我學習從規則玩家的強度出發。
用法：python fit_init.py [局數，預設 300] [CPU 數]   → 印出權重，並存成 weights_init.json"""
import random, sys, time
from multiprocessing import Pool
import numpy as np
import engine
from learner import DISCARD_FEATURES, DISCARD_W0, CALL_W0, FeatureAgent, discard_features, save_weights, softmax
from rule_agent import RuleAgent


class Teacher(RuleAgent):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.samples = []

    def discard(self, obs, mask):
        t = super().discard(obs, mask)
        counts, m, rem, ponds, groups, tiles, wall = self._parse(obs)
        cand, Phi = discard_features(counts, m, rem, ponds, groups, tiles, wall, [x for x in range(34) if mask[x]])
        if t in cand:
            self.samples.append((Phi, cand.index(t)))
        return t


def game(seed):
    ags = [Teacher(rng=random.Random(seed * 7 + k)) for k in range(4)]
    engine.Game(ags, seed=seed).play()
    return [s for a in ags for s in a.samples]


def fit(samples, w0, iters=400, lr=0.05, l2=1e-3):
    w = np.array(w0, float)
    m, v = np.zeros_like(w), np.zeros_like(w)
    for it in range(1, iters + 1):
        g = -l2 * (w - w0)
        for Phi, i in samples:
            p = softmax(Phi @ w)
            g += (Phi[i] - p @ Phi) / len(samples)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w = w + lr * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.999 ** it)) + 1e-8)
    return w


def agree(samples, w):
    return np.mean([int(np.argmax(Phi @ w)) == i for Phi, i in samples])


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t = time.time()
    with Pool(procs) as p:
        samples = [s for r in p.map(game, range(9000, 9000 + n), chunksize=4) for s in r]
    print(f"{len(samples)} 個打牌決策（{time.time() - t:.0f} 秒）", flush=True)
    rng = random.Random(0)
    rng.shuffle(samples)
    k = int(len(samples) * 0.8)
    tr, te = samples[:k], samples[k:]
    w0 = np.array(DISCARD_W0)
    print(f"擬合前：與規則玩家一致 訓練 {agree(tr, w0):.1%}  測試 {agree(te, w0):.1%}")
    w = fit(tr, w0)
    print(f"擬合後：與規則玩家一致 訓練 {agree(tr, w):.1%}  測試 {agree(te, w):.1%}")
    for name, a, b in zip(DISCARD_FEATURES, w0, w):
        print(f"  {name:16s} {a:+7.2f} -> {b:+7.2f}")
    save_weights("weights_init.json", w, CALL_W0)
    print("DISCARD_W0 =", [round(float(x), 3) for x in w])
